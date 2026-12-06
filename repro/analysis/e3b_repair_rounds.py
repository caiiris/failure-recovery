"""E3b: repair success by attempt number, from E1's rule episodes (R5), and how much of the drop
after the first repair is the problems rather than the attempt.

  .venv/bin/python -m repro.analysis.e3b_repair_rounds --run repro/experiments/2026-12-05_R5_e1_full_32b \\
      --out <folder>/eval

Episodes are the rows of `repro.adapters.e1 export`. A rule's actions do not depend on the
give-up price, so each rule episode is taken once (G = 0).

  chains     plain   fixed_retry: the k-th repair, no answer in the prompt
             ask     always_ask, episodes that asked (tasks with a user; it asks at the first failure,
                     before any repair): the k-th repair, with the answer in the prompt
             fresh   fixed_resample: the k-th fresh attempt, written from the statement alone
  event      a call whose input code is wrong; success = its output is correct (strict grade:
             visible and hidden tests). A fresh attempt's input is the failed code it replaces.
  no new code  a rule tests every new code, so a repair followed by anything but a test (another
             repair, an ask, giving up) returned code already tested: its input, or an earlier
             version. Its next repair is the same prompt again. The k-th repair is split by
             whether its input is new code or such a repeat.
  rate       pooled over events (successes / events), as the planners' fits count them, with a
             95% percentile bootstrap over problems (resampling problems with all their events).

Selection control. Repairs that reach round k are on problems where round 1 failed, which are
harder. For each k-th event on task t, repeat r, the matched baseline is the mean round-1 success
of the same chain on the same task in the other repeats (independent draws: different seeds, the
first attempt included). Round k minus its matched baseline, over the same events, is the drop
holding the problem fixed. For the fresh chain the baseline is the first attempt's correctness in
the other repeats: a fresh attempt is a new draw for the same problem, so its difference should be
near zero, which checks the method.
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

BOOT, SEED = 10000, 238
CHAINS = {"plain": ("fixed_retry", "debug"), "ask": ("always_ask", "debug"), "fresh": ("fixed_resample", "resample")}
DATASETS = {"hec": "humanevalcomm", "lcb_user": "lcb_user"}
ROUNDS = (1, 2, 3)


def read_rules(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as handle:
        rows = [json.loads(line) for line in handle]
    return [r for r in rows if r["kind"] == "rules" and r["give_up_penalty"] == 0]


def calls(row: dict, action: str) -> list[dict]:
    """The episode's calls of one kind, in order: round, input and output correctness, whether the
    input repeats the previous call's input, and whether the output is code already tested."""
    events, version, previous_repeat = [], 0, False
    actions = row["actions"]
    for i, name in enumerate(actions):
        if name not in ("debug", "resample"):
            continue
        version += 1
        out = row["versions"][version]
        parent = row["versions"][out["parent"]] if name == "debug" else row["versions"][version - 1]
        no_new = actions[i + 1] not in ("test", "submit")
        if name == action:
            events.append({"round": len(events) + 1, "in_correct": parent["correct"], "out_correct": out["correct"],
                           "out_visible": out["visible_passed"], "repeat_input": previous_repeat, "no_new": no_new})
        previous_repeat = no_new
    return events


def collect(rows: list[dict]) -> dict:
    """chain -> list of events with task, repeat and problem."""
    found = defaultdict(list)
    for row in rows:
        for chain, (policy, action) in CHAINS.items():
            if row["policy"] == policy and (chain != "ask" or "ask" in row["actions"]):
                for e in calls(row, action):
                    found[chain].append({**e, "task": row["task_id"], "rep": row["repeat"], "problem": row["problem_id"],
                                         "stratum": row["stratum"]})
    return found


def first_attempts(rows: list[dict]) -> dict:
    return {(r["task_id"], r["repeat"]): r["initial_correct"] for r in rows if r["policy"] == "submit_untested"}


def pooled(events: list[dict], measure, rng) -> dict:
    """sum(measure) / n with a bootstrap over problems; measure(e) -> (numerator, denominator)."""
    by_problem = defaultdict(lambda: [0.0, 0.0])
    for e in events:
        num, den = measure(e)
        by_problem[e["problem"]][0] += num
        by_problem[e["problem"]][1] += den
    if not by_problem:
        return {"rate": None, "lo": None, "hi": None, "n": 0, "n_problems": 0}
    totals = np.array([by_problem[p] for p in sorted(by_problem)])
    draws = totals[rng.integers(0, len(totals), size=(BOOT, len(totals)))].sum(axis=1)
    keep = draws[:, 1] > 0
    lo, hi = np.percentile(draws[keep, 0] / draws[keep, 1], [2.5, 97.5])
    num, den = totals.sum(axis=0)
    return {"rate": round(float(num / den), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4),
            "n": int(den), "n_problems": len(totals)}


def success(e):
    return float(e["out_correct"]), 1.0


def wrong_input(events, k=None, **match):
    return [e for e in events if not e["in_correct"] and (k is None or e["round"] == k)
            and all(e[f] == v for f, v in match.items())]


def matched(events: list[dict], chain: str, k: int, initial: dict, rng) -> dict:
    """Round k minus the same task's round-1 rate (fresh: first-attempt rate) in the other repeats."""
    if chain == "fresh":
        baseline = defaultdict(list)
        for (task, rep), correct in initial.items():
            baseline[task].append((rep, float(correct)))
    else:
        baseline = defaultdict(list)
        for e in wrong_input(events, 1):
            baseline[e["task"]].append((e["rep"], float(e["out_correct"])))
    paired = []
    for e in wrong_input(events, k):
        others = [v for rep, v in baseline[e["task"]] if rep != e["rep"]]
        if others:
            paired.append({**e, "base": float(np.mean(others))})
    return {"round_k": pooled(paired, success, rng),
            "baseline": pooled(paired, lambda e: (e["base"], 1.0), rng),
            "difference": pooled(paired, lambda e: (float(e["out_correct"]) - e["base"], 1.0), rng),
            "n_dropped": len(wrong_input(events, k)) - len(paired)}


def breakage(rows: list[dict], events: dict, rng) -> dict:
    """Repairs of correct code: the probe (code that passed its visible tests, repaired once), and
    repairs in the plain chain whose input was correct but failed its visible tests."""
    probe = []
    for r in rows:
        if r["policy"] == "probe_repair_pass" and len(r["versions"]) > 1 and r["versions"][0]["correct"]:
            probe.append({"problem": r["problem_id"], "out_correct": r["versions"][1]["correct"]})
    chain = [e for e in events["plain"] if e["in_correct"]]
    return {"probe_kept_correct": pooled(probe, success, rng),
            "plain_correct_input_kept_correct": pooled(chain, success, rng)}


def analyse(rows: list[dict], rng) -> dict:
    events, initial = collect(rows), first_attempts(rows)
    out = {"by_round": {}, "by_input": {}, "no_new_code": {}, "wrong_output_passes_visible": {}, "matched": {}}
    for chain, ev in events.items():
        out["by_round"][chain] = {k: pooled(wrong_input(ev, k), success, rng) for k in ROUNDS}
        if chain != "fresh":
            out["by_input"][chain] = {f"{k}_{label}": pooled(wrong_input(ev, k, repeat_input=flag), success, rng)
                                      for k in ROUNDS[1:] for label, flag in (("new", False), ("repeat", True))}
        out["no_new_code"][chain] = {k: pooled(wrong_input(ev, k), lambda e: (float(e["no_new"]), 1.0), rng)
                                     for k in ROUNDS}
        out["wrong_output_passes_visible"][chain] = {
            k: pooled([e for e in wrong_input(ev, k) if not e["out_correct"]],
                      lambda e: (float(e["out_visible"]), 1.0), rng) for k in ROUNDS}
        out["matched"][chain] = {k: matched(ev, chain, k, initial, rng) for k in (ROUNDS if chain == "fresh" else ROUNDS[1:])}
    out["breakage"] = breakage(rows, events, rng)
    return out


def fmt(cell: dict, percent: bool = True) -> str:
    if cell["rate"] is None:
        return "none"
    s = 100 if percent else 1
    return f"{s * cell['rate']:5.1f} [{s * cell['lo']:5.1f}, {s * cell['hi']:5.1f}]  n={cell['n']}"


def text(name: str, result: dict) -> str:
    lines = [f"E3b {name}: rates in percent, pooled over events, 95% bootstrap over problems (B = {BOOT}).", ""]
    for section, title in (("by_round", "success of the k-th call on wrong code"),
                           ("no_new_code", "the k-th call returned no new code"),
                           ("wrong_output_passes_visible", "a wrong output passes the visible tests")):
        lines.append(f"== {title}")
        for chain, cells in result[section].items():
            lines.append(f"  {chain:6s}" + "".join(f"  k={k}: {fmt(cells[k])}" for k in ROUNDS))
        lines.append("")
    lines.append("== repairs in round k by input: new code, or the same prompt again after no new code")
    for chain, cells in result["by_input"].items():
        lines.append(f"  {chain:6s}" + "".join(f"  {key}: {fmt(c)}" for key, c in cells.items()))
    lines += ["", "== round k against the same task's round 1 in the other repeats (fresh: its first attempt)"]
    for chain, cells in result["matched"].items():
        for k, m in cells.items():
            lines.append(f"  {chain:6s} k={k}: round k {fmt(m['round_k'])} | baseline {fmt(m['baseline'])} | "
                         f"difference {fmt(m['difference'])} | dropped {m['n_dropped']}")
    b = result["breakage"]
    lines += ["", "== repairs of correct code that stay correct",
              f"  probe (passed visible, repaired once): {fmt(b['probe_kept_correct'])}",
              f"  plain chain, correct input that failed visible: {fmt(b['plain_correct_input_kept_correct'])}"]
    return "\n".join(lines) + "\n"


def plot(results: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 3.8), sharey=False)
    for ax, (name, result) in zip(np.atleast_1d(axes), results.items()):
        for i, (chain, label) in enumerate((("plain", "repair"), ("ask", "repair after asking"),
                                            ("fresh", "fresh attempt"))):
            cells = [result["by_round"][chain][k] for k in ROUNDS]
            keep = [k for k, c in zip(ROUNDS, cells) if c["rate"] is not None]
            if not keep:
                continue
            x = np.array(keep) + (i - 1) * 0.08
            y = np.array([100 * result["by_round"][chain][k]["rate"] for k in keep])
            err = np.array([[100 * (c["rate"] - c["lo"]), 100 * (c["hi"] - c["rate"])]
                            for c in (result["by_round"][chain][k] for k in keep)]).T
            ax.errorbar(x, y, yerr=err, marker="o", capsize=3, label=label)
            if chain == "plain":
                base = [100 * result["matched"][chain][k]["baseline"]["rate"] for k in ROUNDS[1:]]
                ax.plot(np.array(ROUNDS[1:]) + (i - 1) * 0.08, base, "x:", color="C0",
                        label="repair round 1 on the same problems (other repeats)")
        ax.set_xticks(ROUNDS)
        ax.set_xlabel("attempt number")
        ax.set_ylabel("correct after the attempt (%)")
        ax.set_title(name)
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="R5's run folder")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for short, name in DATASETS.items():
        rows = read_rules(args.run / "eval" / f"episodes_{short}.jsonl.gz")
        results[name] = analyse(rows, np.random.default_rng(SEED))
        if short == "lcb_user":
            for release in ("pre", "post"):
                subset = [r for r in rows if r["stratum"].startswith(release)]
                results[f"{name}_{release}"] = analyse(subset, np.random.default_rng(SEED))
    for name, result in results.items():
        (args.out / f"e3b_{name}.json").write_text(json.dumps(result, indent=1))
        (args.out / f"e3b_{name}.txt").write_text(text(name, result))
        print(text(name, result))
    plot({k: results[k] for k in DATASETS.values()}, args.out / "repair_by_round.png")


if __name__ == "__main__":
    main()

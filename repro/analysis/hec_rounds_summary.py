"""Q10 summary: success by round along each repair / ask path, with 95% CIs over problems.

Joins Q10's rows (repro/ask/hec_rounds.py) to Q9's round-1 outputs by (task_id, sample). Round-1
nodes take Q9's recorded labels; later nodes take Q10's.

Paths (a path stops at a visible pass; after round k the attempt holds its last node so far):
  none            N1 -> N2 -> N3
  ask_q first     Q1 -> Q2 -> Q3        realistic user, asked about the first attempt
  ask first       C1 -> C2 -> C3        whole description
  ask_q after 1   N1 -> NQ2 -> NQ3      asked after one failed plain repair
  ask after 1     N1 -> NC2 -> NC3
  ask_q after 2   N1 -> N2 -> NNQ3
  ask after 2     N1 -> N2 -> NNC3

Outputs per category group (damaged = every HumanEvalComm category except original; original):
  by_round    P(attempt holds correct code after round k), k = 1, 2, 3, over all failed attempts
  per_node    P(node correct | its parent failed its visible tests), with n
  differences paired by attempt, e.g. after 3 rounds "ask_q after 1" minus "none"
  model_comparison  (damaged) measured by-round success against Tara's model, which has one rate
              for every plain repair and one for every repair after an ask, set to Q9's measured
              round-1 rates; plus the same formula fed the measured per-node rates, which should
              reproduce the measured curve. Figure <out>.png.

  .venv/bin/python -m repro.analysis.hec_rounds_summary --rounds <Q10>/eval/rounds.jsonl --out <Q10>/eval/summary
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

Q9 = Path("repro/experiments/2026-12-04_Q9_hec_ask_train_t07_32b/eval/trajectories.jsonl")
Q9_NODES = {"N1": "none", "Q1": "ask_q", "C1": "ask"}
PATHS = {"none": ("N1", "N2", "N3"), "ask_q first": ("Q1", "Q2", "Q3"), "ask first": ("C1", "C2", "C3"),
         "ask_q after 1": ("N1", "NQ2", "NQ3"), "ask after 1": ("N1", "NC2", "NC3"),
         "ask_q after 2": ("N1", "N2", "NNQ3"), "ask after 2": ("N1", "N2", "NNC3")}
PARENT = {"N2": "N1", "N3": "N2", "Q2": "Q1", "Q3": "Q2", "C2": "C1", "C3": "C2", "NQ2": "N1", "NQ3": "NQ2",
          "NC2": "N1", "NC3": "NC2", "NNQ3": "N2", "NNC3": "N2"}
DIFFERENCES = (("ask_q after 1", "none"), ("ask after 1", "none"), ("ask_q first", "none"), ("ask first", "none"),
               ("ask_q first", "ask_q after 1"), ("ask_q after 1", "ask_q after 2"))
BOOT, SEED = 1000, 42


def load(rounds: Path, q9: Path = Q9) -> list[dict]:
    """One dict per failed attempt: problem, group, nodes {name: {correct, visible_passed}}."""
    q9_rows = {(r["task_id"], r["sample"]): r for r in map(json.loads, q9.open()) if r.get("status") == "ok"}
    out = []
    for r in map(json.loads, rounds.open()):
        if r.get("status") != "ok":
            continue
        base = q9_rows[(r["task_id"], r["sample"])]
        nodes = {n: {"correct": bool(base["repairs"][c]["correct"]), "visible_passed": bool(base["repairs"][c]["visible_passed"])}
                 for n, c in Q9_NODES.items()}
        nodes.update({n: {"correct": bool(v["correct"]), "visible_passed": bool(v["visible_passed"])} for n, v in r["nodes"].items()})
        out.append({"problem": r["problem_id"], "group": "original" if r["category"] == "original" else "damaged",
                    "key": f"{r['task_id']}#s{r['sample']}", "nodes": nodes})
    return out


def path_outcomes(nodes: dict, path: tuple) -> list[float]:
    """Correct after rounds 1..3 along the path; raises if the recording is inconsistent."""
    held, out = None, []
    for k, name in enumerate(path):
        if held is None or not held["visible_passed"]:
            if name not in nodes:
                raise KeyError(f"missing {name} after a visible failure")
            held = nodes[name]
        out.append(float(held["correct"]))
    return out


def boot(values: dict, rng_seed: int = SEED) -> dict:
    """values: problem -> list of per-attempt numbers; mean over attempts, CI by resampling problems."""
    ids = sorted(values)
    sums = np.array([sum(values[i]) for i in ids])
    counts = np.array([len(values[i]) for i in ids])
    rng = np.random.default_rng(rng_seed)
    draws = []
    for _ in range(BOOT):
        pick = rng.integers(0, len(ids), len(ids))
        draws.append(sums[pick].sum() / counts[pick].sum())
    return {"est": float(sums.sum() / counts.sum()), "lo": float(np.percentile(draws, 2.5)),
            "hi": float(np.percentile(draws, 97.5)), "n": int(counts.sum()), "problems": len(ids)}


def summarize(units: list[dict]) -> dict:
    out = {}
    for group in ("damaged", "original"):
        us = [u for u in units if u["group"] == group]
        if not us:
            continue
        outcome = {name: {u["key"]: path_outcomes(u["nodes"], p) for u in us} for name, p in PATHS.items()}
        by_round = {}
        for name in PATHS:
            by_round[name] = []
            for k in range(3):
                v = defaultdict(list)
                for u in us:
                    v[u["problem"]].append(outcome[name][u["key"]][k])
                by_round[name].append(boot(v))
        per_node = {}
        for node, parent in PARENT.items():
            v = defaultdict(list)
            for u in us:
                if parent in u["nodes"] and not u["nodes"][parent]["visible_passed"] and node in u["nodes"]:
                    v[u["problem"]].append(float(u["nodes"][node]["correct"]))
            if v:
                per_node[node] = boot(v)
        diffs = {}
        for a, b in DIFFERENCES:
            v = defaultdict(list)
            for u in us:
                v[u["problem"]].append(outcome[a][u["key"]][2] - outcome[b][u["key"]][2])
            diffs[f"{a} - {b}, after 3 rounds"] = boot(v)
        out[group] = {"attempts": len(us), "problems": len({u["problem"] for u in us}), "by_round": by_round,
                      "per_node": per_node, "differences": diffs}
    return out


FIRST = {"none": "N1", "ask_q first": "Q1", "ask first": "C1"}
ASK_AT = {"ask_q first": (0, "Q1"), "ask first": (0, "C1"), "ask_q after 1": (1, "Q1"), "ask after 1": (1, "C1"),
          "ask_q after 2": (2, "Q1"), "ask after 2": (2, "C1")}


def chain_curve(rates, phi: float) -> list[float]:
    """P(correct by round k) for a chain that repairs wrong code with rates[k] and stops at a
    visible pass; wrong code passes visibly with probability phi, correct code always does."""
    out, alive, total = [], 1.0, 0.0
    for r in rates:
        total += alive * r
        alive *= (1 - r) * (1 - phi)
        out.append(total)
    return out


def model_comparison(units: list[dict], summary: dict) -> dict:
    """Measured success by round against Tara's model, which uses one plain-repair rate for every
    plain repair and one rate for every repair after an ask (here set to Q9's measured round-1
    rates), and against the same formula with the measured per-node rates (a check of the formula)."""
    wrong = [n for u in units for n in u["nodes"].values() if not n["correct"]]
    phi = sum(n["visible_passed"] for n in wrong) / len(wrong)
    pn = summary["per_node"]
    first = {name: summary["by_round"][name][0]["est"] for name in FIRST}
    plain, out = first["none"], {"phi_repair_outputs": phi, "paths": {}}
    measured_rates = {"none": ["N2", "N3"], "ask_q first": ["Q2", "Q3"], "ask first": ["C2", "C3"],
                      "ask_q after 1": ["NQ2", "NQ3"], "ask after 1": ["NC2", "NC3"],
                      "ask_q after 2": ["N2", "NNQ3"], "ask after 2": ["N2", "NNC3"]}
    for name in PATHS:
        if name == "none":
            assumed = [plain] * 3
        else:
            k, node = ASK_AT[name]
            a = first["ask_q first" if node == "Q1" else "ask first"]
            assumed = [plain] * k + [a] * (3 - k)
        start = first.get(name, plain)
        plug = [start] + [pn[n]["est"] for n in measured_rates[name]]
        out["paths"][name] = {"measured": [s["est"] for s in summary["by_round"][name]],
                              "tara_constant_rates": chain_curve(assumed, phi),
                              "formula_with_measured_rates": chain_curve(plug, phi)}
    return out


def plot(comparison: dict, summary: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ("none", "ask_q first", "ask_q after 1", "ask first", "ask after 1")
    titles = {"none": "plain repair only", "ask_q first": "user's answer, then repair",
              "ask_q after 1": "repair, then user's answer", "ask first": "whole description, then repair",
              "ask after 1": "repair, then whole description"}
    fig, axes = plt.subplots(1, len(names), figsize=(3.3 * len(names), 3.6), sharey=True)
    for ax, name in zip(axes, names):
        rs = summary["by_round"][name]
        x = [1, 2, 3]
        est = [100 * s["est"] for s in rs]
        err = [[e - 100 * s["lo"] for e, s in zip(est, rs)], [100 * s["hi"] - e for e, s in zip(est, rs)]]
        ax.errorbar(x, est, yerr=err, fmt="o-", capsize=3, label="measured (Q10)")
        ax.plot(x, [100 * v for v in comparison["paths"][name]["tara_constant_rates"]], "s--",
                label="Tara's model, Q9's round-1 rates")
        ax.set_title(titles[name], fontsize=10)
        ax.set_xticks(x)
        ax.set_xlabel("repair round")
    axes[0].set_ylabel("% of failed attempts correct")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("HumanEvalComm, damaged descriptions: success by round, measured vs constant-rate model")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def text_report(summary: dict) -> str:
    pct = lambda s: f"{100 * s['est']:5.1f}% [{100 * s['lo']:5.1f}, {100 * s['hi']:5.1f}]"
    lines = []
    for group, g in summary.items():
        lines.append(f"== {group}: {g['attempts']} failed attempts, {g['problems']} problems")
        lines.append("  correct after round 1 / 2 / 3, by path:")
        for name, rs in g["by_round"].items():
            lines.append(f"    {name:14s} " + "   ".join(pct(s) for s in rs))
        lines.append("  per node, P(correct | parent failed its visible tests):")
        for node, s in g["per_node"].items():
            lines.append(f"    {node:5s} (from {PARENT[node]:3s}) {pct(s)}  n {s['n']}")
        lines.append("  paired differences:")
        for k, s in g["differences"].items():
            lines.append(f"    {k:40s} {100 * s['est']:+5.1f} [{100 * s['lo']:+5.1f}, {100 * s['hi']:+5.1f}] points")
        if "model_comparison" in g:
            c = g["model_comparison"]
            lines.append(f"  measured vs Tara's constant-rate model (Q9 round-1 rates; false pass of repair outputs "
                         f"{c['phi_repair_outputs']:.3f}), correct after round 1 / 2 / 3:")
            for name, p in c["paths"].items():
                f = lambda xs: " / ".join(f"{100 * x:4.1f}" for x in xs)
                lines.append(f"    {name:14s} measured {f(p['measured'])}   model {f(p['tara_constant_rates'])}"
                             f"   check (formula, measured rates) {f(p['formula_with_measured_rates'])}")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=Path, required=True)
    ap.add_argument("--q9", type=Path, default=Q9)
    ap.add_argument("--out", type=Path, required=True, help="output prefix, writes <out>.json and <out>.txt")
    args = ap.parse_args()
    units = load(args.rounds, args.q9)
    summary = summarize(units)
    damaged = [u for u in units if u["group"] == "damaged"]
    if "damaged" in summary:
        summary["damaged"]["model_comparison"] = model_comparison(damaged, summary["damaged"])
        plot(summary["damaged"]["model_comparison"], summary["damaged"], args.out.with_suffix(".png"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=1) + "\n")
    report = text_report(summary)
    args.out.with_suffix(".txt").write_text(report)
    print(report)


if __name__ == "__main__":
    main()

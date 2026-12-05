"""E6 live evaluation on HumanEvalComm (repro/modal/recovery.py::e6_main): extract and summarize.

`e6_main` runs `repro.adapters.run evaluate` once per human cost. Each run writes one folder per
(task, repeat, policy) with trajectory.json, grading.json and utility.json. The trajectories
contain the HumanEvalComm descriptions, which have no license and are not redistributed, and the
whole output is too large to commit. So:

  extract    reads a downloaded output folder and writes episodes.jsonl.gz: one row per episode
             with the actions, test results, codes, raw model responses, the questions and
             answers of an ask, correctness and utility, without the task text and prompts.
  summarize  reads episodes.jsonl.gz and writes e6_live.json / .txt / .png.

Everything is per human cost (Tara's units; x5 is paper units, and the ask price adds the
agent's question call). Estimates are means over problems of the per-problem episode mean (all
variants and repeats of a problem together), with 95% percentile bootstrap intervals over
problems, as in HEC_SPEC.md.

  - per policy: correct, utility (paper units, tara column), asks, repairs and tests per episode
  - paired differences: every policy minus fixed_retry (never ask), pomdp minus one_step_voi,
    and each planner minus always_ask and fixed_escalation
  - when each policy asks: share of episodes, share of episodes with a visible failure, and
    whether the ask came before the first repair
  - the fixed policies do not depend on the human cost except through the ask price, and every
    cost run uses the same seeds. `reproducibility` reports how often their episodes are identical
    across the cost runs; `repriced` gives each fixed policy's utility at each cost from one run
    (the first cost), so the planners can be compared with the best fixed rule at that cost
  - strata: damaged descriptions, the intact originals (placebo), and all
  - failed tasks: `evaluate` stops a task at the first episode that raises (Tara's runner raises
    when a repair returns an earlier version of the code other than the original), so that
    task's later episodes are missing. Such episodes are not a random sample: they have at
    least two repairs. `summarize` therefore keeps only tasks with every (policy, repeat)
    episode in every human-cost run, the same tasks for all policies and costs, and reports how
    many were dropped. With dropped tasks it also writes e6_live_all_episodes.*, the same
    summary over every finished episode, as a sensitivity check.

  .venv/bin/python -m repro.analysis.e6_live extract --raw <downloaded output>/eval --out <run>/eval/episodes.jsonl.gz
  .venv/bin/python -m repro.analysis.e6_live summarize --episodes <run>/eval/episodes.jsonl.gz --out <run>/eval
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

from repro.adapters.run import COST_COLUMNS
from repro.analysis.replay import BOOT, SEED, boot_mean

TARA_SCALE = 5.0
FIXED = ("fixed_retry", "fixed_escalation", "always_ask")
PLANNERS = ("one_step_voi", "pomdp", "one_step_voi_rounds", "pomdp_rounds")  # *_rounds: repro/adapters/ask_rates.py
METRICS = ("correct", "utility", "asks", "repairs", "tests")


# ---------------------------------------------------------------- extract

def call_text(call: dict | None) -> dict | None:
    if not call:
        return None
    return {k: call.get(k) for k in ("raw_response", "finish_reason", "usage", "latency_seconds") if k in call}


def episode_row(directory: Path, human_cost: float, manifest: dict) -> dict:
    trace = json.loads((directory / "trajectory.json").read_text())
    utility = json.loads((directory / "utility.json").read_text())
    grading = json.loads((directory / "grading.json").read_text())
    if trace["status"] != "submitted":
        raise ValueError(f"{directory}: trajectory status {trace['status']}")
    events = []
    for e in trace["events"]:
        if e["action"] == "generate":
            continue
        row = {"action": e["action"], "version_before": e.get("version_before")}
        if e["action"] == "test":
            row["passed"] = bool(e["observation"]["passed"])
        if e["action"] == "debug":
            row["same_code"] = e.get("same_code")
            if e.get("revisited_version") is not None:  # the repair returned an earlier version
                row["revisited_version"] = e["revisited_version"]
        if e["action"] == "ask":
            obs = e["observation"]
            row.update(hint=obs.get("hint"), user=obs.get("user"), answer_chars=obs.get("answer_chars"),
                       ask_call=call_text(e.get("ask_call")), user_call=call_text(e.get("user_call")))
        events.append(row)
    task = trace["task_id"]
    return {"human_cost": human_cost, "run": directory.parent.name, "task_id": task, "problem_id": task.split("#")[0],
            "category": task.split("#")[1], "policy": trace["policy"], "repeat": utility["repeat"], "seed": trace["seed"],
            "events": events,
            "versions": [{"code": v["code"], "call": call_text(v.get("call"))} for v in trace["versions"]],
            "final_version": trace["final_version"], "correct": bool(utility["correct"]),
            "submitted": bool(utility["submitted"]), "utility": utility["utility"], "action_cost": utility["action_cost"],
            "initial_correct": bool(grading["initial"]["passed"]),
            "priors_source": trace["priors_source"], "ask_price": manifest["ask"]["price_paper_units"]}


def extract(raw: Path) -> tuple[list[dict], list[dict]]:
    """(episodes, run manifests without the task text) from <raw>/human_cost_<c>/<timestamp>/."""
    episodes, runs = [], []
    for cost_dir in sorted(raw.glob("human_cost_*")):
        human_cost = float(cost_dir.name.removeprefix("human_cost_"))
        run_dirs = sorted(p for p in cost_dir.iterdir() if (p / "manifest.json").exists())
        if len(run_dirs) != 1:
            raise ValueError(f"{cost_dir}: expected one run, found {len(run_dirs)}")
        run = run_dirs[0]
        manifest = json.loads((run / "manifest.json").read_text())
        if manifest["settings"]["human_cost"] != human_cost:
            raise ValueError(f"{run}: manifest human cost differs from its folder")
        runs.append({"human_cost": human_cost, "run": run.name,
                     **{k: manifest.get(k) for k in ("status", "task_errors", "priors", "priors_source", "ask", "settings",
                                                    "requested_model", "decoding", "sandbox", "cost_column",
                                                    "measured_priors", "tasks_sha256", "hidden_file_sha256")},
                     "n_tasks": len(manifest["task_ids"])})
        unfinished = []
        for directory in sorted(run.glob("task*-rep*-*")):
            if not directory.is_dir():
                continue
            if (directory / "utility.json").exists():
                episodes.append(episode_row(directory, human_cost, manifest))
            else:  # the episode that raised, or one cut off by it
                number, repeat, policy = directory.name.split("-", 2)
                unfinished.append({"task_id": manifest["task_ids"][int(number.removeprefix("task"))],
                                   "repeat": int(repeat.removeprefix("rep")), "policy": policy})
        runs[-1]["unfinished_episodes"] = unfinished
    return episodes, runs


def write_episodes(episodes: list[dict], runs: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        for row in episodes:
            f.write(json.dumps(row) + "\n")
    (path.parent / "runs.json").write_text(json.dumps(runs, indent=1) + "\n")


def read_episodes(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


# ---------------------------------------------------------------- summarize

def actions(e: dict) -> list[str]:
    return [x["action"] for x in e["events"]]


def measures(e: dict) -> dict:
    acts = actions(e)
    tests = [x["passed"] for x in e["events"] if x["action"] == "test"]
    return {"correct": float(e["correct"]), "utility": e["utility"], "asks": acts.count("ask"),
            "repairs": acts.count("debug"), "tests": acts.count("test"),
            "visible_failure": float(bool(tests) and not tests[0]),
            "ask_before_first_repair": float("ask" in acts and "debug" not in acts[:acts.index("ask")])}


def by_problem(episodes: list[dict], value) -> dict:
    """problem -> mean of value(episode) over that problem's episodes."""
    groups = defaultdict(list)
    for e in episodes:
        groups[e["problem_id"]].append(value(e))
    return {q: sum(v) / len(v) for q, v in groups.items()}


def estimate(values: dict) -> dict:
    ids = sorted(values)
    return {**boot_mean(values, ids), "n_problems": len(ids)}


def paired(a: list[dict], b: list[dict], value) -> dict:
    """Mean over problems of (a - b), episodes matched by (task, repeat)."""
    index = {(e["task_id"], e["repeat"]): e for e in b}
    groups = defaultdict(list)
    for e in a:
        other = index.get((e["task_id"], e["repeat"]))
        if other is not None:
            groups[e["problem_id"]].append(value(e) - value(other))
    return {**estimate({q: sum(v) / len(v) for q, v in groups.items()}), "n_pairs": sum(map(len, groups.values()))}


def repriced_utility(e: dict, human_cost: float) -> float:
    """A fixed policy's utility if the human had cost `human_cost` (her units): its actions do not
    depend on the price, so only the ask price changes."""
    return e["utility"] + actions(e).count("ask") * TARA_SCALE * (e["human_cost"] - human_cost)


def signature(e: dict) -> tuple:
    return (tuple(actions(e)), tuple(x["passed"] for x in e["events"] if x["action"] == "test"), e["correct"],
            tuple(v["code"] for v in e["versions"]))


def reproducibility(episodes: list[dict]) -> dict:
    """Fixed policies across the cost runs: share of (task, repeat) whose episode is identical
    (same actions, test results, codes and correctness) in every run, and the same for the first
    generation alone."""
    out = {}
    for policy in sorted({e["policy"] for e in episodes}):
        groups = defaultdict(dict)
        for e in episodes:
            if e["policy"] == policy:
                groups[(e["task_id"], e["repeat"])][e["human_cost"]] = e
        full = [g for g in groups.values() if len(g) > 1]
        if not full:
            continue
        out[policy] = {"n": len(full),
                       "identical_episode": sum(len({signature(e) for e in g.values()}) == 1 for g in full) / len(full),
                       "identical_first_code": sum(len({e["versions"][0]["code"] for e in g.values()}) == 1
                                                   for g in full) / len(full),
                       "same_correctness": sum(len({e["correct"] for e in g.values()}) == 1 for g in full) / len(full)}
    return out


def complete_tasks(episodes: list[dict]) -> set:
    """Tasks with every (policy, repeat) episode in every human-cost run."""
    costs = {e["human_cost"] for e in episodes}
    cells = {(e["policy"], e["repeat"]) for e in episodes}
    seen = defaultdict(set)
    for e in episodes:
        seen[e["task_id"]].add((e["human_cost"], e["policy"], e["repeat"]))
    return {task for task, have in seen.items() if len(have) == len(costs) * len(cells)}


def summarize(episodes: list[dict], complete_only: bool = True) -> dict:
    every = episodes
    kept = complete_tasks(every)
    if complete_only:
        episodes = [e for e in every if e["task_id"] in kept]
    costs = sorted({e["human_cost"] for e in episodes})
    policies = [p for p in FIXED + PLANNERS if any(e["policy"] == p for e in episodes)]
    dropped = sorted({e["task_id"] for e in every} - kept)
    task_set = {"rule": ("tasks with every (policy, repeat) episode in every human-cost run" if complete_only
                         else "every finished episode (tasks cut short by an error included)"),
                "tasks_with_episodes": len({e["task_id"] for e in every}), "tasks_complete": len(kept),
                "tasks_incomplete": dropped, "episodes_finished": len(every),
                "problems_with_an_incomplete_task": len({t.split("#")[0] for t in dropped}),
                "incomplete_by_category": {c: sum(t.split("#")[1] == c for t in dropped)
                                           for c in sorted({t.split("#")[1] for t in dropped})}}
    strata = {"all": lambda e: True, "damaged": lambda e: e["category"] != "original",
              "original": lambda e: e["category"] == "original"}
    out = {"task_set": task_set, "human_costs": costs, "policies": policies, "bootstrap": BOOT, "seed": SEED,
           "n_episodes": len(episodes), "n_problems": len({e["problem_id"] for e in episodes}),
           "n_tasks": len({e["task_id"] for e in episodes}), "reproducibility": reproducibility(episodes), "strata": {}}
    for sname, keep in strata.items():
        rows = [e for e in episodes if keep(e)]
        if not rows:
            continue
        per_cost = {}
        for cost in costs:
            here = {p: [e for e in rows if e["human_cost"] == cost and e["policy"] == p] for p in policies}
            cell = {"policies": {}, "differences": {}, "repriced_fixed": {}}
            for p, eps in here.items():
                if not eps:
                    continue
                m = {k: estimate(by_problem(eps, lambda e, k=k: measures(e)[k])) for k in METRICS}
                failed = [e for e in eps if measures(e)["visible_failure"]]
                asked = [e for e in eps if "ask" in actions(e)]
                m.update(n_episodes=len(eps), visible_failures=len(failed),
                         asks_share_of_episodes=len(asked) / len(eps),
                         asks_share_of_visible_failures=(sum("ask" in actions(e) for e in failed) / len(failed)
                                                         if failed else None),
                         asks_without_visible_failure=sum(not measures(e)["visible_failure"] for e in asked),
                         asks_before_first_repair=(sum(measures(e)["ask_before_first_repair"] for e in asked) / len(asked)
                                                   if asked else None))
                cell["policies"][p] = m
            pairs = [(p, "fixed_retry") for p in policies if p != "fixed_retry"]
            pairs += [("pomdp", "one_step_voi"), ("pomdp_rounds", "one_step_voi_rounds"), ("pomdp_rounds", "pomdp"),
                      ("one_step_voi_rounds", "one_step_voi")]
            pairs += [(p, f) for p in PLANNERS for f in ("always_ask", "fixed_escalation")]
            for a, b in pairs:
                if here.get(a) and here.get(b):
                    cell["differences"][f"{a} - {b}"] = {
                        k: paired(here[a], here[b], lambda e, k=k: measures(e)[k]) for k in ("utility", "correct")}
            # Fixed policies at this cost, from the first cost run only (one run, repriced).
            first = costs[0]
            for p in FIXED:
                eps = [e for e in rows if e["human_cost"] == first and e["policy"] == p]
                if eps:
                    cell["repriced_fixed"][p] = estimate(by_problem(eps, lambda e: repriced_utility(e, cost)))
            per_cost[str(cost)] = cell
        out["strata"][sname] = per_cost
    return out


def text_report(summary: dict) -> str:
    fmt = lambda s: f"{s['est']:7.2f} [{s['lo']:7.2f}, {s['hi']:7.2f}]"
    pct = lambda s: f"{100 * s['est']:5.1f} [{100 * s['lo']:5.1f}, {100 * s['hi']:5.1f}]"
    share = lambda x: "    -" if x is None else f"{100 * x:5.1f}"
    lines = [f"{summary['n_episodes']} episodes, {summary['n_tasks']} tasks, {summary['n_problems']} problems; "
             f"95% bootstrap over problems (B = {summary['bootstrap']})",
             f"task set: {summary['task_set']['rule']}; {summary['task_set']['tasks_complete']} of "
             f"{summary['task_set']['tasks_with_episodes']} tasks complete, {len(summary['task_set']['tasks_incomplete'])} "
             f"incomplete (in {summary['task_set']['problems_with_an_incomplete_task']} problems; by category "
             f"{summary['task_set']['incomplete_by_category']}); {summary['task_set']['episodes_finished']} finished episodes",
             "reproducibility of each policy's episodes across the human-cost runs (same seeds):"]
    for p, r in summary["reproducibility"].items():
        lines.append(f"  {p:18s} n {r['n']:4d}  identical episode {100 * r['identical_episode']:5.1f}%  "
                     f"identical first code {100 * r['identical_first_code']:5.1f}%  "
                     f"same correctness {100 * r['same_correctness']:5.1f}%")
    for sname, per_cost in summary["strata"].items():
        for cost, cell in per_cost.items():
            lines.append(f"\n== {sname}, human cost {cost} (her units; x5 paper units, plus the question call)")
            lines.append(f"  {'policy':18s} {'correct % [95% CI]':24s} {'utility [95% CI]':28s} asks/ep  repairs/ep  "
                         f"asks: % of episodes / % of visible failures / % before first repair / n without a failure")
            for p, m in cell["policies"].items():
                lines.append(f"  {p:18s} {pct(m['correct'])}  {fmt(m['utility'])}  {m['asks']['est']:6.3f}  "
                             f"{m['repairs']['est']:6.3f}      {share(m['asks_share_of_episodes'])} / "
                             f"{share(m['asks_share_of_visible_failures'])} / {share(m['asks_before_first_repair'])} / "
                             f"{m['asks_without_visible_failure']}")
            lines.append("  paired differences (utility in paper units; correct in points):")
            for name, d in cell["differences"].items():
                lines.append(f"    {name:34s} utility {fmt(d['utility'])}   correct {pct(d['correct'])}   "
                             f"pairs {d['utility']['n_pairs']}")
            if cell["repriced_fixed"]:
                lines.append("  fixed policies repriced from the first cost run: " + "; ".join(
                    f"{p} {fmt(s)}" for p, s in cell["repriced_fixed"].items()))
    return "\n".join(lines) + "\n"


def plot(summary: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cells = summary["strata"].get("damaged") or summary["strata"]["all"]
    costs = [float(c) for c in cells]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for p in summary["policies"]:
        rows = [cells[str(c)]["policies"].get(p) for c in costs]
        if any(r is None for r in rows):
            continue
        for ax, key, scale in ((axes[0], "utility", 1), (axes[1], "correct", 100)):
            est = [scale * r[key]["est"] for r in rows]
            err = [[scale * (r[key]["est"] - r[key]["lo"]) for r in rows], [scale * (r[key]["hi"] - r[key]["est"]) for r in rows]]
            ax.errorbar(costs, est, yerr=err, marker="o", capsize=3, label=p)
        axes[2].plot(costs, [100 * (r["asks_share_of_visible_failures"] or 0) for r in rows], marker="o", label=p)
    axes[0].set_ylabel("utility per episode (paper units), 95% CI")
    axes[1].set_ylabel("correct submissions (%), 95% CI")
    axes[2].set_ylabel("asks, % of episodes with a visible failure")
    for ax in axes:
        ax.set_xlabel("human cost (Tara's units; ask price adds the question call)")
        ax.legend(fontsize=7)
    c = COST_COLUMNS["tara"]
    fig.suptitle(f"E6 live, HumanEvalComm eval split, damaged descriptions (tara column: R {c['reward']:g}, C_ver {c['verify']:g})")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("extract")
    s.add_argument("--raw", type=Path, required=True, help="the downloaded eval/ folder with human_cost_* inside")
    s.add_argument("--out", type=Path, required=True, help="episodes.jsonl.gz")
    s = sub.add_parser("summarize")
    s.add_argument("--episodes", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "extract":
        episodes, runs = extract(args.raw)
        write_episodes(episodes, runs, args.out)
        print(f"{len(episodes)} episodes from {len(runs)} runs -> {args.out}")
        for r in runs:
            print(f"  human cost {r['human_cost']}: status {r['status']}, task errors {len(r['task_errors'] or {})}, "
                  f"unfinished episodes {len(r['unfinished_episodes'])}")
        return
    episodes = read_episodes(args.episodes)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = summarize(episodes)
    variants = [("e6_live", summary)]
    if summary["task_set"]["tasks_incomplete"]:
        variants.append(("e6_live_all_episodes", summarize(episodes, complete_only=False)))
    for name, s in variants:
        (args.out / f"{name}.json").write_text(json.dumps(s, indent=1) + "\n")
        (args.out / f"{name}.txt").write_text(text_report(s))
        plot(s, args.out / f"{name}.png")
    print(text_report(summary))


if __name__ == "__main__":
    main()

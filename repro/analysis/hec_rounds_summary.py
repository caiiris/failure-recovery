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
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=Path, required=True)
    ap.add_argument("--q9", type=Path, default=Q9)
    ap.add_argument("--out", type=Path, required=True, help="output prefix, writes <out>.json and <out>.txt")
    args = ap.parse_args()
    summary = summarize(load(args.rounds, args.q9))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=1) + "\n")
    report = text_report(summary)
    args.out.with_suffix(".txt").write_text(report)
    print(report)


if __name__ == "__main__":
    main()

"""Numbers from an E1 output folder (repro/adapters/e1.py) that later work needs: how many model
calls each stage made, their tokens and latency, how often a repair returns its input unchanged,
and how many distinct calls a (task, repeat) costs. No task text or code is read into the output.

  .venv/bin/python -m repro.analysis.e1_tape_stats --out <run>/e1 --to <run>/eval/tape_stats.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from repro.adapters.all_actions import PLANNERS


def summary(values: list) -> dict:
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    return {"n": len(values), "mean": round(mean(values), 2), "median": median(values),
            "p90": ordered[int(0.9 * (len(ordered) - 1))], "max": ordered[-1], "sum": round(sum(values), 2)}


def tape_stats(out: Path) -> dict:
    calls = [json.loads(p.read_text()) for p in sorted((out / "tape" / "calls").glob("*/r*/*.json"))]
    by_kind, tokens, latency, finish = Counter(), defaultdict(lambda: defaultdict(list)), defaultdict(list), Counter()
    unchanged = defaultdict(lambda: [0, 0])
    per_unit = defaultdict(Counter)
    for e in calls:
        name = f"{e['stage']}.{e['kind']}"
        by_kind[name] += 1
        per_unit[(e["task_id"], e["repeat"])][e["stage"]] += 1
        # an ask is two model calls: the agent's questions and the user's answers
        parts = [e["call"]] if e["kind"] != "ask" else [e["call"]["ask_call"], e["call"]["user_call"]]
        for part in parts:
            usage = part.get("usage") or {}
            for field in ("prompt_tokens", "completion_tokens"):
                if usage.get(field) is not None:
                    tokens[e["kind"]][field].append(usage[field])
            if part.get("latency_seconds") is not None:
                latency[e["kind"]].append(round(part["latency_seconds"], 2))
            finish[f"{e['kind']}.{part.get('finish_reason')}"] += 1
        if e["kind"] == "repair":
            group = ("after_ask" if e["meta"]["asked"] else "plain") + (
                ".parent_passed" if e["meta"]["parent_passed"] else ".parent_failed") + (
                ".retry" if e["nth"] else ".first_try")
            same = hashlib.sha256(e["call"]["code"].encode()).hexdigest() == e["meta"]["parent"]
            unchanged[group][0] += same
            unchanged[group][1] += 1
    units = len(per_unit)
    episodes = {"rules": Counter(), "plan": Counter()}
    actions = {"rules": defaultdict(Counter), "plan": defaultdict(Counter)}
    planner_repairs = defaultdict(lambda: [0, 0])
    for stage in episodes:
        for path in (out / "episodes" / stage).glob("*.json"):
            for ep in json.loads(path.read_text()):
                episodes[stage][ep["policy"]] += 1
                for event in ep["events"]:
                    actions[stage][ep["policy"]][event["action"]] += 1
                    if event["action"] == "debug" and ep["policy"] in PLANNERS:
                        planner_repairs[ep["policy"]][0] += event["same_code"]
                        planner_repairs[ep["policy"]][1] += 1
    manifests = []
    for path in sorted((out / "manifests").glob("*.json")):
        m = json.loads(path.read_text())
        manifests.append({"file": path.name, "stage": m["stage"], "n_tasks": m["n_tasks"], "tape": m["tape"],
                          "task_errors": len(m["task_errors"]), "grade_errors": len(m.get("grade_errors", {}))})
    return {
        "kind": "e1_tape_stats_v1", "source": str(out),
        "task_repeats_with_calls": units, "distinct_calls": len(calls), "calls_by_stage_and_kind": dict(sorted(by_kind.items())),
        "model_requests": sum(2 if e["kind"] == "ask" else 1 for e in calls),
        "distinct_calls_per_task_repeat": {
            "rules": round(sum(c["rules"] for c in per_unit.values()) / units, 3) if units else None,
            "plan_added": round(sum(c["plan"] for c in per_unit.values()) / units, 3) if units else None},
        "tokens_by_kind": {k: {f: summary(v) for f, v in fields.items()} for k, fields in sorted(tokens.items())},
        "latency_seconds_by_kind": {k: summary(v) for k, v in sorted(latency.items())},
        "finish_reasons": dict(sorted(finish.items())),
        "repairs_returning_their_input": {k: {"unchanged": v[0], "n": v[1]} for k, v in sorted(unchanged.items())},
        "planner_repair_actions_returning_their_input": {k: {"unchanged": v[0], "n": v[1]}
                                                         for k, v in sorted(planner_repairs.items())},
        "episodes": {s: dict(sorted(c.items())) for s, c in episodes.items()},
        "actions_by_policy": {s: {p: dict(sorted(c.items())) for p, c in sorted(a.items())} for s, a in actions.items()},
        "manifests": manifests,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="the --out folder of the e1 stages")
    ap.add_argument("--to", type=Path, required=True)
    args = ap.parse_args()
    stats = tape_stats(args.out)
    args.to.parent.mkdir(parents=True, exist_ok=True)
    args.to.write_text(json.dumps(stats, indent=1) + "\n")
    print(f"{stats['distinct_calls']} calls over {stats['task_repeats_with_calls']} (task, repeat) -> {args.to}")


if __name__ == "__main__":
    main()

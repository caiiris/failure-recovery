"""Q7: our self-debugging on S*'s LCB v2 problems, in S*'s terms.

S* (arXiv 2502.14382, Table 1) reports Qwen2.5-Coder-32B at 47.4 -> 59.5 on LCB v2 after 2
rounds of public-test self-debugging: 12.1 / 52.6 = 23% of failures fixed. Our pre-registered
check (Q7 results.md): is 23% inside our 95% CI for the fraction of failures fixed after 2 rounds?

One label throughout: strict (public AND all hidden tests), the same as the first attempts.
The hint pilot graded repairs without the hint test (one hidden test held out), so every
round's code is regraded here on all tests with the shared grader.

  failures         first attempts that are not strictly correct (all of them, as in S*'s
                   denominator; attempts that pass the public tests cannot be self-debugged)
  fixed after k    pool attempts whose code after round min(k, rounds used) is strictly correct
  fresh k          resampling at equal calls: the problem's other first attempts (k = 1: mean
                   of the other two; k = 2: at least one of the two correct)

Bootstrap over problems (B = 1000, seed 42), ratio of sums.

  python -m repro.analysis.sstar_compare --run repro/experiments/2026-12-03_Q7_sstar_v2_selfdebug_32b
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SSTAR = {"before": 47.4, "after_2_rounds": 59.5}
SSTAR_FIXED = (SSTAR["after_2_rounds"] - SSTAR["before"]) / (100 - SSTAR["before"])
CONDITIONS = ("multi_none", "multi_reason_history")
ROUNDS = (1, 2, 3)


def strict(record: dict) -> bool:
    return bool(record["L2_public_tests"]) and record["Y"] == 1


def round_code(row: dict, k: int) -> str:
    return row["rounds"][min(k, len(row["rounds"])) - 1]["code"]


def regrade(rows: list[dict], cases: dict, workers: int = 8) -> dict:
    """(key, condition, k) -> strictly correct on all public and hidden tests."""
    from repro.ask.hint_pilot import grade

    jobs = {(r["key"], r["condition"], k): (round_code(r, k), cases[r["instance_id"]]) for r in rows for k in ROUNDS}
    unique = {}
    for job, (code, case) in jobs.items():
        unique.setdefault((code, id(case)), (code, case))

    def ok(item):
        code, case = item
        return all(grade(code, case["public"], case["starter_code"])) and \
            all(grade(code, case["private"], case["starter_code"]))

    with ThreadPoolExecutor(workers) as pool:
        result = dict(zip(unique, pool.map(ok, unique.values())))
    return {job: result[(code, id(case))] for job, (code, case) in jobs.items()}


def per_problem(records: list[dict], rows: list[dict], graded: dict, difficulty: dict) -> dict:
    """problem -> counts: attempts, correct, failures, pool, fixed[c][k], fresh[k]."""
    by_q = defaultdict(list)
    for r in records:
        by_q[r["instance_id"]].append(r)
    out = {}
    for q, rs in by_q.items():
        out[q] = {"difficulty": difficulty[q], "attempts": len(rs), "correct": sum(map(strict, rs)),
                  "failures": sum(not strict(r) for r in rs), "pool": 0,
                  "fixed": {c: {k: 0 for k in ROUNDS} for c in CONDITIONS}, "fresh": {1: 0.0, 2: 0.0}}
    pool_keys = sorted({(r["key"], r["instance_id"], r["patch_id"]) for r in rows})
    for key, q, patch in pool_keys:
        out[q]["pool"] += 1
        others = [strict(r) for r in by_q[q] if r["patch_id"] != patch]
        out[q]["fresh"][1] += sum(others) / len(others)
        out[q]["fresh"][2] += float(any(others))
    for r in rows:
        for k in ROUNDS:
            out[r["instance_id"]]["fixed"][r["condition"]][k] += graded[(r["key"], r["condition"], k)]
    return out


def boot(problems: dict, stat, b: int = 1000, seed: int = 42) -> dict:
    ids = sorted(problems)
    point = stat([problems[q] for q in ids])
    rng = np.random.default_rng(seed)
    vals = [stat([problems[ids[i]] for i in rng.integers(0, len(ids), len(ids))]) for _ in range(b)]
    vals = [v for v in vals if v is not None]
    if point is None or not vals:
        return {"est": point, "lo": None, "hi": None}
    return {"est": point, "lo": float(np.percentile(vals, 2.5)), "hi": float(np.percentile(vals, 97.5))}


def ratio(num, den):
    def stat(ps):
        d = sum(den(p) for p in ps)
        return None if d == 0 else 100 * sum(num(p) for p in ps) / d
    return stat


def summarize(problems: dict) -> dict:
    out = {"sstar": {**SSTAR, "fraction_of_failures_fixed_pct": round(100 * SSTAR_FIXED, 1)},
           "n_problems": len(problems), "n_attempts": sum(p["attempts"] for p in problems.values()),
           "n_failures": sum(p["failures"] for p in problems.values()),
           "n_pool": sum(p["pool"] for p in problems.values())}
    groups = {"all": problems, **{d: {q: p for q, p in problems.items() if p["difficulty"] == d}
                                  for d in ("easy", "medium", "hard")}}
    for name, ps in groups.items():
        g = {"problems": len(ps), "attempts": sum(p["attempts"] for p in ps.values()),
             "failures": sum(p["failures"] for p in ps.values()), "pool": sum(p["pool"] for p in ps.values()),
             "first_attempt_correct_pct": boot(ps, ratio(lambda p: p["correct"], lambda p: p["attempts"]))}
        for c in CONDITIONS:
            for k in ROUNDS:
                fixed = lambda p, c=c, k=k: p["fixed"][c][k]
                g[f"{c}_r{k}"] = {
                    "fraction_of_failures_fixed_pct": boot(ps, ratio(fixed, lambda p: p["failures"])),
                    "pool_repair_pct": boot(ps, ratio(fixed, lambda p: p["pool"])),
                    "accuracy_pct": boot(ps, ratio(lambda p, f=fixed: p["correct"] + f(p), lambda p: p["attempts"]))}
        for k in (1, 2):
            fresh = lambda p, k=k: p["fresh"][k]
            g[f"fresh_{k}"] = {"fraction_of_failures_fixed_pct": boot(ps, ratio(fresh, lambda p: p["failures"])),
                               "pool_repair_pct": boot(ps, ratio(fresh, lambda p: p["pool"]))}
        g["reason_history_minus_none_r2_pool"] = boot(ps, lambda pp: None if not sum(p["pool"] for p in pp) else
                                                      100 * sum(p["fixed"]["multi_reason_history"][2]
                                                                - p["fixed"]["multi_none"][2] for p in pp)
                                                      / sum(p["pool"] for p in pp))
        out[name] = g
    r2 = out["all"]["multi_reason_history_r2"]["fraction_of_failures_fixed_pct"]
    out["check"] = {"rule": "reproduced iff S*'s 23% lies inside our CI for the fraction of failures fixed after "
                            "2 rounds (multi_reason_history, closest to S*)",
                    "ours": r2, "reproduced": r2["lo"] <= 100 * SSTAR_FIXED <= r2["hi"]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    args = ap.parse_args()
    from repro.adapters.lcb_tasks import LCBTests, select_problems
    records = [json.loads(l) for l in (args.run / "gen/qwen25_32b/critic_results.jsonl").read_text().splitlines()]
    rows = [json.loads(l) for l in (args.run / "eval/trajectories.jsonl").read_text().splitlines()]
    ids = {r["instance_id"] for r in records}
    meta = [p for p in select_problems("all", None) if str(p["question_id"]) in ids]
    cases = LCBTests(meta).problems
    difficulty = {str(p["question_id"]): p["difficulty"] for p in meta}
    graded = regrade(rows, cases)
    (args.run / "eval/regraded_rounds.json").write_text(json.dumps(
        [{"key": k, "condition": c, "round": r, "strict": v} for (k, c, r), v in sorted(graded.items())], indent=0))
    summary = summarize(per_problem(records, rows, graded, difficulty))
    (args.run / "eval/sstar_compare.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["check"], indent=2))


if __name__ == "__main__":
    main()

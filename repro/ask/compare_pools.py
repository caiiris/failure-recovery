"""Repair success of one condition on two different problem pools, with an unpaired
bootstrap over problems (each pool resampled separately).

python -m repro.ask.compare_pools --a <trajectories.jsonl> --a-condition none \
    --b <trajectories.jsonl> --b-condition none
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def per_problem(path: Path, condition: str) -> dict[str, list[int]]:
    table = defaultdict(lambda: [0, 0])
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r["condition"] == condition:
            table[r["instance_id"]][0] += int(r["success"])
            table[r["instance_id"]][1] += 1
    return dict(table)


def compare(a: dict, b: dict, boot: int = 1000, seed: int = 42) -> dict:
    a_arr, b_arr = np.array(list(a.values())), np.array(list(b.values()))

    def rate(arr):
        return arr[:, 0].sum() / arr[:, 1].sum()

    rng = np.random.default_rng(seed)
    diffs, ra, rb = [], [], []
    for _ in range(boot):
        sa = a_arr[rng.integers(0, len(a_arr), len(a_arr))]
        sb = b_arr[rng.integers(0, len(b_arr), len(b_arr))]
        ra.append(rate(sa)), rb.append(rate(sb)), diffs.append(rate(sa) - rate(sb))

    def ci(v):
        return [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]

    def side(arr, draws):
        return {"n_problems": len(arr), "n": int(arr[:, 1].sum()), "successes": int(arr[:, 0].sum()),
                "problems_solved": int((arr[:, 0] > 0).sum()), "rate": round(float(rate(arr)), 3), "ci95": ci(draws)}

    return {"a": side(a_arr, ra), "b": side(b_arr, rb), "diff_a_minus_b": round(float(rate(a_arr) - rate(b_arr)), 3),
            "diff_ci95": ci(diffs), "bootstrap": {"B": boot, "seed": seed, "over": "problems, unpaired"}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--a-condition", required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--b-condition", required=True)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = compare(per_problem(args.a, args.a_condition), per_problem(args.b, args.b_condition), args.boot, args.seed)
    out["a"]["source"], out["b"]["source"] = f"{args.a}:{args.a_condition}", f"{args.b}:{args.b_condition}"
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

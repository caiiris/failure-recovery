"""When would asking for help pay? A break-even check from the Q2 and Q4 pilots.

Idea: if asking raises repair success by d (as a fraction), and a correct answer is worth R,
asking is worth about R * d. It pays only if the cost of asking is below that.
Rough bound: it assumes help only changes one repair's chance of success.

We compare each help condition with Q2's `none` (paired by problem, bootstrap over problems).
The upper end of the CI gives the most that asking could be worth.

Usage:
  .venv/bin/python -m repro.analysis.ask_breakeven <Q2 folder> <Q4 folder> --out <file>.json
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

HELP_CONDITIONS = ["test_hint", "clarify", "clarify_hec", "clarify_hec_user", "okanagan"]
REWARD = 100.0     # paper's reward
C_HUMAN = [1, 2, 5, 10, 20, 50]


def load(folder):
    rows = [json.loads(l) for l in open(Path(folder) / "eval" / "trajectories.jsonl")]
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["condition"]][r["instance_id"]].append(int(r["success"]))
    return by


def rate(d, ids):
    num = sum(sum(d[i]) for i in ids)
    den = sum(len(d[i]) for i in ids)
    return num / den


def diff_ci(d, base, n_boot=1000, seed=42):
    ids = sorted(base)
    assert sorted(d) == ids, "conditions should cover the same problems"
    est = rate(d, ids) - rate(base, ids)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        sample = [ids[rng.randrange(len(ids))] for _ in ids]
        boots.append(rate(d, sample) - rate(base, sample))
    boots.sort()
    return est, boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("q2", type=Path)
    p.add_argument("q4", type=Path)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    q2 = load(args.q2)
    q4 = load(args.q4)
    base = q2["none"]
    print("none:", round(rate(base, sorted(base)), 4), "on", len(base), "problems")

    allc = {}
    allc.update({c: q2[c] for c in q2 if c != "none"})
    allc.update({c: q4[c] for c in q4})

    report = {"reward": REWARD, "c_human": C_HUMAN, "conditions": {}}
    for c in HELP_CONDITIONS:
        if c not in allc:
            continue
        est, lo, hi = diff_ci(allc[c], base)
        # most asking could be worth: reward * upper end of the CI (0 if it is negative)
        worth_hi = REWARD * max(hi, 0.0)
        worth_est = REWARD * max(est, 0.0)
        print(c, "diff", round(est * 100, 1), "pts CI", round(lo * 100, 1), round(hi * 100, 1),
              "| worth at most", round(worth_hi, 1), "(point estimate", round(worth_est, 1), ")")
        pays = {str(ch): {"point_estimate": bool(ch < worth_est), "upper_ci": bool(ch < worth_hi)} for ch in C_HUMAN}
        report["conditions"][c] = {"diff": est, "lo": lo, "hi": hi,
                                   "worth_point": worth_est, "worth_upper": worth_hi, "pays_at_cost": pays}

    # needed improvement for each cost, in points (this does not depend on the data)
    need = {str(ch): 100.0 * ch / REWARD for ch in C_HUMAN}
    report["points_needed"] = need
    print("repair success must rise by (points):", need)

    if args.out:
        args.out.write_text(json.dumps(report, indent=2))
        print("wrote", args.out)


if __name__ == "__main__":
    main()

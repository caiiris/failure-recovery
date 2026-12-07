"""Does the better of 2 repairs beat 2 fresh tries? Same number of model calls.

Pool: Q2's 104 failed first tries (39 post-release problems). Q2 `none` has 2 repair samples for
each failed try. F1 has the problem's 2 other first tries (fresh tries).

  best of 2 repair = at least one of the 2 repair samples is right
  best of 2 fresh  = at least one of the 2 other first tries is right (strict label)

Picking the better one needs the answer key, so this is an upper bound for the agent.
Repair success excludes Q2's hint test, so it is a slightly easier bar than the fresh number.

Usage:
  .venv/bin/python -m repro.analysis.best_of_two <Q2 folder> <F1 qwen25_32b folder> --out <file>.json
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from repro.analysis.fresh_vs_repair import failed_pool, load, ok_strict

NAMES = ["best_of_2_repair", "best_of_2_fresh", "one_repair", "one_fresh"]
DEBUG = False


def load_repairs(q2_folder):
    # (problem, patch) -> list of 0/1 for each repair sample of the `none` condition
    rep = defaultdict(list)
    for line in open(Path(q2_folder) / "eval" / "trajectories.jsonl"):
        r = json.loads(line)
        if r["condition"] == "none":
            key = (str(r["instance_id"]), r["patch_id"])
            rep[key].append(int(r["success"]))
    return rep


def rows_by_problem(by, pool, rep):
    # one row per failed try: (best of 2 repair, best of 2 fresh, one repair, one fresh)
    byp = defaultdict(list)
    for i, bad in pool.items():
        for p in bad:
            samples = rep[(i, p)]
            assert len(samples) == 2, (i, p, samples)
            others = [ok_strict(by[i][q]) for q in by[i] if q != p]
            assert len(others) == 2
            row = (int(any(samples)), int(any(others)), sum(samples) / 2, sum(others) / 2)
            if DEBUG:
                print("   problem", i, "try", p, "repairs", samples, "others", others, "->", row)
            byp[i].append(row)
    return byp


def mean_of(byp, ids, k):
    # mean over all failed tries in these problems (a problem with more failed tries counts more)
    rows = [r for i in ids for r in byp[i]]
    return sum(r[k] for r in rows) / len(rows)


def diff_ci(byp, a, b, n_boot=1000, seed=42):
    ids = sorted(byp)
    est = mean_of(byp, ids, a) - mean_of(byp, ids, b)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        sample = [ids[rng.randrange(len(ids))] for _ in ids]
        boots.append(mean_of(byp, sample, a) - mean_of(byp, sample, b))
    boots.sort()
    return est, boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("q2", type=Path)
    p.add_argument("f1", type=Path, help="F1's qwen25_32b folder")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()

    global DEBUG
    DEBUG = args.debug

    by = load(args.f1)
    post = json.load(open(args.f1 / "heuristics_post_release_hidden.json"))["split"]
    post_ids = set(str(i) for i in post["train_ids"] + post["test_ids"])
    pool = failed_pool(by, post_ids)
    n_tries = sum(len(v) for v in pool.values())
    print("pool problems", len(pool), "failed tries", n_tries)
    assert len(pool) == 39 and n_tries == 104, "pool should match Q2 (39 problems, 104 tries)"

    rep = load_repairs(args.q2)
    byp = rows_by_problem(by, pool, rep)

    report = {"pool": {"problems": len(pool), "failed_tries": n_tries}, "rates": {}, "differences": {}}
    ids = sorted(byp)
    for k, name in enumerate(NAMES):
        report["rates"][name] = mean_of(byp, ids, k)
        print(name, round(100 * report["rates"][name], 1))
    for a, b in [(0, 1), (2, 3)]:
        est, lo, hi = diff_ci(byp, a, b)
        key = NAMES[a] + " minus " + NAMES[b]
        report["differences"][key] = {"est": est, "lo": lo, "hi": hi}
        print(key, round(100 * est, 1), "[", round(100 * lo, 1), round(100 * hi, 1), "]")

    if args.out:
        args.out.write_text(json.dumps(report, indent=2))
        print("wrote", args.out)


if __name__ == "__main__":
    main()

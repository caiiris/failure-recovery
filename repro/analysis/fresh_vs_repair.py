"""How often does a fresh try work after a failed one? Uses F1's 3 saved tries per problem.

Compare with repair (Q2 `none`: 4.8% [1.4, 9.4] on the same 104 failed tries).

Usage:
  .venv/bin/python -m repro.analysis.fresh_vs_repair <F1 qwen25_32b folder> --out <file>.json
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def ok_hidden(r):
    return int(r["Y"])


def ok_strict(r):
    return int(r["Y"] and r["L2_public_tests"])


def boot(rows, n_boot=1000, seed=42):
    # rows = list of (successes, tries) per problem. ratio of sums, resample problems
    rng = random.Random(seed)
    k = len(rows)
    total = sum(b for a, b in rows)
    est = sum(a for a, b in rows) / total
    boots = []
    for _ in range(n_boot):
        sample = [rows[rng.randrange(k)] for _ in range(k)]
        den = sum(b for a, b in sample)
        if den > 0:
            boots.append(sum(a for a, b in sample) / den)
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[int(0.975 * len(boots))]
    return {"est": est, "lo": lo, "hi": hi, "n_problems": k, "n_tries": total}


def load(folder):
    recs = [json.loads(l) for l in open(folder / "critic_results.jsonl")]
    by = defaultdict(dict)
    for r in recs:
        by[str(r["instance_id"])][r["patch_id"]] = r
    print("records", len(recs), "problems", len(by))
    for i, c in by.items():
        assert sorted(c) == [0, 1, 2], i   # every problem has tries 0, 1, 2
    return by


def second_try_after_failed_first(by, ids, ok):
    # one row per problem whose first try failed: did the second try work?
    rows = []
    for i in sorted(ids):
        c = by[i]
        if not ok(c[0]):
            rows.append((ok(c[1]), 1))
    return rows


def failed_pool(by, ids):
    # Q2's pool rule: a try that fails public AND hidden tests
    pool = {}
    for i in sorted(ids):
        bad = [p for p, r in by[i].items() if (not r["Y"]) and (not r["L2_public_tests"])]
        if bad:
            pool[i] = bad
    return pool


def fresh_after_failed(by, pool, ok, way):
    rows = []
    for i, bad in pool.items():
        num = 0.0
        for p in bad:
            if way == "other_tries":
                others = [ok(by[i][q]) for q in by[i] if q != p]
                num += sum(others) / len(others)
            elif way == "next_try":
                num += ok(by[i][(p + 1) % 3])
            elif way == "all_three_samples":
                # Iris's count, includes the failed try itself
                num += sum(ok(r) for r in by[i].values()) / 3
        rows.append((num, len(bad)))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path, help="F1's qwen25_32b folder")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    by = load(args.folder)
    post = json.load(open(args.folder / "heuristics_post_release_hidden.json"))["split"]
    post_ids = set(str(i) for i in post["train_ids"] + post["test_ids"])
    print("post release problems", len(post_ids))
    all_ids = set(by)

    report = {"second_try_after_failed_first": {}, "fresh_vs_failed_pool": {}}

    print("\n-- second try after a failed first try --")
    for label, ok in [("hidden", ok_hidden), ("strict", ok_strict)]:
        for name, ids in [("all_207", all_ids), ("post_release_45", post_ids)]:
            rows = second_try_after_failed_first(by, ids, ok)
            r = boot(rows)
            r["successes"] = sum(a for a, b in rows)
            report["second_try_after_failed_first"][label + "/" + name] = r
            print(label, name, "first try failed on", r["n_tries"], "| second try right", r["successes"],
                  "=", round(r["est"], 3), "[", round(r["lo"], 3), round(r["hi"], 3), "]")

    print("\n-- fresh try vs the 104 failed tries (Q2's pool) --")
    pool = failed_pool(by, post_ids)
    n_failed = sum(len(v) for v in pool.values())
    print("pool problems", len(pool), "failed tries", n_failed)
    assert len(pool) == 39 and n_failed == 104, "pool should match Q2 (39 problems, 104 tries)"
    n_any = sum(1 for i in pool if any(ok_strict(r) for r in by[i].values()))
    print("pool problems with any strict-correct try:", n_any)
    report["pool"] = {"problems": len(pool), "failed_tries": n_failed, "problems_with_any_strict_correct": n_any}
    for label, ok in [("hidden", ok_hidden), ("strict", ok_strict)]:
        for way in ["other_tries", "next_try", "all_three_samples"]:
            r = boot(fresh_after_failed(by, pool, ok, way))
            report["fresh_vs_failed_pool"][label + "/" + way] = r
            print(label, way, round(r["est"], 3), "[", round(r["lo"], 3), round(r["hi"], 3), "]")

    if args.out:
        args.out.write_text(json.dumps(report, indent=2))
        print("wrote", args.out)


if __name__ == "__main__":
    main()

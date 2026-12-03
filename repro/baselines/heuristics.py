"""Heuristic orchestration baselines from Bayesian Control for Coding Agents (§5.3, App. A.6.1).

Each policy replays one problem's pre-generated candidates (the "3-patch pool",
ordered by patch_id). A candidate record needs `Y` (hidden tests pass),
`L0_syntax` and `L2_public_tests`. The first candidate's generation is sunk
cost for every policy; each later candidate costs c_gen.

Where the paper text and the released code disagree, both are implemented:
  always_verify        code:  verify candidate 0, stop (the paper's Δ=0 reference)
  always_verify_retry  text:  verify candidates in order until one passes
  best_of_3            text:  verify all 3 candidates, keep the best
  best_of_3_repo       code:  generate 2 more, verify only the last one
  gate_test            text:  public-test gate charged c_test
  gate_test_repo       code:  public-test gate charged c_syn
gate_syn and fixed_pipeline (syntax AND public tests, LLM judge dropped) have
one version each.

Usage:
  .venv/bin/python baselines/heuristics.py data/smoke_lcb_s2/qwen25_7b_ollama/critic_results.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Costs:
    c_gen: float
    c_syn: float
    c_test: float
    c_ver: float
    reward: float = 100.0


REGIMES = {
    "fast_oracle": Costs(c_gen=10, c_syn=1, c_test=1, c_ver=5),
    "slow_oracle": Costs(c_gen=10, c_syn=1, c_test=2, c_ver=90),
}


@dataclass
class Outcome:
    reward: float = 0.0
    cost: float = 0.0
    actions: list[str] = field(default_factory=list)

    @property
    def utility(self) -> float:
        return self.reward - self.cost

    def pay(self, action: str, amount: float) -> None:
        self.actions.append(action)
        self.cost += amount


def _next_candidate(out: Outcome, k: int, costs: Costs) -> None:
    if k > 0:
        out.pay("generate", costs.c_gen)


def always_verify(cands: list[dict], costs: Costs) -> Outcome:
    out = Outcome()
    out.pay("verify", costs.c_ver)
    out.reward = costs.reward * cands[0]["Y"]
    return out


def always_verify_retry(cands: list[dict], costs: Costs) -> Outcome:
    out = Outcome()
    for k, c in enumerate(cands):
        _next_candidate(out, k, costs)
        out.pay("verify", costs.c_ver)
        if c["Y"]:
            out.reward = costs.reward
            break
    return out


def best_of_3(cands: list[dict], costs: Costs) -> Outcome:
    out = Outcome()
    for k, _ in enumerate(cands[:3]):
        _next_candidate(out, k, costs)
        out.pay("verify", costs.c_ver)
    out.reward = costs.reward * max(c["Y"] for c in cands[:3])
    return out


def best_of_3_repo(cands: list[dict], costs: Costs) -> Outcome:
    out = Outcome()
    last = min(3, len(cands)) - 1
    for _ in range(last):
        out.pay("generate", costs.c_gen)
    out.pay("verify", costs.c_ver)
    out.reward = costs.reward * cands[last]["Y"]
    return out


def _gate(cands: list[dict], costs: Costs, checks: list[tuple[str, str, float]]) -> Outcome:
    """Run every check on each candidate; verify (terminal) iff all pass, else move on."""
    out = Outcome()
    for k, c in enumerate(cands):
        _next_candidate(out, k, costs)
        for action, fld, cost in checks:
            out.pay(action, cost)
        if all(c[fld] for _, fld, _ in checks):
            out.pay("verify", costs.c_ver)
            out.reward = costs.reward * c["Y"]
            return out
    out.actions.append("give_up")
    return out


def gate_syn(cands: list[dict], costs: Costs) -> Outcome:
    return _gate(cands, costs, [("syntax", "L0_syntax", costs.c_syn)])


def gate_test(cands: list[dict], costs: Costs) -> Outcome:
    return _gate(cands, costs, [("public_tests", "L2_public_tests", costs.c_test)])


def gate_test_repo(cands: list[dict], costs: Costs) -> Outcome:
    return _gate(cands, costs, [("public_tests", "L2_public_tests", costs.c_syn)])


def fixed_pipeline(cands: list[dict], costs: Costs) -> Outcome:
    return _gate(cands, costs, [("syntax", "L0_syntax", costs.c_syn),
                                ("public_tests", "L2_public_tests", costs.c_test)])


POLICIES = {
    "always_verify": always_verify,
    "always_verify_retry": always_verify_retry,
    "best_of_3": best_of_3,
    "best_of_3_repo": best_of_3_repo,
    "gate_syn": gate_syn,
    "gate_test": gate_test,
    "gate_test_repo": gate_test_repo,
    "fixed_pipeline": fixed_pipeline,
}
REFERENCE = "always_verify"


def load_pools(path: Path, label: str = "hidden") -> dict[str, list[dict]]:
    """label="hidden": Y = hidden tests pass (paper). label="strict": Y = public AND hidden
    tests pass (Tara's recovery pipeline); the hidden-only value is kept as Y_hidden."""
    pools: dict[str, list[dict]] = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            if label == "strict":
                r["Y_hidden"] = r["Y"]
                r["Y"] = int(bool(r["Y"]) and bool(r["L2_public_tests"]))
            pools.setdefault(str(r["instance_id"]), []).append(r)
    return {k: sorted(v, key=lambda r: r["patch_id"]) for k, v in pools.items()}


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 42):
    diffs = a - b
    rng = np.random.default_rng(seed)
    boots = [diffs[rng.integers(0, len(diffs), len(diffs))].mean() for _ in range(n_boot)]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(diffs.mean()), float(lo), float(hi)


def calibration_stats(pools: dict[str, list[dict]]) -> dict:
    """Prior and critic likelihoods with Beta(1,1) smoothing, as in the paper §5.4."""
    rows = [r for pool in pools.values() for r in pool]
    n1 = sum(r["Y"] for r in rows)
    stats = {"n_candidates": len(rows), "n_problems": len(pools),
             "n_Y1": n1, "prior": (n1 + 1) / (len(rows) + 2)}
    for fld in ("L0_syntax", "L2_public_tests"):
        p = {}
        for y in (1, 0):
            sub = [r for r in rows if r["Y"] == y]
            p[y] = (sum(bool(r[fld]) for r in sub) + 1) / (len(sub) + 2)
        stats[fld] = {"P_pass_Y1": p[1], "P_pass_Y0": p[0], "gamma": p[1] - p[0]}
    return stats


def calibration_ci(pools: dict[str, list[dict]], n_boot: int = 1000, seed: int = 42) -> dict:
    """95% percentile bootstrap CIs of prior, P(pass|Y) and gamma, resampling problems
    (a problem's candidates stay together)."""
    rng = np.random.default_rng(seed)
    ids = sorted(pools)
    keys = [("prior",)] + [(f, k) for f in ("L0_syntax", "L2_public_tests") for k in ("P_pass_Y1", "P_pass_Y0", "gamma")]
    draws = {k: [] for k in keys}
    for _ in range(n_boot):
        sample = {str(j): pools[ids[i]] for j, i in enumerate(rng.integers(0, len(ids), len(ids)))}
        s = calibration_stats(sample)
        for k in keys:
            draws[k].append(s[k[0]] if len(k) == 1 else s[k[0]][k[1]])
    out: dict = {}
    for k, v in draws.items():
        lo, hi = (float(x) for x in np.quantile(v, [0.025, 0.975]))
        if len(k) == 1:
            out[k[0]] = [lo, hi]
        else:
            out.setdefault(k[0], {})[k[1]] = [lo, hi]
    return out


def evaluate(pools: dict[str, list[dict]], costs: Costs, n_boot: int = 1000) -> dict:
    ids = sorted(pools)
    utils = {name: np.array([fn(pools[i], costs).utility for i in ids]) for name, fn in POLICIES.items()}
    results = {}
    for name, u in utils.items():
        d, lo, hi = paired_bootstrap_ci(u, utils[REFERENCE], n_boot)
        outs = [POLICIES[name](pools[i], costs) for i in ids]
        results[name] = {
            "mean_utility": float(u.mean()),
            "solve_rate": float(np.mean([o.reward > 0 for o in outs])),
            "mean_cost": float(np.mean([o.cost for o in outs])),
            "delta_vs_ref": d, "ci95_lo": lo, "ci95_hi": hi,
        }
    return results


def paper_split(ids: list[str], train_frac: float = 0.75, seed: int = 42) -> tuple[list[str], list[str]]:
    """Train/test partition as in the paper repo's scripts/synthesis_train_test_split.py:
    sort ids, random.Random(seed).shuffle, first n_train are train."""
    import random
    shuffled = sorted(ids)
    random.Random(seed).shuffle(shuffled)
    n_train = round(train_frac * len(shuffled))
    return sorted(shuffled[:n_train]), sorted(shuffled[n_train:])


def report_cohort(pools: dict[str, list[dict]], calib_pools: dict[str, list[dict]], n_boot: int) -> dict:
    stats = calibration_stats(calib_pools)
    print(f"{len(pools)} problems evaluated; calibration on {stats['n_problems']} problems / "
          f"{stats['n_candidates']} candidates: prior={stats['prior']:.3f}, "
          f"gamma_syn={stats['L0_syntax']['gamma']:+.3f}, gamma_test={stats['L2_public_tests']['gamma']:+.3f}")
    ci = calibration_ci(calib_pools, n_boot)
    print(f"  95% CI by problem: prior [{ci['prior'][0]:.3f}, {ci['prior'][1]:.3f}], "
          f"gamma_test [{ci['L2_public_tests']['gamma'][0]:+.3f}, {ci['L2_public_tests']['gamma'][1]:+.3f}]")
    out = {"n_problems": len(pools), "calibration": stats, "calibration_ci95": ci, "regimes": {}}
    for regime, costs in REGIMES.items():
        res = evaluate(pools, costs, n_boot)
        out["regimes"][regime] = {"costs": asdict(costs), "policies": res}
        print(f"\n=== {regime} {asdict(costs)} ===")
        print(f"  {'policy':<20} {'utility':>8} {'solved':>7} {'cost':>7}   Δ vs {REFERENCE} [95% CI]")
        for name, r in sorted(res.items(), key=lambda x: -x[1]["mean_utility"]):
            print(f"  {name:<20} {r['mean_utility']:>8.2f} {r['solve_rate']*100:>6.1f}% {r['mean_cost']:>7.2f}"
                  f"   {r['delta_vs_ref']:>+7.2f} [{r['ci95_lo']:+.2f}, {r['ci95_hi']:+.2f}]")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("records", type=Path, help="critic_results.jsonl")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--train-frac", type=float, default=0.75)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--label", choices=["hidden", "strict"], default="hidden",
                   help="hidden: Y = hidden tests (paper); strict: Y = public AND hidden tests")
    p.add_argument("--released-after", default=None,
                   help="keep only problems with LCB contest date after YYYY-MM-DD (needs the LCB cache)")
    p.add_argument("--out", type=Path, default=None, help="default: heuristics.json next to records")
    args = p.parse_args()

    pools = load_pools(args.records, args.label)
    if args.released_after:
        from repro.paper_code.lcb_harness import load_lcb
        dates = {str(r["question_id"]): r["contest_date"][:10] for r in load_lcb("all", "all", "all")}
        pools = {i: v for i, v in pools.items() if dates[i] > args.released_after}
        if not pools:
            print(f"no problems dated after {args.released_after}; nothing to report")
            return
    from repro.lcb.grader import GRADER
    graders = sorted({r.get("grader", "argv_pre_D5") for v in pools.values() for r in v})
    if graders != [GRADER]:
        print(f"WARNING: records graded with {graders}, not the shared grader {GRADER} (D5). "
              f"Prior and gamma are not comparable to the paper or across machines; "
              f"regrade with `repro.lcb.generate --regrade` first.", file=sys.stderr)
    train_ids, test_ids = paper_split(list(pools), args.train_frac, args.split_seed)
    report = {"records": str(args.records), "grader": graders, "reference": REFERENCE, "label": args.label,
              "released_after": args.released_after,
              "split": {"train_frac": args.train_frac, "split_seed": args.split_seed,
                        "train_ids": train_ids, "test_ids": test_ids},
              "cohorts": {}}

    print("##### all problems (in-sample) #####")
    report["cohorts"]["all"] = report_cohort(pools, pools, args.n_boot)
    print(f"\n##### held-out test split ({len(test_ids)} problems; prior/gamma fit on {len(train_ids)} train) #####")
    report["cohorts"]["heldout"] = report_cohort({i: pools[i] for i in test_ids},
                                                 {i: pools[i] for i in train_ids}, args.n_boot)

    out = args.out or args.records.with_name("heuristics.json")
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

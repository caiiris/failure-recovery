"""Do signals the controller can see predict when trying again pays? (no model calls)

The controllers use one pooled repair rate per fold, so a fold's fitted rates fix the same
decision for every problem (A6, A8). This checks whether something observable at the decision
"the first attempt failed its visible tests" separates attempts that a repair (or a fresh draw,
or an ask) fixes from those it does not, and whether the separated rates fall on different sides
of the rate at which the planner starts repairing.

Signals (all visible without hidden tests):
  public_frac     share of public tests the first attempt passed: none vs some (LCB only)
  siblings        how many of the problem's other first attempts passed their visible tests
                  (0, 1, 2); free only if the agent drew several samples up front
  length          completion tokens of the first attempt, below vs above the dataset median
  difficulty      LCB's label (Q7 only; the other LCB sets are medium only)
  repeat          for the second repair: whether the first repair returned the same code

Outcomes per failed first attempt (strict label): first repair correct (each recorded chain
sample, or Q9's `none`); a fresh draw correct (LCB: the share of the problem's other first
attempts that are correct; Q9: `fresh`); Q9 also `ask_q` and `ask`. Rates are means over
attempts with 95% CIs from a bootstrap over problems (B = 1000, seed 42).

Planner threshold: the repair rate at which the POMDP, after a visible failure of the first
attempt, prefers repairing to stopping (her column: submitting; paper columns: the better of
submit and give up), with the dataset's other rates at their fold means (A6 / A8 fits).

  .venv/bin/python -m repro.analysis.repair_signals --out repro/experiments/<run>/eval
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from repro.adapters import costs
from repro.adapters.run import cost_priors, default_break_ties, priors_class
from repro.analysis import replay as rp
from repro.analysis import replay_hec as rh

from real_policies import initial_belief, test_belief  # noqa: E402  (src/ on sys.path via repro.adapters)

A6 = Path("repro/experiments/2026-12-04_A6_offline_replay/eval")
A8 = Path("repro/experiments/2026-12-04_A8_hec_replay/eval")
COLUMNS = ("tara", "fast", "slow")
SEED, BOOT = 42, 1000


# ---------------------------------------------------------------- units

def lcb_units(name: str) -> list[dict]:
    """One unit per failed first attempt with a chain."""
    recording = rp.build_recording(name, A6)
    spec = rp.DATASETS[name]
    critic = {f"{r['instance_id']}_p{r['patch_id']}": r for r in
              (json.loads(l) for l in (spec["gen"] / "critic_results.jsonl").read_text().splitlines() if l.strip())}
    units = []
    for q, problem in recording.items():
        attempts = problem["attempts"]
        for i, a in enumerate(attempts):
            if a["first"]["public"] or not a["chains"]:
                continue
            others = [b for j, b in enumerate(attempts) if j != i]
            rec = critic[a["key"]]
            chains = list(a["chains"].values())
            second = [c[1]["correct"] for c in chains if len(c) > 1 and not c[0]["correct"]]
            repeat = [c[0]["code"] == a["first"]["code"] for c in chains if len(c) > 1 and not c[0]["correct"]]
            units.append({
                "problem": q, "key": a["key"],
                "signals": {"public_frac": "some" if float(rec["l2_pass_rate"]) > 0 else "none",
                            "siblings": str(sum(b["first"]["public"] for b in others)),
                            "tokens": int(rec.get("completion_tokens") or 0),
                            "difficulty": problem["difficulty"]},
                "outcomes": {"repair_1": float(np.mean([c[0]["correct"] for c in chains])),
                             "fresh": float(np.mean([b["first"]["correct"] for b in others])) if others else None},
                "second": list(zip(repeat, second))})
    return units


def hec_units() -> list[dict]:
    recording = rh.load_recording(rh.Q9, "damaged")
    rows = {json.loads(l)["task_id"] + f"#s{json.loads(l)['sample']}": json.loads(l) for l in rh.Q9.open()}
    units = []
    for q, problem in recording.items():
        for a in problem["attempts"]:
            if a["first"]["public"] or not a["repairs"]:
                continue
            usage = rows[a["key"]]["first"].get("call", {}).get("usage", {}) or {}
            units.append({
                "problem": q, "key": a["key"],
                "signals": {"siblings": str(sum(o["public"] for o in a["others"])),
                            "tokens": int(usage.get("completion_tokens") or 0)},
                "outcomes": {"repair_1": float(a["repairs"]["none"]["correct"]),
                             "fresh": float(a["repairs"]["fresh"]["correct"]),
                             "ask_q": float(a["repairs"]["ask_q"]["correct"]),
                             "ask": float(a["repairs"]["ask"]["correct"])},
                "second": []})
    return units


def add_length(units: list[dict]) -> None:
    median = float(np.median([u["signals"]["tokens"] for u in units]))
    for u in units:
        u["signals"]["length"] = "short" if u["signals"]["tokens"] <= median else "long"


# ---------------------------------------------------------------- rates

def cluster_rate(values: dict[str, list[float]], rng_seed=SEED, b=BOOT) -> dict:
    """Mean over units, bootstrap over problems (values: problem -> unit outcomes)."""
    ids = sorted(values)
    flat = [v for q in ids for v in values[q]]
    if not flat:
        return {"est": None, "lo": None, "hi": None, "n": 0, "problems": 0}
    rng = np.random.default_rng(rng_seed)
    draws = []
    for _ in range(b):
        pick = rng.integers(0, len(ids), len(ids))
        sample = [v for k in pick for v in values[ids[k]]]
        draws.append(np.mean(sample))
    return {"est": float(np.mean(flat)), "lo": float(np.percentile(draws, 2.5)),
            "hi": float(np.percentile(draws, 97.5)), "n": len(flat), "problems": len(ids)}


def strata(units: list[dict], signal: str, outcome: str) -> dict:
    groups = defaultdict(lambda: defaultdict(list))
    for u in units:
        if signal in u["signals"] and u["outcomes"].get(outcome) is not None:
            groups[u["signals"][signal]][u["problem"]].append(u["outcomes"][outcome])
    return {level: cluster_rate(v) for level, v in sorted(groups.items())}


def second_repair(units: list[dict]) -> dict:
    groups = defaultdict(lambda: defaultdict(list))
    for u in units:
        for same, ok in u["second"]:
            groups["same_code" if same else "changed"][u["problem"]].append(float(ok))
    return {level: cluster_rate(v) for level, v in sorted(groups.items())}


# ---------------------------------------------------------------- planner threshold

def mean_fit(fits: list[dict]) -> dict:
    keys = ("initial_correct", "false_pass", "repair_success", "resample_success")
    return {k: float(np.mean([f[k] for f in fits])) for k in keys}


def repairs_after_failure(rates: dict, column: str, repair: float, max_repairs: int) -> bool:
    fields = {k: rates[k] for k in ("initial_correct", "false_pass")}
    p = priors_class(column)(**fields, repair_success=repair, true_pass=1.0, allow_human=False,
                             max_repairs=max_repairs, **cost_priors(column))
    c = costs.GiveUpController("pomdp", p, False, default_break_ties(column))
    belief = test_belief(initial_belief(p), False, p)
    history = [{"action": "test"}]
    return c.choose(belief, rp.BUDGET - 1, True, False, False, False, True, {"passed": False}, history) == "debug"


def threshold(rates: dict, column: str, max_repairs: int) -> float | None:
    lo, hi = 1e-4, 0.999
    if repairs_after_failure(rates, column, lo, max_repairs):
        return 0.0
    if not repairs_after_failure(rates, column, hi, max_repairs):
        return None
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if repairs_after_failure(rates, column, mid, max_repairs) else (mid, hi)
    return hi


# ---------------------------------------------------------------- report

def analyse(name: str) -> dict:
    if name == "hec":
        units, fits = hec_units(), json.loads((A8 / "replay_hec_damaged_ask_q.json").read_text())["fits"]
        max_repairs, outcomes = rh.MAX_CALLS, ("repair_1", "fresh", "ask_q", "ask")
    else:
        units, fits = lcb_units(name), json.loads((A6 / f"replay_{name}.json").read_text())["fits"]
        max_repairs, outcomes = rp.MAX_REPAIRS, ("repair_1", "fresh")
    add_length(units)
    rates = mean_fit(fits)
    signals = sorted({s for u in units for s in u["signals"]} - {"tokens"})
    if name != "q7":
        signals = [s for s in signals if s != "difficulty"]
    return {"dataset": name, "failed_first_attempts": len(units), "problems": len({u["problem"] for u in units}),
            "fold_mean_rates": rates,
            "planner_threshold": {c: threshold(rates, c, max_repairs) for c in COLUMNS},
            "pooled": {o: strata([{**u, "signals": {"all": "all"}} for u in units], "all", o)["all"] for o in outcomes},
            "by_signal": {s: {o: strata(units, s, o) for o in outcomes} for s in signals},
            "second_repair_by_repeat": second_repair(units)}


def fmt(r: dict) -> str:
    if r["est"] is None:
        return "   n/a"
    return f"{100 * r['est']:5.1f}% [{100 * r['lo']:5.1f}, {100 * r['hi']:5.1f}]  n {r['n']:4d} / {r['problems']:3d} problems"


def text_report(res: dict) -> str:
    th = ", ".join(f"{c} {'never' if v is None else f'{100 * v:.1f}%'}" for c, v in res["planner_threshold"].items())
    lines = [f"== {res['dataset']}: {res['failed_first_attempts']} failed first attempts on {res['problems']} problems",
             f"  planner repairs after a failure when repair_success exceeds: {th}",
             "  pooled: " + "; ".join(f"{o} {fmt(r)}" for o, r in res["pooled"].items())]
    for s, by_outcome in res["by_signal"].items():
        lines.append(f"  by {s}:")
        for o, levels in by_outcome.items():
            for level, r in levels.items():
                lines.append(f"    {o:9s} {s}={level:6s} {fmt(r)}")
    if res["second_repair_by_repeat"]:
        lines.append("  second repair, by whether the first repair returned the same code:")
        for level, r in res["second_repair_by_repeat"].items():
            lines.append(f"    repair_2  {level:9s} {fmt(r)}")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--datasets", nargs="+", default=["lcb_post", "lcb_pre", "q7", "hec"],
                    choices=["lcb_post", "lcb_pre", "q7", "hec"])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results, report = {}, []
    for name in args.datasets:
        results[name] = analyse(name)
        report.append(text_report(results[name]))
        print(report[-1])
    (args.out / "repair_signals.json").write_text(json.dumps(results, indent=1))
    (args.out / "repair_signals.txt").write_text("\n".join(report))


if __name__ == "__main__":
    main()

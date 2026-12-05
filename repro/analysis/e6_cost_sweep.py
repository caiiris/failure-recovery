"""E6 cost sweep: where does Tara's controller choose to ask, given Q9's measured rates?

No model calls. Tara's `Controller` (src/real_policies.py, unchanged) with HumanEvalComm rates
from Q9's train split, swept over
  p_ask   P(fixed | repair after asking), from 0.177 (the answer adds nothing) to 0.354 (Q9's
          simulated user) and on to 0.670 (the whole description, Q9's ceiling);
  c_human the cost of asking, 0 to 6 (her other costs and the +10 / -10 reward unchanged).

p_ask is passed as helpful_repair = misleading_repair = p_ask, so her mixture
r * helpful + (1 - r) * misleading equals p_ask whatever human_reliability is.

Reported per grid cell: the action the POMDP and one-step controllers choose at the start,
after a visible failure, and after a failed plain repair; and how much the option to ask is
worth over a whole episode (POMDP value with asking allowed minus without), from the start.
`max_repairs` 3 is her default; 1 matches what Q9 measured (one repair after the failure).

Usage:
  .venv/bin/python -m repro.analysis.e6_cost_sweep --run <run folder>
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

from repro.adapters import SRC  # noqa: F401  (puts src/ on sys.path)
from real_policies import Controller, Priors, initial_belief, repair_belief, test_belief  # noqa: E402

Q9 = Path("repro/experiments/2026-12-04_Q9_hec_ask_train_t07_32b/eval/trajectories.jsonl")
P_ASK = [round(0.177 + 0.0177 * i, 4) for i in range(11)] + [0.45, 0.55, 0.670]
C_HUMAN = [round(0.1 * i, 1) for i in range(61)]
BUDGET = 7  # run_real / adapters default --max-actions
MARKS = {"simulated_user": 0.354, "no_help": 0.177, "whole_description": 0.670}


def measured_rates(path=Q9):
    """Damaged-description first attempts and repairs on Q9's train split."""
    rows = [json.loads(line) for line in open(path)]
    dam = [r for r in rows if r["category"] != "original"]
    good = [r for r in dam if r["first"]["correct"]]
    bad = [r for r in dam if not r["first"]["correct"]]
    repaired = [r for r in dam if r["repairs"]]
    return {"initial_correct": len(good) / len(dam),
            "true_pass": sum(r["first"]["visible_passed"] for r in good) / len(good),
            "false_pass": sum(r["first"]["visible_passed"] for r in bad) / len(bad),
            "repair_success": sum(r["repairs"]["none"]["correct"] for r in repaired) / len(repaired),
            "n_attempts": len(dam), "n_repaired": len(repaired)}


def priors(rates, p_ask, c_human, max_repairs, allow_human=True):
    return Priors(initial_correct=rates["initial_correct"], repair_success=rates["repair_success"],
                  false_pass=rates["false_pass"], true_pass=min(rates["true_pass"], 1.0),
                  helpful_repair=p_ask, misleading_repair=p_ask, human_cost=c_human,
                  allow_human=allow_human, max_repairs=max_repairs)


def states(p):
    """(name, choose() arguments) for the three decision points."""
    b0 = initial_belief(p)
    b1 = test_belief(b0, False, p)
    b2 = test_belief(repair_belief(b1, p, False), False, p)
    fail = {"passed": False}
    return [("start", (b0, BUDGET, False, False, False, False, False, None, [])),
            ("after_visible_failure", (b1, BUDGET - 1, True, False, False, False, True, fail,
                                       [{"action": "test"}])),
            ("after_failed_repair", (b2, BUDGET - 3, True, True, False, False, True, fail,
                                     [{"action": "test"}, {"action": "debug"}, {"action": "test"}]))]


def episode_value(p):
    c = Controller("pomdp", p, has_hints=True)
    return c.search(initial_belief(p), min(BUDGET, 5), False, False, False, False, False, p.max_repairs)


def cell(rates, p_ask, c_human, max_repairs):
    p = priors(rates, p_ask, c_human, max_repairs)
    out = {}
    for kind in ("pomdp", "one_step_voi"):
        c = Controller(kind, p, has_hints=True)
        out[kind] = {name: c.choose(*args) for name, args in states(p)}
    out["ask_option_worth"] = episode_value(p) - episode_value(priors(rates, p_ask, c_human, max_repairs, False))
    return out


def threshold(grid, kind, state, p_ask):
    """Largest swept c_human at which the controller still asks (None if it never does)."""
    asks = [c for c in C_HUMAN if grid[str(p_ask)][str(c)][kind][state] == "ask"]
    return max(asks) if asks else None


def sweep(rates, max_repairs):
    grid = {str(pa): {str(c): cell(rates, pa, c, max_repairs) for c in C_HUMAN} for pa in P_ASK}
    thresholds = {kind: {state: {str(pa): threshold(grid, kind, state, pa) for pa in P_ASK}
                         for state in ("start", "after_visible_failure", "after_failed_repair")}
                  for kind in ("pomdp", "one_step_voi")}
    return {"grid": grid, "max_c_human_that_asks": thresholds}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    args = ap.parse_args()
    rates = measured_rates()
    out = {"rates_from_q9": rates, "p_ask": P_ASK, "c_human": C_HUMAN, "budget": BUDGET, "marks": MARKS,
           "other_priors": {k: v for k, v in asdict(priors(rates, 0.354, 1.3, 3)).items()
                            if k in ("preserve_correct", "test_cost", "debug_cost", "rollback_cost")},
           "one_repair_formula": {str(pa): round(20 * (pa - rates["repair_success"]), 3) for pa in P_ASK},
           "by_max_repairs": {str(m): sweep(rates, m) for m in (3, 1)}}
    (args.run / "eval").mkdir(parents=True, exist_ok=True)
    (args.run / "eval" / "e6_cost_sweep.json").write_text(json.dumps(out, indent=2))
    for m in ("3", "1"):
        t = out["by_max_repairs"][m]["max_c_human_that_asks"]
        print(f"max_repairs {m}: largest c_human at which the controller asks")
        for kind in t:
            for state, row in t[kind].items():
                print(f"  {kind:13s} {state:22s}", "  ".join(f"{pa}:{row[str(pa)]}" for pa in P_ASK))


if __name__ == "__main__":
    main()

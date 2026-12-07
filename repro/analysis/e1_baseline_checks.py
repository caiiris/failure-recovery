"""Checks on E1's headline that a reviewer asked for, from the exported episodes (no model calls).

  .venv/bin/python -m repro.analysis.e1_baseline_checks --episodes <run>/eval/episodes_hec.jsonl.gz --out <file>.json

1. Pass-gated ask rules. `always_ask` and `fixed_escalation` submit their last repair when the
   action budget runs out, without a passing test (`src/real_policies.py`: "debug if repairs_left
   else submit", and "submit" at remaining == 0). `fixed_retry` and `fixed_resample` never do.
   The gated variant gives up instead of submitting code whose latest action was not a passing
   test. Every earlier action is the same, so its utility is exact: -G - action cost.
2. The planner against (a) the cross-fitted best rule as in `e1_summary` (reproduces the summary),
   (b) the same with the gated rules added to the rule set, (c) each single rule.
3. Headroom. `hindsight`: per task, repeat and G, the best utility any policy's saved episode
   reached. An upper bound among saved paths; it uses the hidden grade, so no agent can reach
   it. `clairvoyant`: knows whether the first attempt is correct; submits it or gives up at once.
4. Eq. 1 of the paper: with p1 and p2 fixed, the two-kinds-of-failure model predicts p3.

Same conventions as `e1_summary`: unit = problem, 95% percentile bootstrap over problems, paired
by (task, repeat). All comparisons here were made after seeing R5's results; they are descriptions.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from repro.adapters.all_actions import RULES
from repro.analysis.e1_summary import MAIN, SEED, best_rule_crossfit, boot, paired, problem_means, read_rows

GATED = ("always_ask", "fixed_escalation")
SUFFIX = "_gated"


def verified(row: dict) -> bool:
    """Did the episode end by submitting right after a passing test?"""
    return bool(row["submitted"] and len(row["actions"]) >= 2 and row["actions"][-2] == "test"
                and row["tests_passed"] and row["tests_passed"][-1])


def gate(row: dict) -> dict:
    """The row of the gated variant: give up instead of an unverified submit."""
    new = {**row, "policy": row["policy"] + SUFFIX}
    if row["submitted"] and not verified(row):
        new.update(submitted=False, utility=-row["give_up_penalty"] - row["action_cost"],
                   actions=row["actions"][:-1] + ["give_up"])
    return new


def hindsight_rows(by_policy: dict) -> list[dict]:
    best = {}
    for rows in by_policy.values():
        for r in rows:
            key = (r["task_id"], r["repeat"])
            if key not in best or r["utility"] > best[key]["utility"]:
                best[key] = r
    return [{**r, "policy": "hindsight"} for r in best.values()]


def clairvoyant_rows(rows: list[dict]) -> list[dict]:
    return [{**r, "policy": "clairvoyant", "submitted": bool(r["initial_correct"]),
             "utility": 50.0 if r["initial_correct"] else -r["give_up_penalty"]} for r in rows]


def eq1_p3(p1: float, p2: float) -> dict:
    """pi and r from p1 = pi r and p2 = p1 (1 - r) / (1 - p1); then the predicted p3."""
    keep = p2 * (1 - p1) / p1            # 1 - r
    r = 1 - keep
    pi = p1 / r
    p3 = pi * r * keep ** 2 / (1 - pi + pi * keep ** 2)
    return {"pi": pi, "r": r, "p3_predicted": p3}


def setting(rows: list[dict], rng) -> dict:
    by_policy = defaultdict(list)
    for r in rows:
        by_policy[r["policy"]].append(r)
    rules = [p for p in RULES if p in by_policy]
    saved = dict(by_policy)                                   # policies that were run
    for p in GATED:
        if p in by_policy:
            by_policy[p + SUFFIX] = [gate(r) for r in by_policy[p]]
    gated_rules = rules + [p + SUFFIX for p in GATED if p in by_policy]

    def diff(other):
        return paired(by_policy[MAIN], other, "utility", rng)

    out = {"utility": {p: boot(problem_means(by_policy[p], "utility"), rng) for p in (*gated_rules, MAIN)},
           "unverified_submit_share": {p: sum(r["submitted"] and not verified(r) for r in by_policy[p]) / len(by_policy[p])
                                       for p in (*rules, MAIN)}}
    for name, rule_set in (("crossfit_best_rule", rules), ("crossfit_best_rule_with_gated", gated_rules)):
        comparator, chosen = best_rule_crossfit(by_policy, rule_set)
        out[name] = {"chosen_by_fold": {str(k): v for k, v in chosen.items()}, f"{MAIN} - it": diff(comparator)}
    out["pomdp_minus_rule"] = {p: diff(by_policy[p]) for p in gated_rules}
    means = {p: out["utility"][p]["mean"] for p in gated_rules}
    out["best_single_rule_in_sample"] = {"as_run": max(rules, key=means.get), "with_gated": max(gated_rules, key=means.get)}
    out["headroom"] = {"hindsight - pomdp": paired(hindsight_rows(saved), by_policy[MAIN], "utility", rng),
                       "clairvoyant - pomdp": paired(clairvoyant_rows(by_policy[MAIN]), by_policy[MAIN], "utility", rng)}
    return out


def run(rows: list[dict]) -> dict:
    rng = np.random.default_rng(SEED)
    out = {"n_problems": len({r["problem_id"] for r in rows}), "settings": {}}
    for g in sorted({r["give_up_penalty"] for r in rows}):
        out["settings"][f"{g:g}"] = setting([r for r in rows if r["give_up_penalty"] == g], rng)
    return out


def render(out: dict) -> str:
    f = lambda e: f"{e['mean']:.1f} [{e['lo']:.1f}, {e['hi']:.1f}]"
    lines = [f"{out['n_problems']} problems; means over problems, 95% bootstrap over problems"]
    for g, s in out["settings"].items():
        lines += ["", f"== G = {g}",
                  "utility: " + ", ".join(f"{p} {e['mean']:.1f}" for p, e in s["utility"].items()),
                  "unverified submits (share of episodes): "
                  + ", ".join(f"{p} {v:.3f}" for p, v in s["unverified_submit_share"].items())]
        for name in ("crossfit_best_rule", "crossfit_best_rule_with_gated"):
            lines.append(f"pomdp - {name}: {f(s[name]['pomdp - it'])}   chosen {s[name]['chosen_by_fold']}")
        lines.append(f"best single rule: as run {s['best_single_rule_in_sample']['as_run']}, "
                     f"with gated {s['best_single_rule_in_sample']['with_gated']}")
        lines += [f"  pomdp - {p}: {f(e)}" for p, e in s["pomdp_minus_rule"].items()]
        lines += [f"{k}: {f(e)}" for k, e in s["headroom"].items()]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="writes <out>.json and <out>.txt")
    args = ap.parse_args()
    out = run(read_rows(args.episodes))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n")
    text = render(out)
    args.out.with_suffix(".txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

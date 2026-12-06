"""E1 tables for one task set, from the rows of `repro.adapters.e1 export` (no task text).

  .venv/bin/python -m repro.analysis.e1_summary --episodes <run>/eval/episodes.jsonl.gz \\
      --dataset humanevalcomm --out <run>/eval/summary

Everything here was fixed before the full run (EXPERIMENT_LOG.md thread 4, 2026-12-05):

  unit        a problem. Each number is the mean over problems of the problem's mean over its
              episodes (all its task variants and repeats), as in Q12 and Q13
              (repro/analysis/e6_live.py). Intervals are 95% percentile bootstraps over problems.
  pairing     a difference between two policies uses only (task, repeat) pairs both ran. The
              policies share model calls (repro/adapters/tape.py), so a pair differs only from
              the point where the two policies decide differently.
  settings    one table per give-up price G and human cost. A rule's actions do not depend on
              either, so its row at each setting is the same episodes with another price.
  primary     pomdp minus the cross-fitted best rule, utility, at each G: for each fold the rule
              with the highest mean utility on the other folds' problems is the comparator on
              that fold. Picking the best rule on the same problems it is compared on would
              favour the rule; this does not. Three primary comparisons per task set.
  secondary   pomdp minus each rule, minus one_step_voi, minus each ablation (pomdp_no_ask,
              pomdp_no_resample, pomdp_no_rollback) and minus pomdp_constant (her model). Not
              corrected for the number of comparisons; read them as descriptions.
  strata      HumanEvalComm: description category (the task id's suffix). LiveCodeBench: release
              (on or before / after the model's release date) and difficulty. Reported with their
              intervals; small cells are not interpreted alone. Any other cut is exploratory.
  ask         tasks without a user (HumanEvalComm's undamaged variants) have no ask policies, so
              a comparison with an ask rule covers only tasks that have a user (see n_pairs).

The probe (probe_repair_pass) is a measurement, not a policy; it is left out.
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from repro.adapters.all_actions import PLANNERS, PROBES, RULES

BOOT, SEED = 10000, 238
MEASURES = ("utility", "correct_submitted", "submitted", "n_test", "n_debug", "n_resample", "n_rollback", "n_ask")
MAIN, SECONDARY = "pomdp", ("one_step_voi", "pomdp_no_ask", "pomdp_no_resample", "pomdp_no_rollback", "pomdp_constant")
BEST_RULE = "best_rule_crossfit"


def read_rows(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as handle:
        rows = [json.loads(line) for line in handle]
    return [r for r in rows if r["policy"] not in PROBES]


def value(row: dict, measure: str) -> float:
    if measure == "correct_submitted":
        return float(row["correct"] and row["submitted"])
    return float(row[measure])


def strata_of(row: dict, dataset: str) -> dict:
    if dataset == "humanevalcomm":
        return {"category": row["task_id"].split("#", 1)[1] if "#" in row["task_id"] else "original"}
    release, difficulty = row["stratum"].split("_", 1)
    return {"release": release, "difficulty": difficulty}


def boot(per_problem: dict, rng) -> dict:
    """Mean over problems and a 95% percentile bootstrap over problems."""
    values = np.array([per_problem[p] for p in sorted(per_problem)], dtype=float)
    if not len(values):
        return {"mean": None, "lo": None, "hi": None, "n_problems": 0}
    draws = values[rng.integers(0, len(values), size=(BOOT, len(values)))].mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"mean": round(float(values.mean()), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4),
            "n_problems": int(len(values))}


def problem_means(rows: list[dict], measure: str) -> dict:
    groups = defaultdict(list)
    for r in rows:
        groups[r["problem_id"]].append(value(r, measure))
    return {p: sum(v) / len(v) for p, v in groups.items()}


def paired(a: list[dict], b: list[dict], measure: str, rng) -> dict:
    """Mean over problems of (a - b) on the (task, repeat) pairs both have."""
    index = {(r["task_id"], r["repeat"]): r for r in b}
    groups = defaultdict(list)
    for r in a:
        other = index.get((r["task_id"], r["repeat"]))
        if other is not None:
            groups[r["problem_id"]].append(value(r, measure) - value(other, measure))
    return {**boot({p: sum(v) / len(v) for p, v in groups.items()}, rng), "n_pairs": sum(map(len, groups.values()))}


def best_rule_crossfit(by_policy: dict, rules: list[str]) -> tuple[list[dict], dict]:
    """Rows of the comparator: on each fold, the rule with the highest mean utility (over
    problems) on the other folds. Returns (rows, {fold: rule})."""
    folds = sorted({r["fold"] for rows in by_policy.values() for r in rows})
    rows, chosen = [], {}
    for fold in folds:
        scores = {}
        for rule in rules:
            means = problem_means([r for r in by_policy[rule] if r["fold"] != fold], "utility")
            if means:
                scores[rule] = sum(means.values()) / len(means)
        if not scores:
            continue
        chosen[fold] = max(sorted(scores), key=scores.get)
        rows += [r for r in by_policy[chosen[fold]] if r["fold"] == fold]
    return rows, chosen


def table(rows: list[dict], rng, strata_rules: dict | None = None) -> dict:
    """Policy rows and paired differences for the rows of one setting (and one stratum)."""
    by_policy = defaultdict(list)
    for r in rows:
        by_policy[r["policy"]].append(r)
    rules = [p for p in RULES if p in by_policy]
    out = {"policies": {}, "differences": {}}
    for policy in [p for p in (*RULES, *PLANNERS) if p in by_policy]:
        out["policies"][policy] = {"n_episodes": len(by_policy[policy]),
                                   **{m: boot(problem_means(by_policy[policy], m), rng) for m in MEASURES}}
    if MAIN not in by_policy or not rules:
        return out
    if strata_rules is None:
        comparator, chosen = best_rule_crossfit(by_policy, rules)
    else:  # within a stratum the comparator is the one chosen on the whole task set, fold by fold
        chosen = strata_rules
        comparator = [r for fold, rule in chosen.items() for r in by_policy.get(rule, []) if r["fold"] == int(fold)]
    out["best_rule_by_fold"] = {str(k): v for k, v in chosen.items()}
    for name, other in [(BEST_RULE, comparator)] + [(p, by_policy[p]) for p in (*rules, *SECONDARY) if p in by_policy]:
        out["differences"][f"{MAIN} - {name}"] = {
            "primary": name == BEST_RULE,
            **{m: paired(by_policy[MAIN], other, m, rng) for m in ("utility", "correct_submitted")}}
    return out


def completeness(rows: list[dict]) -> dict:
    """Episodes per policy and setting, and the (task, repeat) units any policy is missing."""
    units = {(r["task_id"], r["repeat"]) for r in rows}
    with_user = {(r["task_id"], r["repeat"]) for r in rows if r["human_cost"] is not None}
    counts = defaultdict(int)
    for r in rows:
        counts[(r["policy"], r["give_up_penalty"])] += 1
    return {"units": len(units), "units_with_user": len(with_user),
            "episodes": {f"{p} @ G={g:g}": n for (p, g), n in sorted(counts.items())},
            "note": "a policy that needs a user has units_with_user episodes per setting; every other policy has units"}


def summarize(rows: list[dict], dataset: str) -> dict:
    rng = np.random.default_rng(SEED)
    settings = sorted({(r["give_up_penalty"], r["human_cost"]) for r in rows if r["human_cost"] is not None}
                      or {(r["give_up_penalty"], None) for r in rows})
    out = {"kind": "e1_summary_v1", "dataset": dataset, "bootstrap": BOOT, "seed": SEED,
           "n_problems": len({r["problem_id"] for r in rows}), "completeness": completeness(rows), "settings": []}
    for penalty, human_cost in settings:
        # tasks without a user carry human_cost None: they belong to every human-cost setting
        chosen = [r for r in rows if r["give_up_penalty"] == penalty and r["human_cost"] in (human_cost, None)]
        whole = table(chosen, rng)
        strata = {}
        for r in chosen:
            for name, level in strata_of(r, dataset).items():
                strata.setdefault(name, {}).setdefault(level, []).append(r)
        whole["strata"] = {name: {level: table(part, rng, whole.get("best_rule_by_fold", {}))
                                  for level, part in sorted(levels.items())} for name, levels in sorted(strata.items())}
        out["settings"].append({"give_up_penalty": penalty, "human_cost": human_cost, **whole})
    return out


def interval(e: dict, digits: int = 1) -> str:
    if e["mean"] is None:
        return "-"
    return f"{e['mean']:.{digits}f} [{e['lo']:.{digits}f}, {e['hi']:.{digits}f}]"


def render(summary: dict) -> str:
    lines = [f"E1 summary: {summary['dataset']}, {summary['n_problems']} problems. Means over problems, "
             f"95% bootstrap over problems (B = {summary['bootstrap']}). Utility in paper units.", ""]
    for s in summary["settings"]:
        cost = "" if s["human_cost"] is None else f", human cost {s['human_cost']:g}"
        lines += [f"== give-up price G = {s['give_up_penalty']:g}{cost}", "",
                  f"{'policy':<19}{'episodes':>9}  {'utility':<22}{'correct and submitted':<24}{'submitted':<8}"
                  f"{'tests':>7}{'repairs':>8}{'fresh':>7}{'rollb.':>7}{'asks':>6}"]
        for policy, row in s["policies"].items():
            lines.append(f"{policy:<19}{row['n_episodes']:>9}  {interval(row['utility']):<22}"
                         f"{interval(row['correct_submitted'], 3):<24}{row['submitted']['mean']:<8.3f}"
                         + "".join(f"{row[m]['mean']:>{w}.2f}" for m, w in
                                   (("n_test", 7), ("n_debug", 8), ("n_resample", 7), ("n_rollback", 7), ("n_ask", 6))))
        if s["differences"]:
            lines += ["", f"best rule by fold (chosen on the other folds): {s['best_rule_by_fold']}", "",
                      f"{'difference':<34}{'utility':<24}{'correct and submitted':<26}{'pairs':>7}{'problems':>9}"]
            for name, d in s["differences"].items():
                mark = "  PRIMARY" if d["primary"] else ""
                lines.append(f"{name:<34}{interval(d['utility']):<24}{interval(d['correct_submitted'], 3):<26}"
                             f"{d['utility']['n_pairs']:>7}{d['utility']['n_problems']:>9}{mark}")
        for name, levels in s["strata"].items():
            lines += ["", f"by {name}: {MAIN} and its difference from the best rule (utility)"]
            for level, t in levels.items():
                own = t["policies"].get(MAIN)
                d = t["differences"].get(f"{MAIN} - {BEST_RULE}")
                lines.append(f"  {level:<16}{interval(own['utility']) if own else '-':<24}"
                             f"{interval(d['utility']) if d else '-':<24}"
                             f"{(d['utility']['n_problems'] if d else 0):>5} problems")
        lines.append("")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=Path, required=True, help="episodes.jsonl.gz from `e1 export`")
    ap.add_argument("--dataset", choices=["humanevalcomm", "lcb_user", "lcb_no_user", "lcb_all"], required=True)
    ap.add_argument("--out", type=Path, required=True, help="writes <out>.json and <out>.txt")
    args = ap.parse_args()
    summary = summarize(read_rows(args.episodes), args.dataset)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=1) + "\n")
    text = render(summary)
    args.out.with_suffix(".txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

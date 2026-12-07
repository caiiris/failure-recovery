"""Reprice recorded fixed-rule episodes on a cost grid (E5, no inference).

This is a measured map of the SIX RECORDED RULES. It does not rerun a planner,
change an action, or claim what an optimized planner would do at a new price.
Only saved episode labels and action counts are read; no runner or Tape import.

  python -m repro.analysis.measured_costs --episodes <R5>/eval/episodes_hec.jsonl.gz \\
      --dataset humanevalcomm --out <new-run>/eval

Writes measured_costs_<dataset>.json and .csv into --out. Existing files are
refused. Per-problem coefficients are saved once, so all grid means can be
recomputed without raw code, model responses, or another inference call.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

RULES = ("submit_untested", "test_only", "fixed_retry", "fixed_escalation", "always_ask", "fixed_resample")
COUNTS = ("n_test", "n_debug", "n_resample", "n_rollback", "n_ask")
ACTION_FIELDS = dict(zip(("test", "debug", "resample", "rollback", "ask"), COUNTS))
FEATURES = ("correct_submitted", "submitted", *COUNTS, "charged_model_calls")
BEST = "best_rule_crossfit"
VERIFY_COSTS = (5.0, 25.0, 50.0, 75.0, 90.0)
MODEL_COSTS = (1.0, 4.5, 10.0, 20.0)
FIXED_COSTS = {"reward": 100.0, "test_cost": 2.0, "human_cost": 6.5, "rollback_cost": 2.75}


def finite_nonnegative(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(name + " must be a finite nonnegative number")
    return float(value)


def features(row):
    return {"correct_submitted": float(row["correct"] and row["submitted"]),
            "submitted": float(row["submitted"]),
            **{name: float(row[name]) for name in COUNTS},
            "charged_model_calls": float(row["n_debug"] + row["n_resample"] + row["n_ask"])}


def price(values, verify_cost, model_cost, give_up_penalty, human_cost=6.5):
    """Paper utility; ASK pays its human price plus one agent-question call."""
    spent = (2.0 * values["n_test"] + model_cost * values["charged_model_calls"]
             + 2.75 * values["n_rollback"] + human_cost * values["n_ask"])
    utility = (100.0 * values["correct_submitted"] - verify_cost * values["submitted"]
               - give_up_penalty * (1.0 - values["submitted"]) - spent)
    return utility, spent


def validate_row(row):
    for name in ("task_id", "problem_id"):
        if not isinstance(row.get(name), str) or not row[name]:
            raise ValueError("Each recorded rule row needs " + name)
    for name in ("repeat", "fold", *COUNTS):
        if type(row.get(name)) is not int or row[name] < 0:
            raise ValueError(name + " must be a nonnegative integer")
    if any(type(row.get(name)) is not bool for name in ("correct", "submitted")):
        raise ValueError("Correctness and submission labels must be Boolean")
    actions = row.get("actions")
    if (not isinstance(actions, list) or not actions or actions[-1] not in ("submit", "give_up")
            or any(action not in (*ACTION_FIELDS, "submit", "give_up") for action in actions)
            or sum(action in ("submit", "give_up") for action in actions) != 1):
        raise ValueError("Expected one recorded terminal action at the end of each rule")
    if row["submitted"] != (actions[-1] == "submit"):
        raise ValueError("Submission label disagrees with the recorded terminal action")
    if any(row[field] != actions.count(action) for action, field in ACTION_FIELDS.items()):
        raise ValueError("Saved action counts disagree with the recorded action sequence")
    # Verify the source's original E1 prices before repricing the same actions.
    human = row.get("human_cost")
    if human is None:
        if row["n_ask"]:
            raise ValueError("A recorded ask needs its original human price")
        human = 0.0
    human = finite_nonnegative(human, "source human cost")
    penalty = finite_nonnegative(row.get("give_up_penalty"), "source give-up penalty")
    original, _ = price(features(row), 50.0, 4.5, penalty, 5.0 * human)
    stored = row.get("utility")
    if type(stored) not in (int, float) or not math.isfinite(stored) or abs(stored - original) > 1e-7:
        raise ValueError("Source utility does not match E1's original costs and actions")


def behavior_signature(row):
    """Price duplicates must describe exactly the same executed rule episode."""
    names = ("problem_id", "fold", "correct", "submitted", *COUNTS, "actions",
             "tests_passed", "versions", "final_version", "initial_correct")
    return json.dumps({name: row.get(name) for name in names}, sort_keys=True)


def load_rules(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    unique, signatures, excluded = {}, {}, Counter()
    total = 0
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            total += 1
            row = json.loads(line)
            if row.get("policy") not in RULES or row.get("kind") != "rules":
                excluded[str(row.get("policy", "unknown"))] += 1
                continue
            validate_row(row)
            key = row["task_id"], row["repeat"], row["policy"]
            signature = behavior_signature(row)
            if key in unique and signatures[key] != signature:
                raise ValueError("A rule changed its recorded behavior across source price rows")
            unique.setdefault(key, row)
            signatures[key] = signature
    if not unique:
        raise ValueError("No recorded fixed-rule episodes were found")
    cohorts = {rule: {(task, repeat) for task, repeat, policy in unique if policy == rule} for rule in RULES}
    if not cohorts[RULES[0]] or any(cohorts[rule] != cohorts[RULES[0]] for rule in RULES):
        raise ValueError("All six recorded rules must cover exactly the same task/repeat cohort")
    fold_of, problem_of = {}, {}
    for row in unique.values():
        problem = row["problem_id"]
        if fold_of.setdefault(problem, row["fold"]) != row["fold"]:
            raise ValueError("A problem occurs in multiple folds")
        if problem_of.setdefault(row["task_id"], problem) != problem:
            raise ValueError("A task maps to multiple problems")
    if len(set(fold_of.values())) < 2:
        raise ValueError("Cross-fitted rule selection requires at least two problem folds")
    return list(unique.values()), {"input_rows": total, "unique_rule_episodes": len(unique),
                                  "units_per_rule": len(cohorts[RULES[0]]),
                                  "price_duplicate_rows_removed": total - sum(excluded.values()) - len(unique),
                                  "excluded_policy_rows": dict(sorted(excluded.items()))}


def problem_features(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["problem_id"], row["policy"]].append(row)
    result = []
    for (problem, rule), members in sorted(grouped.items()):
        values = [features(row) for row in members]
        result.append({"problem_id": problem, "fold": members[0]["fold"], "policy": rule,
                       "n_units": len(members),
                       **{name: sum(value[name] for value in values) / len(values) for name in FEATURES}})
    return result


def policy_mean(records, verify_cost, model_cost, penalty):
    scored = [price(record, verify_cost, model_cost, penalty) for record in records]
    return {"mean_utility": sum(value[0] for value in scored) / len(records),
            "mean_action_cost": sum(value[1] for value in scored) / len(records),
            **{name: sum(record[name] for record in records) / len(records) for name in FEATURES},
            "n_problems": len(records), "n_units": sum(record["n_units"] for record in records)}


def grid_cell(records, verify_cost, model_cost, penalty):
    by_rule = {rule: [record for record in records if record["policy"] == rule] for rule in RULES}
    policies = {rule: policy_mean(by_rule[rule], verify_cost, model_cost, penalty) for rule in RULES}
    choices, selected = {}, []
    for fold in sorted({record["fold"] for record in records}):
        scores = {rule: policy_mean([record for record in by_rule[rule] if record["fold"] != fold],
                                    verify_cost, model_cost, penalty)["mean_utility"] for rule in RULES}
        # Alphabetical ties match e1_summary.py; held-out labels never choose.
        chosen = max(sorted(RULES), key=scores.get)
        choices[str(fold)] = chosen
        selected.extend(record for record in by_rule[chosen] if record["fold"] == fold)
    best = max(value["mean_utility"] for value in policies.values())
    cell = {"verify_cost": verify_cost, "model_cost": model_cost, "give_up_penalty": penalty,
            "policies": policies,
            "point_best_rules": [rule for rule in RULES if abs(policies[rule]["mean_utility"] - best) < 1e-9],
            "crossfit_best": {"choices_by_fold": choices, **policy_mean(selected, verify_cost, model_cost, penalty)}}
    return cell, selected


def bootstrap_difference(left, right, verify_cost, model_cost, penalty, samples, rng):
    right_by_problem = {record["problem_id"]: record for record in right}
    differences = np.asarray([price(record, verify_cost, model_cost, penalty)[0]
                              - price(right_by_problem[record["problem_id"]], verify_cost, model_cost, penalty)[0]
                              for record in sorted(left, key=lambda record: record["problem_id"])])
    draws = differences[rng.integers(0, len(differences), size=(samples, len(differences)))].mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"mean": float(differences.mean()), "lo": float(low), "hi": float(high),
            "n_problems": len(differences), "n_pairs": sum(record["n_units"] for record in left)}


def analyze(path, dataset, verify_costs=VERIFY_COSTS, model_costs=MODEL_COSTS, penalties=(25.0,),
            anchors=((50.0, 4.5),), bootstrap=10000, seed=238):
    verify_costs = tuple(finite_nonnegative(value, "verify cost") for value in verify_costs)
    model_costs = tuple(finite_nonnegative(value, "model cost") for value in model_costs)
    penalties = tuple(finite_nonnegative(value, "give-up penalty") for value in penalties)
    if not verify_costs or not model_costs or not penalties or type(bootstrap) is not int or bootstrap < 1:
        raise ValueError("Provide nonempty cost grids and a positive bootstrap count")
    if any(verify not in verify_costs or model not in model_costs for verify, model in anchors):
        raise ValueError("Every requested anchor must be a cell of the declared cost grid")
    rows, validation = load_rules(path)
    records = problem_features(rows)
    cells, intervals = [], []
    rng = np.random.default_rng(seed)
    for penalty in penalties:
        for verify in verify_costs:
            for model in model_costs:
                cell, selected = grid_cell(records, verify, model, penalty)
                cells.append(cell)
                if (verify, model) not in anchors:
                    continue
                by_rule = {rule: [record for record in records if record["policy"] == rule] for rule in RULES}
                differences = {rule + " - " + BEST: bootstrap_difference(by_rule[rule], selected, verify, model,
                                                                         penalty, bootstrap, rng) for rule in RULES}
                differences[BEST + " - test_only"] = bootstrap_difference(selected, by_rule["test_only"], verify,
                                                                           model, penalty, bootstrap, rng)
                intervals.append({"verify_cost": verify, "model_cost": model, "give_up_penalty": penalty,
                                  "paired_differences": differences})
    source = Path(path)
    try:
        source_name = str(source.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        source_name = source.name
    return {"kind": "recorded_fixed_rule_cost_sweep_v1", "dataset": dataset,
            "source": {"episodes": source_name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest()},
            "evaluation": "Exact repricing of recorded fixed-rule actions; no planner reoptimization or new model calls",
            "correctness_label": "strict: recorded visible AND withheld test success",
            "cost_units": "abstract paper utility units, not dollars", "fixed_costs": FIXED_COSTS,
            "rules": list(RULES), "validation": validation,
            "n_tasks": len({row["task_id"] for row in rows}), "n_problems": len({row["problem_id"] for row in rows}),
            "folds": sorted({row["fold"] for row in rows}), "grid": cells, "anchors": intervals,
            "bootstrap": {"samples": bootstrap, "seed": seed, "unit": "problem", "interval": "95% percentile",
                          "selection": "Cross-fit rule choices fixed from the other folds; not refitted within bootstrap"},
            "per_problem": records,
            "notes": ["Only six actually recorded rules are repriced. No optimized planner performance is inferred at unrun costs.",
                      "Point-best labels and grid means are exploratory, not significance claims; paired intervals appear only at declared anchors.",
                      "First generation is free; charged_model_calls counts repair, resample, and one agent-question call per ASK.",
                      "Human price is fixed at 6.5 paper units; ASK's question call follows model_cost. Simulated-user inference is not separately priced.",
                      "Problem means weight each problem equally, averaging its recorded variants and repeats first.",
                      "Copies of the same executed rule at different source prices are deduplicated, never counted as new episodes.",
                      "Give-up remains the recorded terminal action; changing its price does not change a rule's behavior.",
                      "point_best_rules uses the full cohort descriptively; crossfit_best selects each held-out fold's rule using other folds only."]}


def write_outputs(report, output):
    output = Path(output)
    stem = "measured_costs_" + report["dataset"]
    json_path, csv_path = output/(stem + ".json"), output/(stem + ".csv")
    if json_path.exists() or csv_path.exists():
        raise FileExistsError("Use a new run/output folder; measured cost artifacts are never overwritten")
    output.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    rows = []
    for cell in report["grid"]:
        for rule, values in [*cell["policies"].items(), (BEST, cell["crossfit_best"])]:
            rows.append({"dataset": report["dataset"], "verify_cost": cell["verify_cost"],
                         "model_cost": cell["model_cost"], "give_up_penalty": cell["give_up_penalty"],
                         "policy": rule, **{name: value for name, value in values.items() if name != "choices_by_fold"},
                         "choices_by_fold": json.dumps(values.get("choices_by_fold", {}), sort_keys=True)})
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return json_path, csv_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--dataset", choices=("humanevalcomm", "lcb_user", "lcb_no_user", "lcb_all"), required=True)
    parser.add_argument("--out", type=Path, required=True, help="New output folder")
    parser.add_argument("--verify-costs", type=float, nargs="+", default=VERIFY_COSTS)
    parser.add_argument("--model-costs", type=float, nargs="+", default=MODEL_COSTS)
    parser.add_argument("--give-up-penalties", type=float, nargs="+", default=(25.0,))
    parser.add_argument("--anchor", type=float, nargs=2, action="append", metavar=("VERIFY", "MODEL"),
                        help="Anchor cell for paired problem-bootstrap intervals; default: 50 4.5")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=238)
    args = parser.parse_args()
    try:
        report = analyze(args.episodes, args.dataset, args.verify_costs, args.model_costs,
                         args.give_up_penalties, tuple(map(tuple, args.anchor or [(50.0, 4.5)])), args.bootstrap, args.seed)
        paths = write_outputs(report, args.out)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(2, "No measured cost outputs produced: " + str(error) + "\n")
    print(f"Recorded-rule cost map: {report['n_problems']} problems; {len(report['grid'])} cells; no model calls.")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()

"""Evaluate saved R5 episodes without importing a model client or a runner.

Example:
  python -m repro.analysis.final_evaluation --run-dir <R5> --out <analysis>/eval
"""
import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


RULES = ("submit_untested", "test_only", "fixed_retry", "fixed_escalation",
         "always_ask", "fixed_resample")
POLICIES = RULES + ("one_step_voi", "pomdp", "pomdp_no_ask", "pomdp_no_resample",
                    "pomdp_no_rollback", "pomdp_constant")
METRICS = ("utility", "correct_submitted", "action_cost", "n_test", "n_debug",
           "n_resample", "n_rollback", "n_ask")
LIMITATIONS = [
    "These are completed Qwen runs; helpers here make no model calls.",
    "Correctness means passing the recorded public and withheld grading tests.",
    "Action costs and utility are abstract points, not measured dollars or human time.",
    "The first generation is free in the common scoring convention.",
    "A problem is the sampling unit; variants and repeats are not independent problems.",
    "Intervals condition on the recorded folds and fitted models; they do not refit models.",
    "The best fixed rule is selected on other folds and held fixed during bootstrapping.",
    "Human assistance comes from a model acting as a user, not a human study.",
    "Raw R5 tapes are absent here; code-level regrading and new-policy replay are unavailable.",
    "R5 used the Modal subprocess harness, not the original restricted Docker backend.",
    "LiveCodeBench includes older problems; report its post-release stratum separately.",
]


def read_episodes(path):
    with gzip.open(path, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    return [r for r in rows if r["policy"] in POLICIES]


def metric_value(row, name):
    if name == "correct_submitted":
        return float(row["correct"] and row["submitted"])
    number = float(row[name])
    if not np.isfinite(number):
        raise ValueError("Non-finite metric: " + name)
    return number


def unit(row):
    return row["task_id"], row["repeat"]


def group_policies(rows):
    groups = defaultdict(list)
    folds, tasks, seen = {}, {}, set()
    for row in rows:
        key = (row["policy"], *unit(row))
        if key in seen:
            raise ValueError("Duplicate policy/task/repeat row: " + str(key))
        seen.add(key)
        problem, fold = row["problem_id"], row["fold"]
        if tasks.setdefault(row["task_id"], problem) != problem:
            raise ValueError("A task maps to more than one problem")
        if problem in folds and folds[problem] != fold:
            raise ValueError("A problem appears in more than one fold")
        folds[problem] = fold
        groups[row["policy"]].append(row)
    if not groups:
        raise ValueError("No policy episodes")
    expected = {unit(r) for r in next(iter(groups.values()))}
    for policy, records in groups.items():
        if {unit(r) for r in records} != expected:
            raise ValueError("Incomplete paired cohort for " + policy)
    if set(groups) != set(POLICIES):
        raise ValueError("Expected all twelve R5 policies")
    return groups


def problem_values(rows, names=METRICS):
    groups = defaultdict(list)
    for row in rows:
        groups[row["problem_id"]].append([metric_value(row, n) for n in names])
    return {p: np.mean(values, axis=0) for p, values in groups.items()}


def bootstrap_weights(n, draws, seed):
    if n < 2 or draws < 100:
        raise ValueError("Need at least two problems and 100 bootstrap draws")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(draws, n))
    weights = np.zeros((draws, n), dtype=np.int16)
    np.add.at(weights, (np.repeat(np.arange(draws), n), indices.ravel()), 1)
    return weights.astype(float) / n


def estimate(values, weights, family_size=1):
    values = np.asarray(values, dtype=float)
    samples = weights @ values
    low, high = np.quantile(samples, [0.025, 0.975], axis=0)
    result = {"mean": float(np.mean(values)), "lo": float(low), "hi": float(high)}
    if family_size > 1:
        tail = 0.025 / family_size
        low, high = np.quantile(samples, [tail, 1 - tail])
        result["family_ci95"] = {"lo": float(low), "hi": float(high),
                                 "method": "Bonferroni percentile bootstrap",
                                 "comparisons": family_size}
    return result


def choose_rules(groups):
    folds = sorted({r["fold"] for records in groups.values() for r in records})
    chosen, comparator = {}, []
    for fold in folds:
        scores = {}
        for rule in RULES:
            means = problem_values([r for r in groups[rule] if r["fold"] != fold], ("utility",))
            if not means:
                raise ValueError("Cannot choose a rule without other folds")
            scores[rule] = float(np.mean(list(means.values())))
        chosen[fold] = max(sorted(scores), key=scores.get)
        comparator += [r for r in groups[chosen[fold]] if r["fold"] == fold]
    return comparator, chosen


def compare(left, right, names, weights, family_size=1):
    index = {unit(r): r for r in right}
    differences = defaultdict(list)
    for row in left:
        other = index.get(unit(row))
        if other is None or row["problem_id"] != other["problem_id"]:
            raise ValueError("Missing or inconsistent paired episode")
        differences[row["problem_id"]].append(
            [metric_value(row, n) - metric_value(other, n) for n in names])
    values = np.array([np.mean(differences[p], axis=0) for p in sorted(differences)])
    result = {}
    for i, name in enumerate(names):
        result[name] = {**estimate(values[:, i], weights, family_size),
                        "n_pairs": len(left), "n_problems": len(values)}
    return result


def summarize_setting(rows, dataset, weights, family_size):
    groups = group_policies(rows)
    setting = {"experiment": "R5", "dataset": dataset, "cohort": "complete",
               "give_up_penalty": rows[0]["give_up_penalty"],
               "human_cost": rows[0]["human_cost"]}
    summaries, contrasts = [], []
    for policy in POLICIES:
        values = problem_values(groups[policy])
        matrix = np.array([values[p] for p in sorted(values)])
        metrics = {name: estimate(matrix[:, i], weights) for i, name in enumerate(METRICS)}
        summaries.append({**setting, "policy": policy, "n_problems": len(values),
                          "n_episodes": len(groups[policy]), "metrics": metrics})
    comparator, chosen = choose_rules(groups)
    comparisons = [("best_rule_crossfit", comparator)] + [(p, groups[p]) for p in POLICIES if p != "pomdp"]
    for name, other in comparisons:
        primary = name == "best_rule_crossfit"
        results = compare(groups["pomdp"], other, ("utility", "correct_submitted"),
                          weights, family_size if primary else 1)
        for metric, result in results.items():
            contrasts.append({**setting, "comparison": "pomdp - " + name,
                              "metric": metric, "primary": primary and metric == "utility",
                              **result, "best_rule_by_fold": chosen if primary else None})
    return summaries, contrasts


def flatten_rows(rows):
    flat = []
    for row in rows:
        record = {k: v for k, v in row.items() if k != "metrics"}
        for metric, values in row["metrics"].items():
            for name in ("mean", "lo", "hi"):
                record[metric + "_" + name] = values[name]
        flat.append(record)
    return flat


def write_csv(path, rows):
    if not rows:
        raise ValueError("Refusing to write an empty table")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def format_interval(record, percent=False):
    scale, digits = (100, 1) if percent else (1, 2)
    return (f"{record['mean'] * scale:.{digits}f} "
            f"[{record['lo'] * scale:.{digits}f}, {record['hi'] * scale:.{digits}f}]")


def write_tables(path, summary):
    lines = ["# Evaluation of saved Qwen runs", "",
             "Means give equal weight to problems. Brackets are 95% bootstrap intervals over problems.",
             "Costs and utility are abstract points. Correctness is the fraction of all episodes that submit passing code.", "",
             "## Primary comparison: POMDP minus the fixed rule selected on other folds", "",
             "| Dataset | Give-up penalty | Utility difference | Six-comparison adjusted interval |",
             "|---|---:|---:|---:|"]
    for row in summary["contrasts"]:
        if row["primary"]:
            adjusted = row["family_ci95"]
            lines.append(f"| {row['dataset']} | {row['give_up_penalty']} | {format_interval(row)} | "
                         f"[{adjusted['lo']:.2f}, {adjusted['hi']:.2f}] |")
    for dataset in sorted({r["dataset"] for r in summary["rows"]}):
        for penalty in (0, 25, 50):
            lines += ["", f"## {dataset}, give-up penalty {penalty}", "",
                      "| Policy | Correct submissions (%) | Utility | Action cost | Repairs | Fresh attempts | Asks |",
                      "|---|---:|---:|---:|---:|---:|---:|"]
            for row in summary["rows"]:
                if row["dataset"] != dataset or row["give_up_penalty"] != penalty:
                    continue
                m = row["metrics"]
                lines.append(f"| {row['policy']} | {format_interval(m['correct_submitted'], True)} | "
                             f"{format_interval(m['utility'])} | {format_interval(m['action_cost'])} | "
                             f"{m['n_debug']['mean']:.2f} | {m['n_resample']['mean']:.2f} | {m['n_ask']['mean']:.2f} |")
    lines += ["", "## Interpretation limits", ""]
    lines += ["- " + item for item in summary["metadata"]["limitations"]]
    path.write_text("\n".join(lines) + "\n")


def evaluate(run_dir, draws=10000, seed=238):
    files = {"humanevalcomm": run_dir / "eval/episodes_hec.jsonl.gz",
             "lcb_user": run_dir / "eval/episodes_lcb_user.jsonl.gz"}
    output = {"metadata": {"schema_version": 1, "bootstrap_unit": "problem",
              "bootstrap_draws": draws, "seed": seed, "primary_family_size": 6,
              "inputs_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files.values()},
              "limitations": LIMITATIONS}, "rows": [], "contrasts": [], "release_strata": []}
    for dataset, path in files.items():
        rows = read_episodes(path)
        weights = bootstrap_weights(len({r["problem_id"] for r in rows}), draws, seed)
        for penalty in (0, 25, 50):
            records = [r for r in rows if r["give_up_penalty"] == penalty]
            summaries, contrasts = summarize_setting(records, dataset, weights, 6)
            output["rows"] += summaries
            output["contrasts"] += contrasts
            if dataset == "lcb_user":
                for release in ("pre", "post"):
                    subset = [r for r in records if r["stratum"].split("_", 1)[0] == release]
                    n = len({r["problem_id"] for r in subset})
                    if n < 2:
                        raise ValueError("Missing recorded LiveCodeBench release stratum")
                    sub_weights = bootstrap_weights(n, draws, seed)
                    groups = group_policies(subset)
                    for policy in POLICIES:
                        values = problem_values(groups[policy])
                        matrix = np.array([values[p] for p in sorted(values)])
                        metrics = {name: estimate(matrix[:, i], sub_weights) for i, name in enumerate(METRICS)}
                        output["release_strata"].append({"experiment": "R5", "dataset": dataset,
                            "cohort": "recorded_release_" + release, "policy": policy,
                            "give_up_penalty": penalty, "human_cost": 1.3,
                            "n_problems": n, "n_episodes": len(groups[policy]), "metrics": metrics})
        print(f"Evaluated {dataset}: {len({r['problem_id'] for r in rows})} problems", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=238)
    args = parser.parse_args()
    summary = evaluate(args.run_dir, args.bootstrap, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "evaluation.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_csv(args.out / "policy_metrics.csv", flatten_rows(summary["rows"]))
    write_csv(args.out / "release_strata.csv", flatten_rows(summary["release_strata"]))
    flat = [{k: v for k, v in r.items() if k not in ("best_rule_by_fold", "family_ci95")} for r in summary["contrasts"]]
    write_csv(args.out / "paired_comparisons.csv", flat)
    write_tables(args.out / "tables.md", summary)


if __name__ == "__main__":
    main()

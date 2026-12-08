"""Package saved Q13 and A19 pilot outputs; never train, call a model, or regrade code."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path


Q13 = "2026-12-05_Q13_e6_hec_eval_rounds_32b"
A19 = "2026-12-05_A19_e7_ppo_convergence"


def read_json(path: Path, hashes: dict) -> dict:
    hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text())


def q13_coverage(folder: Path, config: dict, saved: dict, hashes: dict) -> dict:
    path = folder / "eval/episodes.jsonl.gz"
    hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    counts, keys, tasks, problems = Counter(), set(), set(), set()
    with gzip.open(path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            key = (row["human_cost"], row["task_id"], row["policy"], row["repeat"])
            if key in keys:
                raise ValueError(f"duplicate Q13 episode: {key}")
            keys.add(key)
            tasks.add(row["task_id"])
            problems.add(row["problem_id"])
            counts[row["human_cost"]] += 1
    hp = config["hyperparameters"]
    planned_per_cost = saved["task_set"]["tasks_with_episodes"] * len(hp["policies"]) * hp["repeats"]
    planned = planned_per_cost * len(hp["human_costs"])
    if len(keys) != saved["task_set"]["episodes_finished"]:
        raise ValueError("Q13 saved summary and episode count disagree")
    runs = read_json(folder / "eval/runs.json", hashes)
    return {"planned_episodes": planned, "finished_episodes": len(keys), "missing_episodes": planned - len(keys),
            "planned_variant_tasks": saved["task_set"]["tasks_with_episodes"],
            "observed_variant_tasks": len(tasks), "observed_problems": len(problems),
            "balanced_variant_tasks": saved["n_tasks"], "balanced_problems": saved["n_problems"],
            "balanced_episodes": saved["n_episodes"],
            "by_cost": [{"human_cost": cost, "planned": planned_per_cost, "finished": counts[cost],
                         "missing": planned_per_cost - counts[cost]} for cost in hp["human_costs"]],
            "manifest_statuses": [{"human_cost": run["human_cost"], "status": run["status"]} for run in runs]}


def pilot_summaries(root: Path) -> dict:
    hashes, estimates, contrasts = {}, [], []
    folder = root / Q13
    config = read_json(folder / "config.json", hashes)
    balanced = read_json(folder / "eval/e6_live.json", hashes)
    all_finished = read_json(folder / "eval/e6_live_all_episodes.json", hashes)
    coverage = q13_coverage(folder, config, balanced, hashes)
    for cohort, saved in (("balanced_complete_variants", balanced), ("all_finished_sensitivity", all_finished)):
        for cost, table in saved["strata"]["all"].items():
            for policy, values in table["policies"].items():
                metrics = {name: {"mean": values[name]["est"], "lo": values[name]["lo"],
                                  "hi": values[name]["hi"]} for name in ("correct", "utility", "asks", "repairs", "tests")}
                estimates.append({"cohort": cohort, "human_cost": float(cost), "policy": policy,
                                  "n_problems": saved["n_problems"], "n_episodes": values["n_episodes"],
                                  "metrics": metrics})
            for comparison, values in table["differences"].items():
                for metric, interval in values.items():
                    contrasts.append({"cohort": cohort, "human_cost": float(cost), "comparison": comparison,
                                      "metric": metric, "mean": interval["est"], "lo": interval["lo"],
                                      "hi": interval["hi"], "n_problems": interval["n_problems"],
                                      "n_pairs": interval["n_pairs"]})
    runs = []
    a19_config = read_json(root / A19 / "config.json", hashes)
    for path in sorted((root / A19).glob("convergence*/*/run.json")):
        run = read_json(path, hashes)
        settings = run["settings"]
        runs.append({"run": f"{path.parent.parent.name}/{path.parent.name}",
                     "dataset": "lcb_pre" if path.parent.parent.name == "convergence_pre" else "lcb_post",
                     "timesteps": settings["timesteps"], "seed": settings["seed"],
                     "training_seconds": run["training_seconds"], "rates_source": run["rates_source"],
                     "policies": run["in_model_comparison"], "cold_planning": run["cold_planning"]})
    if len(runs) != 8:
        raise ValueError(f"expected eight A19 runs, found {len(runs)}")
    return {"kind": "saved_pilot_supplement_v1", "inputs_sha256": hashes,
            "q13": {"status": "interrupted_exploratory_pilot", "coverage": coverage,
                    "code_provenance": config["git"],
                    "uncertainty": "saved 95% percentile bootstrap over base problems, B=1000, seed=42; unadjusted",
                    "policy_rows": estimates, "contrasts": contrasts,
                    "limitations": ["Balanced complete cases exclude unfinished variants and three base problems; completion may depend on difficulty.",
                                    "All-finished sensitivity has uneven policy coverage; it is not a full-split comparison.",
                                    "Earlier evaluation diagnoses informed the corrected planners; this is exploratory.",
                                    "Simulated users are Qwen, not human participants; cost is an abstract preference.",
                                    "Public benchmark splits do not remove pretraining contamination; finite tests do not prove correctness.",
                                    "Live code ran in the Modal subprocess harness, not restricted Docker."]},
            "a19": {"status": "fitted_model_simulation_pilot", "runs": runs,
                    "code_provenance": a19_config["git"],
                    "uncertainty": "saved return intervals and paired normal-approximation differences over simulated episodes; not problem-bootstrap evidence",
                    "limitations": ["Not live Qwen or recorded-trajectory evaluation: policies are scored inside A7's fitted model.",
                                    "One fold, one cost column and observation mode; default PPO settings.",
                                    "Three 200k seeds and one 1M seed per recording; the convergence check failed.",
                                    "Times are saved wall-clock measurements on one machine; cold and warm caches differ.",
                                    "E7 on R5's fitted model cannot be reconstructed from these files; the needed raw tapes are absent."]}}


def write_outputs(summary: dict, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "supplemental_pilots.json").write_text(json.dumps(summary, indent=2) + "\n")
    fields = ("experiment", "cohort", "dataset", "run", "policy_or_comparison", "human_cost", "timesteps", "seed",
              "metric", "mean", "lo", "hi", "n_problems", "n_episodes", "n_pairs", "uncertainty")
    rows = []
    for row in summary["q13"]["policy_rows"]:
        base = {"experiment": "Q13", "cohort": row["cohort"], "dataset": "humanevalcomm",
                "policy_or_comparison": row["policy"], "human_cost": row["human_cost"],
                "n_problems": row["n_problems"], "n_episodes": row["n_episodes"],
                "uncertainty": summary["q13"]["uncertainty"]}
        rows.extend(dict(base, metric=metric, **values) for metric, values in row["metrics"].items())
    for row in summary["q13"]["contrasts"]:
        rows.append({"experiment": "Q13", "cohort": row["cohort"], "dataset": "humanevalcomm",
                     "policy_or_comparison": row["comparison"], "human_cost": row["human_cost"],
                     "metric": row["metric"], "mean": row["mean"], "lo": row["lo"], "hi": row["hi"],
                     "n_problems": row["n_problems"], "n_pairs": row["n_pairs"],
                     "uncertainty": summary["q13"]["uncertainty"]})
    for run in summary["a19"]["runs"]:
        base = {"experiment": "A19", "cohort": "fitted_model_simulation", "dataset": run["dataset"],
                "run": run["run"], "timesteps": run["timesteps"], "seed": run["seed"]}
        rows.append(dict(base, policy_or_comparison="ppo", metric="training_seconds", mean=run["training_seconds"],
                         uncertainty="single saved wall-clock measurement"))
        for policy, metrics in run["policies"].items():
            for metric in ("return", "correct", "gave_up", "model_calls", "tests", "seconds_per_decision"):
                row = dict(base, policy_or_comparison=policy, metric=metric, mean=metrics[metric], n_episodes=metrics["episodes"],
                           uncertainty="no interval saved for this metric")
                if metric == "return":
                    row.update(lo=metrics["return_ci"][0], hi=metrics["return_ci"][1], uncertainty=summary["a19"]["uncertainty"])
                rows.append(row)
            if "minus_pomdp" in metrics:
                difference = metrics["minus_pomdp"]
                rows.append(dict(base, policy_or_comparison=f"{policy} - pomdp", metric="return", mean=difference["est"],
                                 lo=difference["lo"], hi=difference["hi"], n_episodes=metrics["episodes"],
                                 uncertainty="saved paired normal approximation over simulated episodes"))
        for policy, metrics in run["cold_planning"].items():
            for metric in ("seconds_per_episode", "seconds_per_decision"):
                rows.append(dict(base, policy_or_comparison=policy, metric=f"cold_{metric}", mean=metrics[metric],
                                 n_episodes=metrics["episodes"], uncertainty="single saved wall-clock measurement"))
    with (outdir / "supplemental_pilots.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", type=Path, default=Path("repro/experiments"))
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    write_outputs(pilot_summaries(args.experiments), args.outdir)


if __name__ == "__main__":
    main()

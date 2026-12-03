"""Summarize training runs, keeping checkpoint probes separate."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from fit_real_model import load_training_run, collect_counts


def known_total(values):
    known = [value for value in values if value is not None]
    if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in known):
        raise ValueError("Recorded usage, latency, and estimated cost must be finite nonnegative numbers")
    return {"total": sum(known) if len(known) == len(values) else None,
            "known_subtotal": sum(known), "known_calls": len(known),
            "unknown_calls": len(values) - len(known)}


def call_identity(call, path, version):
    if call.get("response_id"):
        return ("response", call["model"], call["response_id"])
    return ("saved_call", str(path), version)


def summarize_loaded(manifest, entries, sources, counts, provenance):
    """Build tables from validated training logs."""
    rows, unique_calls, primary = [], {}, []
    trajectory_counts = {"independent": 0, "checkpoint_branch": 0}
    calls_by_kind = {"independent": [], "checkpoint_branch": []}
    for entry in entries:
        trace, labels = entry["trace"], entry["labels"]
        kind = trace["trajectory_kind"]
        trajectory_counts[kind] += 1
        # Full source paths keep nested checkpoint branches unambiguous.
        relative = str(entry["path"])
        if kind == "independent":
            last = trace.get("final_version", len(trace["versions"]) - 1)
            original_pass = labels[0]["result"]["passed"]
            final_pass = labels[last]["result"]["passed"]
            primary.append({"task_id": trace["task_id"], "initial_correct": original_pass,
                            "final_correct": final_pass, "labels": labels,
                            "last_version": last})
        for record in trace["versions"]:
            number = record["version"]
            call = record.get("call")
            is_unique = False
            if call is not None:
                key = call_identity(call, entry["path"], number)
                if key not in unique_calls:
                    unique_calls[key] = call
                    calls_by_kind[kind].append(call)
                    is_unique = True
            inherited = kind == "checkpoint_branch" and number == 0
            parent = trace.get("parent_checkpoint", {}) if inherited else {}
            row = {"task_id": trace["task_id"], "benchmark": manifest["split_manifest"].get("benchmark"),
                   "split": "train", "trajectory_kind": kind, "trajectory_path": relative,
                   "version": number, "action": record["action"],
                   "repair_context": record.get("repair_context"),
                   "parent_trajectory": parent.get("trajectory", relative if record.get("parent_version") is not None else None),
                   "parent_version": parent.get("version", record.get("parent_version")),
                   "parent_code_sha256": record.get("parent_code_sha256"),
                   "code_sha256": record["code_sha256"],
                   "visible_pass": int(record["visible_result"]["passed"]),
                   "visible_status": record["visible_result"]["status"],
                   "offline_all_assertions_pass": int(labels[number]["result"]["passed"]),
                   "offline_visible_pass": int(labels[number]["result"]["visible_result"]["passed"]),
                   "offline_withheld_pass_secondary": int(labels[number]["result"]["withheld_result"]["passed"]),
                   "offline_grading_status": labels[number]["result"]["status"],
                   "visible_result_inherited": inherited,
                   "calibration_probe": trace.get("calibration_probe", False),
                   "api_call_counted": is_unique,
                   "response_id": call.get("response_id") if call else None,
                   "model": call.get("model") if call else None,
                   "seed": record.get("seed"),
                   "prompt_tokens": call.get("usage", {}).get("prompt_tokens") if call else None,
                   "completion_tokens": call.get("usage", {}).get("completion_tokens") if call else None,
                   "api_seconds": call.get("latency_seconds") if call else None,
                   "estimated_usd": call.get("cost_usd") if call else None,
                   "visible_test_seconds": None if inherited else record["visible_result"].get("seconds"),
                   "offline_grading_seconds": labels[number]["result"].get("seconds")}
            rows.append(row)
    if not primary or len(unique_calls) != provenance["actual_model_calls"]:
        raise ValueError("Training summary needs independent starts and consistent actual-call accounting")
    wrong_starts = [row for row in primary if not row["initial_correct"]]
    limit = manifest.get("max_repairs", max(row["last_version"] for row in primary))
    progression = []
    for repairs in range(limit + 1):
        success = sum(row["labels"][min(repairs, row["last_version"])]["result"]["passed"] for row in primary)
        progression.append({"up_to_repairs": repairs, "correct": success,
                            "n_primary": len(primary), "correctness": success / len(primary)})
    costs = {}
    for kind, calls in calls_by_kind.items():
        costs[kind] = {"actual_api_calls": len(calls),
                       "prompt_tokens": known_total([call.get("usage", {}).get("prompt_tokens") for call in calls]),
                       "completion_tokens": known_total([call.get("usage", {}).get("completion_tokens") for call in calls]),
                       "api_seconds": known_total([call.get("latency_seconds") for call in calls]),
                       "estimated_usd": known_total([call.get("cost_usd") for call in calls])}
    planned_branches = len(manifest.get("selected_checkpoints", [])) * manifest.get("branch_continuations", 0)
    if trajectory_counts["checkpoint_branch"] != planned_branches:
        raise ValueError("Incomplete checkpoint probes: every predeclared branch must be collected and graded")
    report = {"experiment_type": "REAL_QWEN_TRAINING_SUMMARY", "collection_status": manifest["collection_status"],
              "requested_model": manifest["requested_model"], "decoding": manifest["decoding"],
              "benchmark": manifest["split_manifest"].get("benchmark"),
              "primary": {"n_independent_tasks": len(primary),
                          "initial_correctness": mean(row["initial_correct"] for row in primary),
                          "final_correctness": mean(row["final_correct"] for row in primary),
                          "initially_incorrect_count": len(wrong_starts),
                          "recovered_count": sum(row["final_correct"] for row in wrong_starts),
                          "recovery_success": mean(row["final_correct"] for row in wrong_starts) if wrong_starts else None,
                          "correctness_progression": progression},
              "trajectory_counts": trajectory_counts, "actual_api_calls": len(unique_calls),
              "calls_and_costs_by_kind": costs,
              "attrition": {"planned_primary": manifest["primary_target_count"],
                            "completed_primary": len(primary), "incomplete_primary": 0,
                            "planned_branches": planned_branches,
                            "completed_branches": trajectory_counts["checkpoint_branch"],
                            "incomplete_branches": 0,
                            "partial_collection_handling": "Refused before summary; no completed-only selection."},
              "parameter_observation_counts": counts, "provenance": provenance,
              "source_sha256": sources,
              "notes": ["Primary accuracy/recovery uses independent initial attempts only; checkpoint probes are not additional independent tasks.",
                        "Progression carries stopped code forward at later repair limits; no missing repair actions are claimed.",
                        "Actual model calls are deduplicated by response ID; inherited branch roots have no call.",
                        "Repeated deterministic task/code observations are deduplicated in parameter counts, not treated as independent tests.",
                        "Missing usage, price, or time stays unknown; estimated token costs are not invoices.",
                        "Training results support model calibration; they are not held-out policy evaluation.",
                        "Small task counts do not establish general coding-agent improvements."]}
    return report, rows


def summarize_training(directory):
    run = load_training_run(directory)
    counts, provenance = collect_counts([run])
    return summarize_loaded(*run, counts, provenance)


def plot_training(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    progression = report["primary"]["correctness_progression"]
    axes[0].plot([row["up_to_repairs"] for row in progression],
                 [row["correctness"] for row in progression], marker="o")
    axes[0].set(xlabel="Up to this many actual retries", ylabel="Visible AND withheld correctness",
                ylim=(0, 1.05), title="Independent primary attempts")
    axes[0].set_xticks([row["up_to_repairs"] for row in progression])
    kinds = ("independent", "checkpoint_branch")
    costs = report["calls_and_costs_by_kind"]
    field, ylabel = "actual_api_calls", "Actual API calls"
    for name, label in (("estimated_usd", "Estimated API cost (USD)"),
                        ("completion_tokens", "Completion tokens"),
                        ("api_seconds", "API latency (seconds)")):
        if all(costs[kind][name]["total"] is not None for kind in kinds):
            field, ylabel = name, label
            break
    values = [costs[kind][field] if field == "actual_api_calls" else costs[kind][field]["total"] for kind in kinds]
    axes[1].bar(["Primary", "Checkpoint probes"], values)
    axes[1].set(ylabel=ylabel, title="Measured call cost by source")
    recovery = report["primary"]["recovery_success"]
    denominator = report["primary"]["initially_incorrect_count"]
    if recovery is None:
        axes[2].text(0.5, 0.5, "No incorrect primary starts\nRecovery is undefined", ha="center", va="center")
    else:
        axes[2].bar(["Recovered"], [recovery])
    axes[2].set(ylim=(0, 1.05), ylabel="Recovery fraction", title=f"Incorrect primary starts (n={denominator})")
    fig.suptitle(f"Actual Qwen TRAIN data: {report['primary']['n_independent_tasks']} independent tasks; probes shown separately")
    fig.tight_layout()
    fig.savefig(Path(output)/"training_metrics.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    try:
        report, rows = summarize_training(args.run_dir)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, f"No training performance outputs produced: {error}\n")
    output = args.run_dir/"analysis_training"
    output.mkdir(exist_ok=True)
    (output/"summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (output/"versions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if not args.no_plots:
        plot_training(report, output)
    print("Actual training summaries saved to", output)


if __name__ == "__main__":
    main()

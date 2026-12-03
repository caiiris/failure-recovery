"""Summarize one Qwen evaluation run."""
import argparse
import csv
import json
import hashlib
from pathlib import Path
import random
from statistics import mean
from benchmark import FINAL_GRADING_PROTOCOL


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def code_hash(code):
    return hashlib.sha256(code.encode()).hexdigest()


def known_sum(values):
    return sum(values) if values and all(value is not None for value in values) else None


def check_primary_grade(result):
    """Refuse legacy labels and infrastructure failures in performance tables."""
    allowed = ("completed", "timeout", "output_limit", "memory_limit", "cpu_limit")
    if result.get("status") != "completed":
        raise ValueError("Primary outcome must come from completed offline grading")
    for name in ("visible_result", "withheld_result"):
        component = result.get(name, {})
        if type(component.get("passed")) is not bool or component.get("status") not in allowed:
            raise ValueError("Infrastructure errors cannot be scored as candidate failures")
    expected = result["visible_result"]["passed"] and result["withheld_result"]["passed"]
    if (type(result.get("passed")) is not bool or result["passed"] != expected
            or result.get("passes_all_available_assertions") != expected):
        raise ValueError("Primary correctness must be visible AND withheld success")


def task_bootstrap(rows, field, samples=2000):
    """Resample whole problem IDs; repeated attempts are not independent tasks."""
    grouped = {}
    for row in rows:
        grouped.setdefault(row["task_id"], []).append(row[field])
    if len(grouped) < 2:
        return None
    task_ids = sorted(grouped)
    rng = random.Random(238)
    values = []
    for _ in range(samples):
        draw = rng.choices(task_ids, k=len(task_ids))
        values.append(mean(value for task_id in draw for value in grouped[task_id]))
    values.sort()
    return [values[int(0.025 * samples)], values[int(0.975 * samples)]]


def collect_rows(run_dir):
    manifest = read_json(run_dir / "manifest.json")
    if manifest.get("experiment_type") != "REAL_QWEN":
        raise ValueError("Expected one real Qwen run, not simulation or mocks")
    rows, incomplete = [], []
    seen_runs = set()
    paired_initials = {}
    grading_hashes = {}
    calls_for_ledger = []
    shared_failures = []
    for path in sorted(run_dir.glob("task*-initial.json")):
        initial = read_json(path)
        if initial.get("status") == "complete":
            calls_for_ledger.append(initial["call"])
        else:
            shared_failures.append({"file": path.name, "status": initial.get("status"),
                                    "task_id": initial.get("task_id")})
    for path in sorted(run_dir.glob("*/trajectory.json")):
        trace = read_json(path)
        if trace.get("experiment_type") != "REAL_QWEN":
            raise ValueError("Mixed experiment types")
        run_key = trace["policy"], trace["task_id"], trace["seed"]
        if run_key in seen_runs:
            raise ValueError("Duplicate policy/task/replicate trajectory")
        seen_runs.add(run_key)
        if trace.get("initial_source"):
            source = trace["initial_source"]
            if Path(source).name != source:
                raise ValueError("Initial source must name a file in the run directory")
            initial = read_json(run_dir / source)
            if initial.get("status") != "complete" or not trace.get("versions"):
                raise ValueError("Missing completed shared initial generation")
            if trace["versions"][0]["call"] != initial["call"]:
                raise ValueError("Trace initial call disagrees with shared generation ledger")
            if trace["versions"][0]["code"] != initial["call"]["code"]:
                raise ValueError("Trace initial code disagrees with shared generation")
        if trace.get("versions"):
            pair_key = trace["task_id"], trace["seed"]
            code = trace["versions"][0]["code"]
            if pair_key in paired_initials and paired_initials[pair_key] != code:
                raise ValueError("Paired policies did not share their actual initial code")
            paired_initials[pair_key] = code
        first = 1 if trace.get("initial_source") else 0
        calls_for_ledger.extend(version["call"] for version in trace.get("versions", [])[first:])
        grade_path = path.parent / "grading.json"
        if trace.get("status") != "submitted" or not grade_path.exists():
            incomplete.append({"task_id": trace["task_id"], "policy": trace["policy"],
                               "status": trace.get("status", "unknown")})
            continue
        grade = read_json(grade_path)
        if grade.get("experiment_type") != "REAL_QWEN_GRADING_ONLY" or grade.get("task_id") != trace["task_id"]:
            raise ValueError("Grading type/task does not match its trajectory")
        if grade.get("label_protocol") != FINAL_GRADING_PROTOCOL:
            raise ValueError("Legacy grading labels cannot be used in a corrected comparison")
        for result in (grade.get("initial", {}), grade.get("final", {})):
            check_primary_grade(result)
        initial_bad = not grade["initial"]["passed"]
        recovered = initial_bad and grade["final"]["passed"]
        if type(grade.get("initially_incorrect")) is not bool or grade["initially_incorrect"] != initial_bad:
            raise ValueError("Inconsistent initial correctness grading")
        if type(grade.get("recovered")) is not bool or grade["recovered"] != recovered:
            raise ValueError("Inconsistent recovery grading")
        initial_code = trace["versions"][0]["code"]
        final_code = trace["versions"][trace["final_version"]]["code"]
        if grade.get("initial_code_sha256") != code_hash(initial_code) or grade.get("final_code_sha256") != code_hash(final_code):
            raise ValueError("Grading code hashes do not match submitted code")
        hidden_hash = grade.get("hidden_tests_sha256")
        if not isinstance(hidden_hash, str) or len(hidden_hash) != 64:
            raise ValueError("Missing hidden test hash")
        if trace["task_id"] in grading_hashes and grading_hashes[trace["task_id"]] != hidden_hash:
            raise ValueError("Policies used different hidden tests on the same task")
        grading_hashes[trace["task_id"]] = hidden_hash
        calls = [version["call"] for version in trace["versions"]]
        if any("MOCK" in call.get("model", "").upper() for call in calls):
            raise ValueError("Mock model output is not real experimental evidence")
        events = trace["events"]
        row = {"task_id": trace["task_id"], "policy": trace["policy"],
               "split": trace["split"], "seed": trace["seed"],
               "model": calls[0].get("model"),
               "all_call_models": " | ".join(sorted({c.get("model", "unknown") for c in calls})),
               "benchmark": trace.get("problem", {}).get("benchmark", manifest.get("split_manifest", {}).get("benchmark", "unknown")),
               "correct": int(grade["final"]["passed"]),
               "withheld_only_correct_secondary": int(grade["final"]["withheld_result"]["passed"]),
               "initially_incorrect": int(grade["initially_incorrect"]),
               "recovered": int(grade["recovered"]),
               "cost_units": trace["action_cost_units"], "actions": trace["actions"],
               "tests": sum(e["action"] == "test" for e in events),
               "repairs": sum(e["action"] == "debug" for e in events),
               "repair_call_cap": trace.get("max_repairs"), "attributed_api_calls": len(calls),
               "rollbacks": sum(e["action"] == "rollback" for e in events),
               "simulated_human_requests": sum(e["action"] == "ask" for e in events),
               "prompt_tokens": known_sum([c.get("usage", {}).get("prompt_tokens") for c in calls]),
               "completion_tokens": known_sum([c.get("usage", {}).get("completion_tokens") for c in calls]),
               "api_seconds": known_sum([c.get("latency_seconds") for c in calls]),
               "estimated_usd": known_sum([c.get("cost_usd") for c in calls])}
        rows.append(row)
    # A ledger counts a shared generation once, even when many policies use it.
    manifest["logged_call_accounting"] = {
        "completed_responses_logged": len(calls_for_ledger),
        "models": sorted({c.get("model", "unknown") for c in calls_for_ledger}),
        "known_prompt_tokens": sum(c.get("usage", {}).get("prompt_tokens", 0) for c in calls_for_ledger),
        "known_completion_tokens": sum(c.get("usage", {}).get("completion_tokens", 0) for c in calls_for_ledger),
        "estimated_usd_known_calls": (sum(c["cost_usd"] for c in calls_for_ledger if c.get("cost_usd") is not None)
                                      if any(c.get("cost_usd") is not None for c in calls_for_ledger) else None),
        "all_logged_calls_have_estimated_usd": bool(calls_for_ledger) and all(c.get("cost_usd") is not None for c in calls_for_ledger),
        "note": "Deduplicated logged responses only. Failed calls without responses may also be billed; this is not an invoice."}
    manifest["shared_generation_failures"] = shared_failures
    return manifest, rows, incomplete


def summarize(rows, incomplete, planned_by_policy=None):
    answer = {}
    planned_by_policy = planned_by_policy or {}
    policies = sorted({r["policy"] for r in rows + incomplete} | set(planned_by_policy))
    for policy in policies:
        complete = [r for r in rows if r["policy"] == policy]
        failures = sum(r["policy"] == policy for r in incomplete)
        started = len(complete) + failures
        counts = {"n_planned": planned_by_policy.get(policy, started), "n_started": started,
                  "n_completed": len(complete), "n_incomplete": failures,
                  "n_unstarted": max(0, planned_by_policy.get(policy, started) - started)}
        if not complete:
            answer[policy] = counts
            continue
        bad_starts = sum(r["initially_incorrect"] for r in complete)
        answer[policy] = {**counts,
                          "completion_fraction": len(complete) / counts["n_planned"] if counts["n_planned"] else None,
                          "n_tasks": len({r["task_id"] for r in complete}),
                          "success_completed_only": mean(r["correct"] for r in complete),
                          "withheld_only_success_completed_secondary": mean(r["withheld_only_correct_secondary"] for r in complete) if all("withheld_only_correct_secondary" in r for r in complete) else None,
                          "success_task_bootstrap_95": task_bootstrap(complete, "correct"),
                          "success_lower_bound_per_started": sum(r["correct"] for r in complete) / (len(complete) + failures),
                          "mean_action_cost_units_completed_only": mean(r["cost_units"] for r in complete),
                          "initially_incorrect_count": bad_starts,
                          "recovery_success_completed_only": sum(r["recovered"] for r in complete) / bad_starts if bad_starts else None,
                          "mean_simulated_human_requests_completed_only": mean(r["simulated_human_requests"] for r in complete),
                          "mean_repairs_completed_only": mean(r["repairs"] for r in complete),
                          "mean_attributed_api_calls_completed_only": mean(r["attributed_api_calls"] for r in complete) if all("attributed_api_calls" in r for r in complete) else None,
                          "mean_api_seconds_completed_only": mean(r["api_seconds"] for r in complete) if all(r["api_seconds"] is not None for r in complete) else None,
                          "mean_estimated_usd_attributed_completed_only": mean(r["estimated_usd"] for r in complete) if all(r["estimated_usd"] is not None for r in complete) else None}
    return answer


def paired_differences(rows):
    by_policy = {}
    for row in rows:
        by_policy.setdefault(row["policy"], {})[row["task_id"], row["seed"]] = row
    if "pomdp" not in by_policy:
        return {}
    result = {}
    for baseline, records in by_policy.items():
        if baseline == "pomdp":
            continue
        common = sorted(set(records) & set(by_policy["pomdp"]))
        differences = [{"task_id": task_id, "difference": by_policy["pomdp"][task_id, seed]["correct"] - records[task_id, seed]["correct"]}
                       for task_id, seed in common]
        if differences:
            result[baseline] = {"paired_runs": len(common),
                                "mean_pomdp_minus_baseline": mean(d["difference"] for d in differences),
                                "task_bootstrap_95": task_bootstrap(differences, "difference")}
    return result


def make_plot(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    usable = {name: row for name, row in summary.items() if row["n_completed"]}
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for ax, field, label in zip(axes.flat,
            ("success_completed_only", "mean_action_cost_units_completed_only", "recovery_success_completed_only", "mean_simulated_human_requests_completed_only"),
            ("Visible AND withheld correctness", "Mean abstract action cost", "Recovery among incorrect starts", "Mean simulated human requests")):
        entries = [(name, row[field]) for name, row in usable.items() if row.get(field) is not None]
        ax.bar([name for name, _ in entries], [value for _, value in entries])
        ax.set_title(label)
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        if "success" in field:
            ax.set_ylim(0, 1)
    fig.suptitle("Actual Qwen calls: completed trajectories only (see attrition in summary)")
    fig.tight_layout()
    fig.savefig(output / "real_qwen_metrics.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    manifest, rows, incomplete = collect_rows(args.run_dir)
    output = args.run_dir / "analysis"
    output.mkdir(exist_ok=True)
    planned_per_policy = len(manifest["task_ids"]) * manifest["settings"]["repeats"]
    summary = summarize(rows, incomplete, {policy: planned_per_policy for policy in manifest["settings"]["policies"]})
    report = {"experiment_type": "REAL_QWEN", "run_status": manifest["status"],
              "policies": summary, "paired_differences": paired_differences(rows),
              "incomplete_runs": incomplete,
              "shared_generation_failures": manifest["shared_generation_failures"],
              "logged_call_accounting": manifest["logged_call_accounting"],
              "planned_runs": len(manifest["task_ids"]) * manifest["settings"]["repeats"] * len(manifest["settings"]["policies"]),
              "models": manifest["logged_call_accounting"]["models"],
              "benchmarks": sorted({r["benchmark"] for r in rows}),
              "notes": ["Cost units are assumed weights, not dollars.",
                        "Token costs are estimates from configured prices, not invoices.",
                        "Per-policy token costs attribute shared initial generation once to each policy; do not sum them as an invoice.",
                        "CIs resample task IDs; very small samples remain inconclusive.",
                        "All policy mean costs/times and performance metrics use completed trajectories only; partial-call usage is in the deduplicated logged-call ledger.",
                        "Failure/attrition and unstarted planned runs must be reported with completed-only scores."]}
    (output / "summary.json").write_text(json.dumps(report, indent=2))
    if not rows:
        print("Attrition summary saved. No completed trajectories; no performance figure generated.")
        return
    with (output / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    make_plot(summary, output)
    print("Measured real-Qwen summaries saved to", output)


if __name__ == "__main__":
    main()

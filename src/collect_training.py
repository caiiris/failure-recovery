"""Collect genuine training attempts, then grade every saved version offline.

The retry loop sees only visible tests. Optional checkpoint probes make fresh
repair calls from saved code, including visible-passing code for calibration.
No generated Python ever runs on the host.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform

from benchmark import (load_public_tasks, load_hidden_tests, validate_split_manifest,
                       validate_dataset_files, grade_available_tests,
                       final_grading_provenance, FINAL_GRADING_PROTOCOL)
from docker_sandbox import DockerSandbox, SandboxError
from qwen_agent import QwenAgent
from run_real import digest, save_json

COLLECTION_TYPE = "REAL_QWEN_TRAINING_COLLECTION"
TRACE_TYPE = "REAL_QWEN_TRAINING"
GRADE_TYPE = "REAL_QWEN_TRAINING_GRADING_ONLY"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def repair_feedback(result):
    # Identical context for ordinary repairs and checkpoint calibration probes.
    return {"visible_test_result": result, "simulated_human_hint": ""}


def add_version(trace, call, action, seed, parent_version=None):
    version = len(trace["versions"])
    parent = trace["versions"][parent_version] if parent_version is not None else None
    record = {"version": version, "code": call["code"],
              "code_sha256": digest(call["code"]), "parent_version": parent_version,
              "parent_code_sha256": parent["code_sha256"] if parent else None,
              "action": action, "seed": seed, "call": call,
              "repair_context": "standard" if action == "debug" else None,
              "visible_result": None}
    trace["versions"].append(record)
    return record


def visible_test(trace, record, sandbox, trace_path):
    event = {"action": "test", "version": record["version"], "status": "attempting"}
    trace["events"].append(event)
    save_json(trace_path, trace)
    result = sandbox.run(record["code"], "\n".join(trace["problem"]["visible_tests"]))
    record["visible_result"] = result
    event.update(status="completed", observation=result)
    save_json(trace_path, trace)
    return result


def collect_trajectory(problem, agent, sandbox, output, seed, max_repairs=3,
                       checkpoint=None, trace_type=TRACE_TYPE):
    """Collect one independent start or a fresh continuation; no hidden input."""
    if problem.get("split") != "train":
        raise ValueError("Training collection accepts only predeclared train tasks")
    if not 0 <= max_repairs <= 3:
        raise ValueError("Use zero to three repairs per trajectory")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    trace_path = output / "trajectory.json"
    trace = {"experiment_type": trace_type, "schema_version": 1, "status": "running",
             "trajectory_kind": "checkpoint_branch" if checkpoint else "independent",
             "task_id": problem["task_id"], "split": "train", "seed": seed,
             "problem": problem, "max_repairs": max_repairs,
             "requested_model": agent.model,
             "decoding": {"temperature": agent.temperature, "max_tokens": agent.max_tokens},
             "versions": [], "events": [], "parent_checkpoint": None,
             "calibration_probe": bool(checkpoint and checkpoint["visible_result"]["passed"])}
    save_json(trace_path, trace)
    try:
        if checkpoint:
            if checkpoint["task_id"] != problem["task_id"]:
                raise ValueError("Checkpoint task ID does not match the public problem")
            if digest(checkpoint["code"]) != checkpoint["code_sha256"]:
                raise ValueError("Checkpoint code hash does not match its contents")
            trace["parent_checkpoint"] = {key: checkpoint[key] for key in
                                          ("trajectory", "task_id", "version", "code_sha256")}
            # This is an actual saved parent, not another model generation.
            record = {"version": 0, "code": checkpoint["code"],
                      "code_sha256": checkpoint["code_sha256"], "parent_version": None,
                      "parent_code_sha256": checkpoint["code_sha256"],
                      "action": "restore_checkpoint", "seed": None, "call": None,
                      "repair_context": None, "visible_result": checkpoint["visible_result"]}
            trace["versions"].append(record)
            trace["events"].append({"action": "restore_checkpoint", "version": 0,
                                     "status": "completed", "parent": trace["parent_checkpoint"]})
            save_json(trace_path, trace)
            # Retain the parent's observed feedback exactly. Testing this copied
            # checkpoint again would not supply independent statistical evidence.
            result = record["visible_result"]
        else:
            event = {"action": "generate", "seed": seed, "status": "attempting"}
            trace["events"].append(event)
            save_json(trace_path, trace)
            call = agent.generate_solution(problem, seed=seed)
            record = add_version(trace, call, "generate", seed)
            event.update(status="completed", version=record["version"])
            save_json(trace_path, trace)
            result = visible_test(trace, record, sandbox, trace_path)
        for attempt in range(max_repairs):
            # A checkpoint's first call is a predeclared calibration probe,
            # even if it passed visibly. Ordinary retries require a visible fail.
            first_probe = checkpoint is not None and attempt == 0
            if result["passed"] and not first_probe:
                break
            repair_seed = seed + attempt + 1
            event = {"action": "debug", "parent_version": record["version"],
                     "parent_code_sha256": record["code_sha256"], "seed": repair_seed,
                     "repair_context": "standard", "status": "attempting"}
            trace["events"].append(event)
            save_json(trace_path, trace)
            call = agent.repair_solution(problem, record["code"], repair_feedback(result), seed=repair_seed)
            record = add_version(trace, call, "debug", repair_seed, record["version"])
            event.update(status="completed", version=record["version"])
            save_json(trace_path, trace)
            result = visible_test(trace, record, sandbox, trace_path)
        trace.update(status="collected", final_version=record["version"],
                     stop_reason="visible_pass" if result["passed"] else "repair_limit")
        save_json(trace_path, trace)
        return trace
    except Exception as error:
        trace.update(status="error", error_type=type(error).__name__,
                     last_attempted_request=getattr(agent, "last_request", None))
        save_json(trace_path, trace)
        raise


def select_checkpoints(run_dir, trajectory_paths, limit, selection="all"):
    """Use public evidence only; choose one saved checkpoint per task first."""
    if selection not in ("all", "failed") or limit < 0:
        raise ValueError("Invalid predeclared checkpoint selection")
    candidates, extras = [], []
    for path in sorted(trajectory_paths):
        trace = read_json(path)
        eligible = []
        for record in trace["versions"]:
            result = record.get("visible_result")
            if result is None or (selection == "failed" and result["passed"]):
                continue
            eligible.append({"trajectory": str(path.relative_to(run_dir)),
                             "task_id": trace["task_id"], "version": record["version"],
                             "code": record["code"], "code_sha256": record["code_sha256"],
                             "visible_result": result})
        if eligible:
            candidates.append(eligible[0])
            extras.extend(eligible[1:])
    return (candidates + extras)[:limit]


def collect_study(tasks, split_metadata, agent, sandbox, run_dir, seed=238,
                  max_repairs=3, branch_checkpoints=5, branch_selection="all",
                  branch_continuations=2, branch_repairs=1, metadata=None,
                  collection_type=COLLECTION_TYPE, trace_type=TRACE_TYPE):
    """Save an auditable fixed plan before the first potentially paid call."""
    if not tasks or any(task.get("split") != "train" for task in tasks):
        raise ValueError("Provide one or more predeclared train tasks")
    task_ids = [task["task_id"] for task in tasks]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("Use distinct training tasks, not repeated starts counted as new tasks")
    if not set(task_ids) <= set(split_metadata["train_task_ids"]):
        raise ValueError("Training tasks disagree with the frozen split")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = run_dir / "manifest.json"
    manifest = {"experiment_type": collection_type, "schema_version": 1,
                "label_protocol": FINAL_GRADING_PROTOCOL,
                "primary_outcome": "passes_all_available_assertions",
                "status": "collection_running", "collection_status": "running", "split": "train",
                "task_ids": task_ids, "primary_target_count": len(tasks), "completed_primary_count": 0,
                "split_manifest": split_metadata, "requested_model": agent.model,
                "decoding": {"temperature": agent.temperature, "max_tokens": agent.max_tokens},
                "seed": seed, "max_repairs": max_repairs,
                "branch_checkpoints": branch_checkpoints, "branch_selection": branch_selection,
                "branch_continuations": branch_continuations, "branch_repairs": branch_repairs,
                "checkpoint_selection": "first saved eligible version per task, then remaining versions in file order",
                "selected_checkpoints": [], "trajectory_paths": [],
                "metadata": metadata or {},
                "notes": ["No deliberately injected bugs or hidden-feedback decisions.",
                          "Main retries repair visible failures only; visible-pass probes are labeled calibration probes.",
                          "Every branch repair is a fresh call from the saved parent, not replayed counterfactual data.",
                          "Hosted endpoints may not honor deterministic seeds.",
                          "All offline labels are collected only after every generation/repair call has stopped."]}
    save_json(manifest_path, manifest)
    try:
        primary_paths = []
        for index, problem in enumerate(tasks):
            output = run_dir / f"trajectory{index:03d}"
            relative = str((output / "trajectory.json").relative_to(run_dir))
            manifest["trajectory_paths"].append(relative)
            save_json(manifest_path, manifest)
            collect_trajectory(problem, agent, sandbox, output, seed + index * 100,
                               max_repairs, trace_type=trace_type)
            primary_paths.append(output / "trajectory.json")
            manifest["completed_primary_count"] += 1
            save_json(manifest_path, manifest)
        selected = select_checkpoints(run_dir, primary_paths, branch_checkpoints, branch_selection)
        manifest["selected_checkpoints"] = [{key: value for key, value in parent.items() if key != "code"}
                                             for parent in selected]
        save_json(manifest_path, manifest)
        problems = {task["task_id"]: task for task in tasks}
        for index, parent in enumerate(selected):
            for continuation in range(branch_continuations):
                output = run_dir / "branches" / f"checkpoint{index:03d}-branch{continuation}"
                manifest["trajectory_paths"].append(str((output / "trajectory.json").relative_to(run_dir)))
                save_json(manifest_path, manifest)
                branch_seed = seed + 1_000_000 + index * 1000 + continuation * 100
                collect_trajectory(problems[parent["task_id"]], agent, sandbox, output,
                                   branch_seed, branch_repairs, parent, trace_type)
        manifest.update(status="collection_complete", collection_status="complete")
        save_json(manifest_path, manifest)
        return manifest
    except Exception as error:
        manifest.update(status="collection_error", collection_status="error", error_type=type(error).__name__)
        manifest["error_reason"] = getattr(error, "reason", None)
        save_json(manifest_path, manifest)
        raise


def grade_study(run_dir, hidden_path, sandbox, collection_type=COLLECTION_TYPE,
                trace_type=TRACE_TYPE, grade_type=GRADE_TYPE):
    """Grade saved versions after collection; no model client is accepted here."""
    run_dir = Path(run_dir)
    manifest_path = run_dir / "manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("experiment_type") != collection_type or manifest.get("split") != "train":
        raise ValueError("Expected a training collection of the correct experiment type")
    if manifest.get("collection_status") not in ("complete", "error"):
        raise ValueError("Stop all training collection before offline grading")
    if manifest.get("label_protocol") not in (None, FINAL_GRADING_PROTOCOL):
        raise ValueError("Legacy correctness-label protocol; start a fresh collection before fitting")
    # Refuse old hidden-only labels before executing or relabeling any version.
    for relative in manifest["trajectory_paths"]:
        grade_path = (run_dir / relative).parent / "grading.json"
        if grade_path.exists() and read_json(grade_path).get("label_protocol") != FINAL_GRADING_PROTOCOL:
            raise ValueError("Legacy hidden-only grading cannot be reused; start a fresh collection")
    manifest.update(grading_status="running", label_protocol=FINAL_GRADING_PROTOCOL,
                    correctness_definition="passes_visible_and_withheld_tests")
    save_json(manifest_path, manifest)
    try:
        validate_dataset_files(None, hidden_path, manifest["split_manifest"])
        hidden = load_hidden_tests(hidden_path, manifest["task_ids"])
        for relative in manifest["trajectory_paths"]:
            path = run_dir / relative
            if not path.exists():
                continue  # Manifest retains this interrupted, unstarted trajectory.
            trace = read_json(path)
            if trace.get("experiment_type") != trace_type or trace.get("split") != "train":
                raise ValueError("Mixed or nontraining trajectory encountered")
            withheld = hidden[trace["task_id"]]
            grading = {"experiment_type": grade_type, "status": "running", "split": "train",
                       "task_id": trace["task_id"], "trajectory_sha256": digest(path.read_text()),
                       **final_grading_provenance(trace["problem"], withheld), "versions": []}
            grade_path = path.parent / "grading.json"
            if grade_path.exists():
                saved = read_json(grade_path)
                for name in ("experiment_type", "split", "task_id", "trajectory_sha256",
                             "label_protocol", "correctness_definition", "primary_outcome", "visible_tests_sha256",
                             "hidden_tests_sha256", "final_tests_sha256"):
                    if saved.get(name) != grading[name]:
                        raise ValueError("Saved grading disagrees with its exact training source")
                labels = saved.get("versions", [])
                if not isinstance(labels, list) or len(labels) > len(trace["versions"]):
                    raise ValueError("Saved offline labels are malformed")
                for index, label in enumerate(labels):
                    expected = trace["versions"][index]
                    result = label.get("result", {})
                    components = (result.get("visible_result", {}), result.get("withheld_result", {}))
                    if (label.get("version") != index or label.get("code_sha256") != expected["code_sha256"]
                            or type(result.get("passed")) is not bool
                            or any(type(component.get("passed")) is not bool for component in components)
                            or result["passed"] != all(component["passed"] for component in components)
                            or result.get("passes_all_available_assertions") != result["passed"]):
                        raise ValueError("Saved offline label no longer matches its code version")
                grading["versions"] = labels
            save_json(grade_path, grading)
            for record in trace["versions"][len(grading["versions"]):]:
                if digest(record["code"]) != record["code_sha256"]:
                    raise ValueError("Saved training code no longer matches its hash")
                result = grade_available_tests(trace["problem"], record["code"], withheld, sandbox)
                grading["versions"].append({"version": record["version"],
                                             "code_sha256": record["code_sha256"], "result": result})
                save_json(grade_path, grading)
            grading["status"] = "complete"
            save_json(grade_path, grading)
        manifest.update(status="graded", grading_status="complete",
                        hidden_file_sha256=digest(Path(hidden_path).read_text()))
        save_json(manifest_path, manifest)
        return manifest
    except Exception as error:
        manifest.update(grading_status="error", grading_error_type=type(error).__name__)
        save_json(manifest_path, manifest)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, default=Path("data/fixtures/public_tasks.jsonl"))
    parser.add_argument("--split-manifest", type=Path, default=Path("data/fixtures/split_manifest.json"))
    parser.add_argument("--hidden-tests", type=Path, default=Path("data/fixtures/hidden_tests.jsonl"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--trajectories", type=int, default=5, help="Number of DISTINCT train tasks")
    parser.add_argument("--max-repairs", type=int, default=3, choices=range(4))
    parser.add_argument("--branch-checkpoints", type=int, default=5)
    parser.add_argument("--branch-selection", choices=("all", "failed"), default="all")
    parser.add_argument("--branch-continuations", type=int, default=2)
    parser.add_argument("--branch-repairs", type=int, default=1, choices=range(1, 4))
    parser.add_argument("--seed", type=int, default=238)
    parser.add_argument("--image", default="cs238-python-sandbox:1")
    parser.add_argument("--output", type=Path, default=Path("results/real_qwen_training"))
    parser.add_argument("--collect-only", action="store_true", help="Collect without reading hidden tests")
    parser.add_argument("--grade-only", type=Path, help="Offline-grade a stopped saved collection; no Qwen access needed")
    parser.add_argument("--preflight", action="store_true", help="Check prerequisites without calls or code execution")
    args = parser.parse_args()
    if args.trajectories < 1 or args.branch_checkpoints < 0 or args.branch_continuations < 1:
        parser.error("trajectories/branch-continuations must be positive; branch-checkpoints nonnegative")
    if args.grade_only and args.collect_only:
        parser.error("Choose either grade-only or collect-only")
    sandbox = DockerSandbox(args.image)
    if args.grade_only:
        try:
            sandbox.preflight()
            if not args.preflight:
                grade_study(args.grade_only, args.hidden_tests, sandbox)
        except (ValueError, RuntimeError, OSError) as error:
            parser.exit(2, f"Offline grading blocked: {error}\n")
        print("Offline grading preflight passed." if args.preflight else "Saved training versions graded offline.")
        return
    all_tasks = load_public_tasks(args.tasks)
    split_metadata = validate_split_manifest(all_tasks, args.split_manifest)
    validate_dataset_files(args.tasks, None if args.collect_only else args.hidden_tests, split_metadata)
    tasks = [task for task in all_tasks if task["split"] == "train"]
    problems = []
    if len(tasks) < args.trajectories:
        problems.append(f"Need {args.trajectories} distinct train tasks; found {len(tasks)}. Supply a real benchmark split or explicitly lower --trajectories for a smoke check.")
    if not args.collect_only and not args.hidden_tests.is_file():
        problems.append("A separate hidden-test file is required for later offline grading.")
    try:
        agent = QwenAgent.from_env(args.env_file)
    except (ValueError, RuntimeError, OSError) as error:
        problems.append(str(error))
    try:
        sandbox_metadata = sandbox.preflight()
    except SandboxError as error:
        problems.append(str(error))
    if problems:
        parser.exit(2, "Training preflight blocked:\n" + "\n".join(problems) + "\n")
    if args.preflight:
        print("Training preflight passed; no model calls or generated code execution.")
        return
    tasks = tasks[:args.trajectories]
    run_dir = args.output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    metadata = {"tasks_sha256": digest(args.tasks.read_text()), "sandbox": sandbox_metadata,
                "python_version": platform.python_version(),
                "source_sha256": {name: digest((Path(__file__).parent / name).read_text())
                                  for name in ("collect_training.py", "run_real.py", "qwen_agent.py", "docker_sandbox.py", "benchmark.py")}}
    collection_error = None
    try:
        collect_study(tasks, split_metadata, agent, sandbox, run_dir, args.seed,
                      args.max_repairs, args.branch_checkpoints, args.branch_selection,
                      args.branch_continuations, args.branch_repairs, metadata)
    except Exception as error:
        collection_error = error
    # Collection and all repair calls are now stopped, even after an error.
    if not args.collect_only:
        try:
            grade_study(run_dir, args.hidden_tests, sandbox)
        except (ValueError, RuntimeError, OSError) as error:
            parser.exit(2, f"Collection stopped; partial logs are at {run_dir}. Offline grading failed: {error}\n")
    if collection_error is not None:
        parser.exit(2, f"Training collection stopped with {type(collection_error).__name__}; partial logs retained at {run_dir}.\n")
    print("Actual training collection saved to", run_dir)


if __name__ == "__main__":
    main()

"""Run policy-controlled Qwen debugging and save trajectories."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import platform

from benchmark import (load_public_tasks, load_hidden_tests, validate_split_manifest,
                       validate_dataset_files, grade_available_tests,
                       final_grading_provenance, FINAL_GRADING_PROTOCOL)
from docker_sandbox import DockerSandbox, SandboxError
from qwen_agent import QwenAgent
from real_policies import (Controller, Priors, initial_belief, repair_belief,
                           rollback_belief, test_belief)

POLICIES = ("fixed_retry", "fixed_escalation", "fixed_rollback", "one_step_voi", "pomdp")


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def check_reported_model(call, fitted_metadata):
    """A provider alias changing after training invalidates fitted evaluation."""
    if not fitted_metadata:
        return
    allowed = fitted_metadata.get("provenance", {}).get("reported_models", [])
    if not allowed or call.get("model") not in allowed:
        raise ValueError("Reported Qwen model changed since training; saved response retained, evaluation stopped")


def rotated_policy_order(policies, task_index, repeat):
    """Spread first/last positions across tasks without changing paired seeds."""
    offset = (task_index + repeat) % len(policies)
    return list(policies[offset:]) + list(policies[:offset])


def run_trajectory(problem, agent, sandbox, policy, priors, budget, seed, output,
                   initial_generation=None, initial_source=None, priors_metadata=None):
    """No hidden tests or hidden outcomes enter this function."""
    output.mkdir(parents=True, exist_ok=False)
    trace = {"experiment_type": "REAL_QWEN", "status": "running",
             "task_id": problem["task_id"], "split": problem["split"],
             "policy": policy, "seed": seed, "max_actions": budget,
             "max_repairs": priors.max_repairs,
             "priors": asdict(priors), "priors_source": "TRAINING_FITTED" if priors_metadata else "ASSUMED_NOT_FITTED",
             "fitted_model": priors_metadata,
             "problem": problem, "versions": [], "events": [],
             "human_kind": "simulated_public_hint_not_real_person",
             "initial_source": initial_source}
    trace_path = output / "trajectory.json"
    save_json(trace_path, trace)
    try:
        generated = initial_generation or agent.generate_solution(problem, seed=seed)
        code = generated["code"]
        trace["versions"].append({"version": 0, "code": code, "call": generated})
        trace["events"].append({"action": "generate", "version": 0})
        save_json(trace_path, trace)
        check_reported_model(generated, priors_metadata)
        original = code
        version = 0
        belief = initial_belief(priors)
        controller = Controller(policy, priors, bool(problem.get("human_hint")))
        history = []
        feedback_cache = {}
        seen_codes = {digest(code)}
        rolled_back = False
        asked = False
        hint = ""
        spent = 0.0
        for step in range(budget + 1):
            fingerprint = digest(code)
            tested = fingerprint in feedback_cache
            changed = code != original
            original_tested = digest(original) in feedback_cache
            feedback = feedback_cache.get(fingerprint)
            action = controller.choose(belief, budget - step, tested, changed,
                                       rolled_back, asked, original_tested, feedback, history)
            event = {"step": step, "action": action, "version_before": version,
                     "belief_correct_before": belief[1] + belief[3]}
            if action == "submit":
                trace["events"].append(event)
                break
            # Persist an attempted action before any paid call or code execution.
            event["status"] = "attempting"
            trace["events"].append(event)
            save_json(trace_path, trace)
            if action == "test":
                if tested:
                    raise RuntimeError("Controller requested duplicate test evidence")
                result = sandbox.run(code, "\n".join(problem["visible_tests"]))
                feedback_cache[fingerprint] = result
                belief = test_belief(belief, result["passed"], priors)
                event["observation"] = result
                event["cost_units"] = priors.test_cost
            elif action == "debug":
                # No grading data can enter this message. Version's own visible
                # feedback and simulated public hint are the only extra context.
                if feedback is None:
                    raise RuntimeError("Repair requires a visible test result for the current code version")
                if sum(e["action"] == "debug" for e in history) >= priors.max_repairs:
                    raise RuntimeError("Common repair-call budget exhausted")
                visible = {"visible_test_result": feedback,
                           "simulated_human_hint": hint}
                repaired = agent.repair_solution(problem, code, visible, seed=seed + step + 1)
                new_code = repaired["code"]
                new_version = len(trace["versions"])
                trace["versions"].append({"version": new_version, "code": new_code, "call": repaired,
                                           "feedback_code_sha256": fingerprint})
                event["version_after"] = new_version
                save_json(trace_path, trace)
                check_reported_model(repaired, priors_metadata)
                event["cost_units"] = priors.debug_cost
                event["same_code"] = new_code == code
                if new_code == original and new_code != code:
                    belief = rollback_belief(belief)
                elif new_code != code:
                    # More general revisits need a larger checkpoint belief.
                    # Stop rather than pretend correlated old evidence is new.
                    if digest(new_code) in seen_codes:
                        raise RuntimeError("Repair revisited a non-original version; unsupported belief history")
                    belief = repair_belief(belief, priors, asked)
                code = new_code
                seen_codes.add(digest(code))
                version = new_version
            elif action == "rollback":
                if not changed or rolled_back:
                    raise RuntimeError("Illegal rollback")
                code = original
                version = 0
                belief = rollback_belief(belief)
                rolled_back = True
                event["version_after"] = 0
                event["cost_units"] = priors.rollback_cost
            elif action == "ask":
                if asked or not problem.get("human_hint"):
                    raise RuntimeError("Illegal simulated assistance request")
                # Same task/replicate uses same hint draw across policies.
                useful = random.Random(seed).random() < priors.human_reliability
                hint = problem["human_hint"] if useful else problem.get("distractor_hint", "Review the specification carefully.")
                asked = True
                event["observation"] = {"hint": hint}
                event["cost_units"] = priors.human_cost
                # Keep the usefulness draw out of controller observations.
                trace["simulated_hint_draw_for_analysis_only"] = useful
            else:
                raise ValueError("Unknown action: " + action)
            spent += event["cost_units"]
            event["status"] = "completed"
            event["belief_correct_after"] = belief[1] + belief[3]
            history.append(event)
            save_json(trace_path, trace)
        trace.update(status="submitted", final_version=version, final_code_sha256=digest(code),
                     action_cost_units=spent, actions=len(history))
        save_json(trace_path, trace)
        return trace
    except Exception as error:
        # Provider exceptions are sanitized by qwen_agent. Keep partial logs so
        # failed calls/runs are visible and never silently dropped from a study.
        trace.update(status="error", error_type=type(error).__name__,
                     error_reason=getattr(error, "reason", None),
                     last_attempted_request=getattr(agent, "last_request", None))
        save_json(trace_path, trace)
        raise


def grade_submission(trace, hidden_tests, sandbox, output):
    """Offline scoring only, called after the controller has stopped."""
    if trace["status"] != "submitted":
        raise ValueError("Cannot grade an unfinished trajectory")
    grade_path = output / "grading.json"
    if grade_path.exists():
        saved = json.loads(grade_path.read_text())
        if saved.get("label_protocol") != FINAL_GRADING_PROTOCOL:
            raise ValueError("Legacy hidden-only grading cannot be reused; start a fresh evaluation")
        raise ValueError("Submission already graded; use a fresh evaluation directory")
    final = trace["versions"][trace["final_version"]]["code"]
    initial = trace["versions"][0]["code"]
    final_result = grade_available_tests(trace["problem"], final, hidden_tests, sandbox)
    initial_result = (final_result if final == initial else
                      grade_available_tests(trace["problem"], initial, hidden_tests, sandbox))
    grading = {"experiment_type": "REAL_QWEN_GRADING_ONLY", "task_id": trace["task_id"],
               "final": final_result, "initial": initial_result,
               "initially_incorrect": not initial_result["passed"],
               "recovered": not initial_result["passed"] and final_result["passed"],
               "initial_code_sha256": digest(initial), "final_code_sha256": digest(final),
               **final_grading_provenance(trace["problem"], hidden_tests)}
    save_json(grade_path, grading)
    return grading


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, default=Path("data/fixtures/public_tasks.jsonl"))
    parser.add_argument("--hidden-tests", type=Path, default=Path("data/fixtures/hidden_tests.jsonl"))
    parser.add_argument("--split-manifest", type=Path, default=Path("data/fixtures/split_manifest.json"))
    parser.add_argument("--split", choices=("train", "eval"), default="eval")
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=["fixed_retry"])
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-actions", type=int, default=7)
    parser.add_argument("--max-repairs", type=int, default=3,
                        help="Same maximum repair API calls for every policy")
    parser.add_argument("--seed", type=int, default=238)
    parser.add_argument("--human-cost", type=float, default=1.3)
    parser.add_argument("--human-reliability", type=float, default=0.75)
    parser.add_argument("--fitted-model", type=Path, help="Training-only model fitted with fit_real_model.py")
    parser.add_argument("--allow-assumed-priors", action="store_true", help="Explicit uncalibrated pilot only; not a learned-model evaluation")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--image", default="cs238-python-sandbox:1")
    parser.add_argument("--output", type=Path, default=Path("results/real_qwen"))
    parser.add_argument("--preflight", action="store_true", help="Check configuration only; no model call")
    args = parser.parse_args()
    if args.limit < 1 or args.repeats < 1 or args.max_actions < 0 or args.max_repairs < 0:
        parser.error("limit/repeats must be positive and action/repair caps nonnegative")
    if len(args.policies) != len(set(args.policies)):
        parser.error("Choose each policy only once")
    priors = Priors(human_cost=args.human_cost, human_reliability=args.human_reliability,
                    max_repairs=args.max_repairs)
    all_tasks = load_public_tasks(args.tasks)
    split_metadata = validate_split_manifest(all_tasks, args.split_manifest)
    validate_dataset_files(args.tasks, args.hidden_tests, split_metadata)
    tasks = [task for task in all_tasks if task["split"] == args.split][:args.limit]
    if not tasks:
        parser.error("No tasks selected")
    if not args.hidden_tests.is_file():
        parser.error("A separate hidden test file is required")
    # Check both independent requirements before spending API credits.
    problems = []
    try:
        agent = QwenAgent.from_env(args.env_file)
    except (ValueError, RuntimeError) as error:
        problems.append(str(error))
    sandbox = DockerSandbox(args.image)
    try:
        sandbox_metadata = sandbox.preflight()
    except SandboxError as error:
        problems.append(str(error))
    if problems:
        parser.exit(2, "Preflight blocked:\n" + "\n".join(problems) + "\n")
    priors_metadata = None
    if args.fitted_model:
        from fit_real_model import load_fitted_parameters
        parameters, priors_metadata = load_fitted_parameters(
            args.fitted_model, eval_task_ids=[task["task_id"] for task in tasks],
            requested_model=agent.model,
            decoding={"temperature": agent.temperature, "max_tokens": agent.max_tokens})
        if priors_metadata.get("split_manifest") != split_metadata:
            parser.error("Fitted model and evaluation must use the same frozen dataset manifest")
        if priors_metadata.get("sandbox") != sandbox_metadata:
            parser.error("Fitted model and evaluation must use the same recorded Docker image and execution limits")
        # Help effects have not been estimated by ordinary repair collection.
        priors = Priors(**parameters, human_cost=args.human_cost,
                        human_reliability=args.human_reliability, allow_human=False,
                        max_repairs=args.max_repairs)
    elif not args.allow_assumed_priors and not args.preflight:
        parser.error("Evaluation requires --fitted-model. For an explicit uncalibrated pilot only, pass --allow-assumed-priors.")
    print("Preflight passed. No API call made yet.")
    if args.preflight:
        return
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run_dir = args.output / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = {"experiment_type": "REAL_QWEN", "status": "running",
                "label_protocol": FINAL_GRADING_PROTOCOL,
                "primary_outcome": "passes_all_available_assertions",
                "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "tasks_sha256": digest(args.tasks.read_text()),
                "split_manifest": split_metadata,
                "hidden_file_sha256": digest(args.hidden_tests.read_text()),
                "sandbox": sandbox_metadata, "priors": asdict(priors),
                "priors_source": "TRAINING_FITTED" if priors_metadata else "ASSUMED_NOT_FITTED",
                "fitted_model": priors_metadata,
                "requested_model": agent.model,
                "decoding": {"temperature": agent.temperature, "max_tokens": agent.max_tokens},
                "python_version": platform.python_version(),
                "source_sha256": {name: digest((Path(__file__).parent / name).read_text())
                                  for name in ("run_real.py", "real_policies.py", "qwen_agent.py",
                                               "docker_sandbox.py", "benchmark.py")},
                "task_ids": [task["task_id"] for task in tasks],
                "pairing": "same task IDs and requested seeds; hosted seed determinism not guaranteed",
                "initial_generation": "one shared actual generation per task/replicate; fresh policy-specific repairs",
                "policy_order": "Rotate requested order by task index plus replicate index",
                "resource_limits": {"max_actions_per_policy": args.max_actions,
                                    "max_repair_calls_per_policy": args.max_repairs,
                                    "max_output_tokens_per_call": agent.max_tokens},
                "stopped_after_error": False}
    save_json(run_dir / "manifest.json", manifest)
    try:
        for task_number, task in enumerate(tasks):
            for repeat in range(args.repeats):
                seed = args.seed + task_number * 10000 + repeat * 100
                initial_path = run_dir / f"task{task_number:03d}-rep{repeat}-initial.json"
                save_json(initial_path, {"status": "attempting", "task_id": task["task_id"], "seed": seed})
                try:
                    initial = agent.generate_solution(task, seed=seed)
                except Exception:
                    save_json(initial_path, {"status": "error", "task_id": task["task_id"],
                                             "last_attempted_request": getattr(agent, "last_request", None)})
                    raise
                save_json(initial_path, {"status": "complete", "call": initial})
                for policy in rotated_policy_order(args.policies, task_number, repeat):
                    directory = run_dir / f"task{task_number:03d}-rep{repeat}-{policy}"
                    trace = run_trajectory(task, agent, sandbox, policy, priors,
                                           args.max_actions, seed, directory, initial, initial_path.name, priors_metadata)
                    hidden = load_hidden_tests(args.hidden_tests, {task["task_id"]})
                    score = grade_submission(trace, hidden[task["task_id"]], sandbox, directory)
                    print(task["task_id"], policy, "hidden_pass=", score["final"]["passed"])
    except Exception:
        manifest.update(status="error", stopped_after_error=True)
        save_json(run_dir / "manifest.json", manifest)
        raise
    manifest["status"] = "complete"
    save_json(run_dir / "manifest.json", manifest)
    print("Actual trajectories saved to", run_dir)


if __name__ == "__main__":
    main()

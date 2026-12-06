"""A realistic simulated user for Tara's ASK action, as a wrapper; src/ is unchanged (E6).

Her runner (src/run_real.py) answers an ask with the task's `human_hint` (with probability
`human_reliability`, else a distractor). On HumanEvalComm that hint is the whole original
description: Q8's / Q9's `ask` condition. This runner answers like Q9's `ask_q` instead:

  1. the agent writes clarifying questions from the description it sees, its current code
     and that code's visible-test feedback (the LCB pilots' forced-ask prompt, ASK_PROMPT);
  2. the simulated user (a second agent; Q9 used the same model at T = 1.0) sees the
     questions, the damaged and the original description, and answers with HumanEvalComm's
     evaluator prompt;
  3. the questions and answers are the hint, passed to every later repair as
     `simulated_human_hint`, exactly where her runner passes `human_hint`.

There is no reliability draw: bad answers come from the user model itself. So pass Q9's
measured P(fixed after asking) as helpful_repair = misleading_repair (0.354 on the train
split); human_reliability then has no effect. Everything else is her run_trajectory
unchanged (repro/tests/test_realistic_user.py checks it is identical when no ask is taken).

`user_mode="hint"` answers ASK exactly as her runner does (the task's `human_hint`, with the
reliability draw). It exists so that policies her code does not know (repro/adapters/
ask_policies.py, e.g. always_ask) can also run with the whole-description user.

One more difference from her runner, for every policy: when a repair returns an earlier version
of the code other than the original, hers raises ("Repair revisited a non-original version"),
and `evaluate` then drops the rest of the task. In Q12 that removed 11 to 19 of 219 tasks per
run, the ones with the most failures. Here the belief goes back to the one held when that
version was last current, the event records `revisited_version`, and the episode continues.
"""
from __future__ import annotations

import random
from dataclasses import asdict

from repro.adapters import SRC  # noqa: F401  (puts src/ on sys.path)
from repro.adapters.ask_policies import make_controller
from repro.adapters.humanevalcomm_tasks import original_description
from repro.ask.hint_pilot import ASK_PROMPT, CLARIFY_HINT, parse_user
from repro.ask.humanevalcomm import PROMPT_EVALUATE

from real_policies import initial_belief, repair_belief, rollback_belief, test_belief  # noqa: E402
from run_real import check_reported_model, digest, save_json  # noqa: E402

ASK_MAX_TOKENS = 1024
ASK_SEED_OFFSET = 7000  # keeps question/answer seeds apart from repair seeds (seed + step + 1)
HUMAN_KIND = "simulated_user_answers_agent_questions_not_real_person"


def call_record(call: dict) -> dict:
    return {k: call.get(k) for k in ("raw_response", "usage", "finish_reason", "latency_seconds")}


def user_knowledge(hint: str) -> str:
    """What the simulated user knows: on HumanEvalComm the original description, elsewhere the hint."""
    try:
        return original_description(hint)
    except ValueError:
        return hint


def realistic_hint(task: dict, code: str, feedback: str, agent, user, seed: int) -> tuple[str, dict]:
    """Agent asks; the user answers only those questions from the original description."""
    ask = agent.complete([{"role": "user", "content": ASK_PROMPT.format(
        problem=task["prompt"], code=code, feedback=feedback)}], seed=seed + 3, max_tokens=ASK_MAX_TOKENS)
    questions = ask["raw_response"].strip()
    reply = user.complete([{"role": "user", "content": PROMPT_EVALUATE.format(
        clarifying_questions=questions, problem=task["prompt"],
        missing_information=user_knowledge(task["human_hint"]))}], seed=seed + 4)
    parsed = parse_user(reply["raw_response"])
    hint = CLARIFY_HINT.format(questions=questions, answers=parsed["answers"])
    return hint, {"ask_call": call_record(ask), "user_call": call_record(reply), "user": parsed,
                  "answer_chars": len(parsed["answers"])}


def run_trajectory(problem, agent, sandbox, policy, priors, budget, seed, output, user,
                   initial_generation=None, initial_source=None, priors_metadata=None, user_mode="realistic",
                   ask_rates=None):
    """src/run_real.py run_trajectory with the realistic user answering ASK (or, with
    user_mode="hint", her hint). No hidden tests or hidden outcomes enter this function.
    ask_rates: for the `*_rounds` policies (repro/adapters/ask_rates.py), whose controller also
    makes the belief updates after a repair and after a test."""
    if user_mode not in ("realistic", "hint"):
        raise ValueError("user_mode must be realistic or hint")
    if user_mode == "realistic" and user is None:
        raise ValueError("The realistic user needs a user agent")
    output.mkdir(parents=True, exist_ok=False)
    trace = {"experiment_type": "REAL_QWEN", "status": "running",
             "task_id": problem["task_id"], "split": problem["split"],
             "policy": policy, "seed": seed, "max_actions": budget,
             "max_repairs": priors.max_repairs,
             "priors": asdict(priors), "priors_source": "TRAINING_FITTED" if priors_metadata else "ASSUMED_NOT_FITTED",
             "fitted_model": priors_metadata,
             "problem": problem, "versions": [], "events": [],
             "human_kind": HUMAN_KIND if user_mode == "realistic" else "simulated_public_hint_not_real_person",
             "initial_source": initial_source}
    if user_mode == "realistic":
        trace["ask_user"] = {"adapter": "repro.adapters.realistic_user", "protocol": "Q9 ask_q",
                             "user_model": getattr(user, "model", None),
                             "user_temperature": getattr(user, "temperature", None)}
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
        controller = make_controller(policy, priors, bool(problem.get("human_hint")), ask_rates)
        update = getattr(controller, "repair_update", None)
        test_update = getattr(controller, "test_update", None)
        if update:
            trace["ask_rates"] = {k: ask_rates.get(k) for k in
                                  ("plain", "ask_first", "ask_later", "false_pass_repaired", "source", "path")}
        history = []
        feedback_cache = {}
        seen_codes = {digest(code)}
        last_belief = {}     # code digest -> belief when that code was last the current version
        version_of = {digest(code): 0}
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
            last_belief[fingerprint] = belief
            action = controller.choose(belief, budget - step, tested, changed,
                                       rolled_back, asked, original_tested, feedback, history)
            event = {"step": step, "action": action, "version_before": version,
                     "belief_correct_before": belief[1] + belief[3]}
            if action in ("submit", "give_up"):
                trace["events"].append(event)
                if action == "give_up":
                    trace["gave_up"] = True
                break
            event["status"] = "attempting"
            trace["events"].append(event)
            save_json(trace_path, trace)
            if action == "test":
                if tested:
                    raise RuntimeError("Controller requested duplicate test evidence")
                result = sandbox.run(code, "\n".join(problem["visible_tests"]))
                feedback_cache[fingerprint] = result
                belief = (test_update(belief, result["passed"], changed) if test_update
                          else test_belief(belief, result["passed"], priors))
                event["observation"] = result
                event["cost_units"] = priors.test_cost
            elif action == "debug":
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
                elif new_code != code and digest(new_code) in seen_codes:
                    # The repair returned an earlier version other than the original. Her runner
                    # raises here (the belief has no state for it), which drops the task. The
                    # code is the same, so its correctness is the same: go back to the belief
                    # held when that version was last current, which includes its visible-test
                    # result. Evidence gathered on versions since then is not carried back
                    # (an approximation; it could only lower that belief slightly).
                    belief = last_belief[digest(new_code)]
                    event["revisited_version"] = version_of[digest(new_code)]
                elif new_code != code:
                    belief = update(belief, asked, history) if update else repair_belief(belief, priors, asked)
                code = new_code
                seen_codes.add(digest(code))
                version_of.setdefault(digest(code), new_version)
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
                if user_mode == "hint":
                    useful = random.Random(seed).random() < priors.human_reliability
                    hint = problem["human_hint"] if useful else problem.get("distractor_hint", "Review the specification carefully.")
                    event["observation"] = {"hint": hint}
                    trace["simulated_hint_draw_for_analysis_only"] = useful
                else:
                    hint, extra = realistic_hint(problem, code, (feedback or {}).get("feedback", ""),
                                                 agent, user, seed + ASK_SEED_OFFSET + step)
                    event["observation"] = {"hint": hint, "user": extra["user"], "answer_chars": extra["answer_chars"]}
                    event["ask_call"] = extra["ask_call"]
                    event["user_call"] = extra["user_call"]
                asked = True
                event["cost_units"] = priors.human_cost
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
        trace.update(status="error", error_type=type(error).__name__,
                     error_reason=getattr(error, "reason", None),
                     last_attempted_request=getattr(agent, "last_request", None))
        save_json(trace_path, trace)
        raise

"""RESAMPLE (restart) for Tara's controllers, as a wrapper; src/ is unchanged (E4).

RESAMPLE throws the current code away and asks for a fresh solution from the problem
statement alone (agent.generate_solution with a new seed), with no failed code or test
feedback in the prompt. DEBUG edits the current code using its test feedback.

Model, following Tara's (src/real_policies.py): a fresh draw is correct with probability
`resample_success`, independently of the original and current versions, so on the belief
over (original, current),

    P(original o, current good) after RESAMPLE = P(original o) * q,   q = resample_success.

Her model also draws the first generation independently, so q = initial_correct is the
model-consistent default. The measured rate after a failure is lower (A2, A4: 2.9% on
post-release LCB medium vs a first-try rate of about 30%), because failures concentrate
on problems the model cannot solve; pass the measured value with --resample-success.

RESAMPLE shares the repair-call budget (max_repairs = model calls after the first
generation), so every policy gets the same number of calls. Its price defaults to a
repair's (one model call).

Policies (fixed schedules first, after Luby, Sinclair & Zuckerman 1993):
  fixed_resample          test; submit on a public pass; otherwise resample
  restart_cutoff1/2       repair up to 1 (2) times since the last fresh solution, then resample
  restart_luby            repair runs of length 1, 1, 2, 1, 1, 2, 4, ... separated by resamples
  one_step_voi_resample   Tara's one-step value of information, with RESAMPLE available
  pomdp_resample          Tara's depth-limited POMDP search (horizon 5), with RESAMPLE available
Her five policies run through her own code unchanged.
"""
from __future__ import annotations

import random
from dataclasses import asdict

from repro.adapters import SRC  # noqa: F401  (puts src/ on sys.path)

from real_policies import Controller, initial_belief, repair_belief, rollback_belief, test_belief  # noqa: E402
from run_real import POLICIES, check_reported_model, digest, save_json  # noqa: E402

SCHEDULES = ("fixed_resample", "restart_cutoff1", "restart_cutoff2", "restart_luby")
PLANNERS = {"one_step_voi_resample": "one_step_voi", "pomdp_resample": "pomdp"}
RESAMPLE_POLICIES = SCHEDULES + tuple(PLANNERS)
ALL_POLICIES = POLICIES + RESAMPLE_POLICIES
MODEL_CALLS = ("debug", "resample")
RESAMPLE_SEED_OFFSET = 5000  # keeps fresh-solution seeds apart from repair seeds (seed + step + 1)


def luby(i: int) -> int:
    """i-th term (1-based) of the Luby sequence 1, 1, 2, 1, 1, 2, 4, 1, 1, 2, ..."""
    k = 1
    while (1 << k) - 1 < i:
        k += 1
    while i != (1 << k) - 1:
        i -= (1 << (k - 1)) - 1
        k = 1
        while (1 << k) - 1 < i:
            k += 1
    return 1 << (k - 1)


def resample_belief(belief, q):
    original_bad, original_good = belief[0] + belief[1], belief[2] + belief[3]
    return (original_bad * (1 - q), original_bad * q, original_good * (1 - q), original_good * q)


class ResampleController(Controller):
    def __init__(self, kind, priors, has_hints=False, resample_success=None, resample_cost=None):
        if kind not in RESAMPLE_POLICIES:
            raise ValueError("Unknown resample policy: " + kind)
        super().__init__(PLANNERS.get(kind, "fixed_retry"), priors, has_hints)
        self.policy = kind
        self.resample_success = priors.initial_correct if resample_success is None else resample_success
        self.resample_cost = priors.debug_cost if resample_cost is None else resample_cost
        if not 0 < self.resample_success < 1:
            raise ValueError("resample_success must lie strictly between zero and one")
        if self.resample_cost < 0:
            raise ValueError("resample_cost must be nonnegative")

    def actions(self, remaining, tested, changed, rolled_back, asked, repairs_left=None):
        if repairs_left is None:
            repairs_left = self.priors.max_repairs
        result = super().actions(remaining, tested, changed, rolled_back, asked, repairs_left)
        if remaining and repairs_left > 0:
            result.append("resample")
        return result

    def action_value(self, action, belief, h, tested, changed, rolled_back, asked,
                     original_tested, repairs_left):
        if action == "resample":
            if repairs_left <= 0:
                raise ValueError("Resample requires a remaining model call")
            return -self.resample_cost + self.search(resample_belief(belief, self.resample_success), h - 1,
                                                     False, True, rolled_back, asked, original_tested,
                                                     repairs_left - 1)
        return super().action_value(action, belief, h, tested, changed, rolled_back, asked,
                                    original_tested, repairs_left)

    def terminal_choices(self, belief, remaining, changed, rolled_back, asked, tested, repairs_left):
        choices = super().terminal_choices(belief, remaining, changed, rolled_back, asked, tested, repairs_left)
        if remaining > 0 and repairs_left > 0:
            fresh = resample_belief(belief, self.resample_success)
            stop_value = getattr(self, "stop_value", None)  # repro.adapters.costs: max(submit, give up)
            stop = stop_value(fresh) if stop_value else self.action_value(
                "submit", fresh, 1, False, True, rolled_back, asked, False, repairs_left)
            choices.append((stop - self.resample_cost, "resample"))
        return choices

    def schedule(self, tested, feedback, history, calls_left):
        if not tested:
            return "test"
        if feedback and feedback["passed"]:
            return "submit"
        if not calls_left:
            return "submit"
        if self.policy == "fixed_resample":
            return "resample"
        resamples = sum(e["action"] == "resample" for e in history)
        since = 0
        for e in reversed(history):
            if e["action"] == "resample":
                break
            since += e["action"] == "debug"
        run = {"restart_cutoff1": 1, "restart_cutoff2": 2}.get(self.policy) or luby(resamples + 1)
        return "debug" if since < run else "resample"

    def choose(self, belief, remaining, tested, changed, rolled_back, asked,
               original_tested, feedback, history):
        if remaining == 0:
            return "submit"
        calls_left = max(0, self.priors.max_repairs - sum(e["action"] in MODEL_CALLS for e in history))
        if self.policy in SCHEDULES:
            return self.schedule(tested, feedback, history, calls_left)
        if self.policy == "one_step_voi_resample":
            return self.one_step(belief, remaining, tested, changed, rolled_back, asked, calls_left)
        horizon = min(remaining, 5)
        options = self.actions(horizon, tested, changed, rolled_back, asked, calls_left)
        scores = [(self.action_value(a, belief, horizon, tested, changed, rolled_back,
                                     asked, original_tested, calls_left), a) for a in options]
        return max(scores)[1]


def run_trajectory(problem, agent, sandbox, policy, priors, budget, seed, output,
                   initial_generation=None, initial_source=None, priors_metadata=None,
                   resample_success=None, resample_cost=None, resample_source=None, controller=None):
    """src/run_real.py run_trajectory plus RESAMPLE; identical to hers when no resample is taken
    (repro/tests/test_resample.py). `controller` replaces the default ResampleController, e.g.
    repro.adapters.costs' give-up controllers, which may also end the episode with "give_up".
    No hidden tests or hidden outcomes enter this function."""
    if controller is None:
        controller = ResampleController(policy, priors, bool(problem.get("human_hint")), resample_success, resample_cost)
    resample_success = getattr(controller, "resample_success", resample_success)
    resample_cost = getattr(controller, "resample_cost", priors.debug_cost if resample_cost is None else resample_cost)
    output.mkdir(parents=True, exist_ok=False)
    trace = {"experiment_type": "REAL_QWEN", "status": "running",
             "task_id": problem["task_id"], "split": problem["split"],
             "policy": policy, "seed": seed, "max_actions": budget,
             "max_repairs": priors.max_repairs,
             "priors": asdict(priors), "priors_source": "TRAINING_FITTED" if priors_metadata else "ASSUMED_NOT_FITTED",
             "fitted_model": priors_metadata,
             "problem": problem, "versions": [], "events": [],
             "human_kind": "simulated_public_hint_not_real_person",
             "initial_source": initial_source,
             "resample": {"success": resample_success, "cost": resample_cost,
                          "success_source": resample_source or "initial_correct (independent draws)",
                          "budget": "shared with repairs (max_repairs model calls)",
                          "adapter": "repro.adapters.resample"}}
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
                belief = test_belief(belief, result["passed"], priors)
                event["observation"] = result
                event["cost_units"] = priors.test_cost
            elif action == "debug":
                if feedback is None:
                    raise RuntimeError("Repair requires a visible test result for the current code version")
                if sum(e["action"] in MODEL_CALLS for e in history) >= priors.max_repairs:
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
                    if digest(new_code) in seen_codes:
                        raise RuntimeError("Repair revisited a non-original version; unsupported belief history")
                    update = getattr(controller, "repair_update", None)  # repro.adapters.attempt_rates: rate by attempt
                    belief = update(belief, asked, history) if update else repair_belief(belief, priors, asked)
                code = new_code
                seen_codes.add(digest(code))
                version = new_version
            elif action == "resample":
                if sum(e["action"] in MODEL_CALLS for e in history) >= priors.max_repairs:
                    raise RuntimeError("Common repair-call budget exhausted")
                fresh = agent.generate_solution(problem, seed=seed + RESAMPLE_SEED_OFFSET + step)
                new_code = fresh["code"]
                new_version = len(trace["versions"])
                trace["versions"].append({"version": new_version, "code": new_code, "call": fresh,
                                           "resampled": True})
                event["version_after"] = new_version
                save_json(trace_path, trace)
                check_reported_model(fresh, priors_metadata)
                event["cost_units"] = resample_cost
                event["same_code"] = new_code == code
                if new_code == original and new_code != code:
                    belief = rollback_belief(belief)
                elif new_code != code:
                    belief = resample_belief(belief, resample_success)
                    cached = feedback_cache.get(digest(new_code))
                    if cached is not None:
                        # A fresh draw can repeat an earlier version; its visible result is already known.
                        belief = test_belief(belief, cached["passed"], priors)
                        event["revisited_tested_version"] = True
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
                useful = random.Random(seed).random() < priors.human_reliability
                hint = problem["human_hint"] if useful else problem.get("distractor_hint", "Review the specification carefully.")
                asked = True
                event["observation"] = {"hint": hint}
                event["cost_units"] = priors.human_cost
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
        trace.update(status="error", error_type=type(error).__name__,
                     error_reason=getattr(error, "reason", None),
                     last_attempted_request=getattr(agent, "last_request", None))
        save_json(trace_path, trace)
        raise

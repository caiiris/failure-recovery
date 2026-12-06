"""One controller and one runner with every action, for E1 (repro/E1_SPEC.md); src/ is unchanged.

Actions: submit, give up, test, repair (debug), rollback, fresh attempt (resample), ask.
Until now each lived in a different runner (hers; repro/adapters/resample.py;
realistic_user.py; costs.py) and they did not combine.

Controller. `AllActionsController` is repro.adapters.ask_rates.AskRateController (her planner
with give-up, repair rates by round and since the ask, and the test model for repaired code)
plus the fresh attempt, with her resample model (repro/adapters/resample.py: a fresh draw is
correct with probability `resample_success`, independently of what came before). After a fresh
attempt the repair round starts again at 1. A fresh attempt is written from the task statement
alone, so it does not use an answer the user gave earlier; repairs of it do.

It also models a repair of code that passed its visible tests separately. Her model (and the
round rates) treat such a repair like any other and the visible test of its result as new
evidence, so with a cheap give-up "repair passing code, test again, quit on a failure" looks
like a second, independent test (A15; at give-up price 0 her planner does it at every passing
first attempt). Here that repair fixes wrong code at `repair_after_pass`, and a wrong result
passes the visible tests at `false_pass_after_pass`, both measured by the probe below.

Policies:
  rules      submit_untested    submit the first attempt
             test_only          test; submit on a pass, give up on a failure
             fixed_retry        test; on a failure repair, up to max_repairs
             fixed_escalation   as fixed_retry, asking once after the first failed repair
             always_ask         ask once at the first failure, then as fixed_retry
             fixed_resample     test; on a failure write a fresh attempt, up to max_repairs
             probe_repair_pass  not a policy to compare: repairs a first attempt that passes,
                                once, to measure how often a repair keeps correct code correct
  planners   one_step_voi, pomdp          every action
             pomdp_no_ask / _no_resample / _no_rollback   the POMDP without one action
             pomdp_constant     her model: one repair rate for every round and parent, one
                                after an ask, her false-pass rate for every test
A rule gives up when it stops on code that fails its visible tests and submits otherwise. Rules
do not read the belief, the rates or the prices, so one rule episode is scored at any give-up
price and human cost.

Runner. `run_episode` is her loop with all of the above, reading every model call and visible
test from a Tape (repro/adapters/tape.py). When a repair or a fresh attempt returns code the
episode has already seen, the belief goes back to the one held when that code was last current
(realistic_user.py, 2026-12-05); her runner raises there and the task is lost. No hidden test
and no grade enters this module.
"""
from __future__ import annotations

from dataclasses import asdict, replace

from repro.adapters import SRC  # noqa: F401  (puts src/ on sys.path)
from repro.adapters.ask_rates import AskRateController
from repro.adapters.costs import PaperPriors, pick
from repro.adapters.realistic_user import realistic_hint
from repro.adapters.resample import resample_belief
from repro.adapters.tape import Tape, digest

from real_policies import Priors, initial_belief, repair_belief, rollback_belief, test_belief  # noqa: E402

RULES = ("submit_untested", "test_only", "fixed_retry", "fixed_escalation", "always_ask", "fixed_resample")
PROBES = ("probe_repair_pass",)
PLANNERS = {"one_step_voi": ("one_step_voi", ()), "pomdp": ("pomdp", ()),
            "pomdp_no_ask": ("pomdp", ("ask",)), "pomdp_no_resample": ("pomdp", ("resample",)),
            "pomdp_no_rollback": ("pomdp", ("rollback",)), "pomdp_constant": ("pomdp", ())}
MODEL_CALLS = ("debug", "resample")
RATE_FIELDS = ("initial_correct", "false_pass", "preserve_correct", "plain", "ask_first", "ask_later",
               "false_pass_repaired", "resample_success", "repair_after_pass", "false_pass_after_pass",
               "constant_repair", "constant_ask")
# Her units (R 20, C_ver 10); paper units are x5 (repro/adapters/run.py COST_COLUMNS["tara"]).
SCALE = 5.0


def round_counts(history) -> tuple[int, int | None]:
    """(repairs since the last fresh attempt, that count when the ask was made or None). A fresh
    attempt restarts the count; an answer not yet used by a repair still counts as new after it
    (0), one already used never does (-1)."""
    since, ask_at = 0, None
    for e in history:
        if e["action"] == "debug":
            since += 1
        elif e["action"] == "resample":
            ask_at = None if ask_at is None else 0 if ask_at == since else -1
            since = 0
        elif e["action"] == "ask" and ask_at is None:
            ask_at = since
    return since, ask_at


def make_priors(rates: dict, give_up_penalty: float, human_cost: float, has_hints: bool, max_repairs: int = 3,
                question_call: bool = True) -> PaperPriors:
    """Her priors with the fold's rates, her costs, give-up worth -give_up_penalty (paper units) and
    ASK priced at human_cost (her units) plus, with the realistic user, the agent's question call."""
    base = Priors()
    return PaperPriors(
        initial_correct=rates["initial_correct"], repair_success=rates["plain"][0],
        preserve_correct=rates["preserve_correct"], false_pass=rates["false_pass"], true_pass=1.0,
        helpful_repair=rates["ask_first"], misleading_repair=rates["ask_first"],
        human_cost=human_cost + (base.debug_cost if question_call else 0.0), allow_human=has_hints,
        max_repairs=max_repairs, reward=20.0, verify_cost=10.0, allow_give_up=True,
        give_up_value=-give_up_penalty / SCALE)


class AllActionsController(AskRateController):
    def __init__(self, policy, priors, has_hints, rates, break_ties=True):
        if policy not in RULES + PROBES + tuple(PLANNERS):
            raise ValueError("Unknown policy: " + policy)
        kind, disabled = PLANNERS.get(policy, ("fixed_retry", ()))
        constant = policy == "pomdp_constant"
        plain = (rates["constant_repair"],) * len(rates["plain"]) if constant else rates["plain"]
        super().__init__(kind, priors, has_hints and "ask" not in disabled, break_ties, plain=plain,
                         ask_first=rates["constant_ask"] if constant else rates["ask_first"],
                         ask_later=rates["constant_ask"] if constant else rates["ask_later"],
                         false_pass_repaired=None if constant else rates["false_pass_repaired"])
        self.policy, self.disabled = policy, disabled
        self.is_planner = policy in PLANNERS
        self.resample_success = rates["resample_success"]
        self.resample_cost = priors.debug_cost
        # A repair of code that passed its visible tests; her model (pomdp_constant) has no such case.
        self._pass_parent = replace(priors, repair_success=rates["constant_repair"] if constant
                                    else rates["repair_after_pass"])
        self._after_pass = priors if constant else replace(priors, false_pass=rates["false_pass_after_pass"])
        # Set by the runner. What the current code is: False (a first or fresh attempt), "fail" or
        # "pass" (a repair of code that failed / passed its visible tests).
        self.fail_parent_fact = None
        # Set by the runner: a repair of the current code, with the current answer, already came
        # back unchanged. A planner then does not repair it again (the rates say nothing about a
        # second try at the same code and prompt); an ask or any new code lifts it. Rules ignore it.
        self.repair_blocked = False

    def plan(self, belief, remaining, tested, changed, rolled_back, asked, original_tested, repairs_left):
        horizon = min(remaining, 5)
        options = [a for a in self.actions(horizon, tested, changed, rolled_back, asked, repairs_left)
                   if not (a == "debug" and self.repair_blocked)]
        return pick([(self.action_value(a, belief, horizon, tested, changed, rolled_back, asked, original_tested,
                                        repairs_left), a) for a in options])

    # ---- the planner's model

    def actions(self, remaining, tested, changed, rolled_back, asked, repairs_left=None):
        result = super().actions(remaining, tested, changed, rolled_back, asked, repairs_left)
        if "rollback" in self.disabled:
            result = [a for a in result if a != "rollback"]
        left = self.priors.max_repairs if repairs_left is None else repairs_left
        if remaining and left > 0 and "resample" not in self.disabled:
            result.append("resample")
        return result

    def test_priors(self, changed, fail_parent):
        if changed and fail_parent == "pass":
            return self._after_pass
        return super().test_priors(changed, bool(fail_parent))

    def step_after_repair(self, belief, asked, since, ask_at, parent_passed):
        """The belief after a repair of the current code, by whether that code passed its visible tests."""
        if parent_passed:
            return repair_belief(belief, self._pass_parent, False)
        return self.repair_step(belief, asked, since, ask_at)

    def action_value(self, action, belief, h, tested, changed, rolled_back, asked, original_tested, repairs_left):
        if action == "debug":
            c = self._count(repairs_left)
            if not tested or c <= 0:
                raise ValueError("Repair requires current visible feedback and a remaining model call")
            parent_passed = c.cur_failed is False
            parent = "pass" if parent_passed else "fail" if c.cur_failed else False
            return -self.priors.debug_cost + self.search(
                self.step_after_repair(belief, asked, c.since, c.ask_at, parent_passed), h - 1, False, True,
                rolled_back, asked, original_tested,
                c.replace(c - 1, since=c.since + 1, fail_parent=parent, cur_failed=None))
        if action == "resample":
            c = self._count(repairs_left)
            if c <= 0:
                raise ValueError("A fresh attempt requires a remaining model call")
            ask_at = None if c.ask_at is None else 0 if c.ask_at == c.since else -1
            return -self.resample_cost + self.search(
                resample_belief(belief, self.resample_success), h - 1, False, True, rolled_back, asked,
                original_tested, c.replace(c - 1, since=0, ask_at=ask_at, fail_parent=False, cur_failed=None))
        return super().action_value(action, belief, h, tested, changed, rolled_back, asked, original_tested,
                                    repairs_left)

    def terminal_choices(self, belief, remaining, changed, rolled_back, asked, tested, repairs_left):
        c = self._count(repairs_left)
        choices = super().terminal_choices(belief, remaining, changed, rolled_back, asked, tested, c)
        if "rollback" in self.disabled:
            choices = [(v, a) for v, a in choices if a != "rollback"]
        repaired = self.stop_value(self.step_after_repair(belief, asked, c.since, c.ask_at, c.cur_failed is False)) \
            - self.priors.debug_cost
        choices = [(repaired, a) if a == "debug" else (v, a) for v, a in choices]
        if remaining > 0 and c > 0 and "resample" not in self.disabled:
            choices.append((self.stop_value(resample_belief(belief, self.resample_success))
                            - self.resample_cost, "resample"))
        return choices

    def one_step(self, belief, remaining, tested, changed, rolled_back, asked, repairs_left):
        """Her one-step rule, with the look-ahead carrying what the test would show: after a
        simulated pass, a repair is a repair of passing code (the inherited one would price it
        as a repair of failing code)."""
        c = self._count(repairs_left)
        scores = [(v, a) for v, a in self.terminal_choices(belief, remaining, changed, rolled_back, asked, tested, c)
                  if not (a == "debug" and self.repair_blocked)]
        if not tested:
            p = self.test_priors(changed, c.fail_parent)
            probability = sum(belief[i] * (p.true_pass if i % 2 else p.false_pass) for i in range(4))
            score = -p.test_cost
            for passed, likelihood in ((True, probability), (False, 1 - probability)):
                if likelihood > 1e-12:
                    after = c.replace(cur_failed=not passed, orig_failed=c.orig_failed if changed else not passed)
                    score += likelihood * max(self.terminal_choices(
                        test_belief(belief, passed, p), remaining - 1, changed, rolled_back, asked, True, after))[0]
            scores.append((score, "test"))
        if self.has_hints and not asked:
            score = -self.priors.human_cost + max(self.terminal_choices(
                belief, remaining - 1, changed, rolled_back, True, tested, c.replace(ask_at=c.since)))[0]
            scores.append((score, "ask"))
        return pick(scores)

    def repair_update(self, belief, asked, history, parent_passed=False):
        return self.step_after_repair(belief, asked, *round_counts(history), parent_passed)

    def observe(self, changed, feedback, history):
        super().observe(changed, feedback, history)
        if history and history[-1]["action"] == "resample":
            self._fail_parent = False
        if self.fail_parent_fact is not None:
            self._fail_parent = self.fail_parent_fact

    # ---- decisions

    def rule(self, remaining, tested, feedback, asked, history, calls_left):
        if self.policy == "submit_untested":
            return "submit"
        if not tested:
            return "test" if remaining else "submit"
        passed = feedback["passed"]
        repairs = sum(e["action"] == "debug" for e in history)
        if self.policy == "probe_repair_pass":
            return "debug" if passed and not repairs and remaining >= 2 and calls_left else \
                "submit" if passed else "give_up"
        if passed:
            return "submit"
        if not remaining or not calls_left or self.policy == "test_only":
            return "give_up"
        if self.has_hints and not asked and (
                self.policy == "always_ask" or self.policy == "fixed_escalation" and repairs):
            return "ask"
        return "resample" if self.policy == "fixed_resample" else "debug"

    def choose(self, belief, remaining, tested, changed, rolled_back, asked, original_tested, feedback, history):
        self.since, self.ask_at = round_counts(history)
        self.observe(changed, feedback, history)
        calls_left = max(0, self.priors.max_repairs - sum(e["action"] in MODEL_CALLS for e in history))
        if not self.is_planner:
            return self.rule(remaining, tested, feedback, asked, history, calls_left)
        if remaining == 0:
            return self.final_stop(belief, feedback)
        if self.kind == "one_step_voi":
            return self.one_step(belief, remaining, tested, changed, rolled_back, asked, calls_left)
        return self.plan(belief, remaining, tested, changed, rolled_back, asked, original_tested, calls_left)


def run_episode(problem: dict, repeat: int, controller: AllActionsController, tape: Tape, agent, sandbox,
                user=None, budget: int = 7) -> dict:
    """One episode of controller.policy on (problem, repeat). Returns the episode without task
    text or code: actions, versions (code digests and the tape keys of the calls that wrote them)
    and, for planners, the belief before each action."""
    task_id, priors = problem["task_id"], controller.priors
    planner = controller.is_planner
    visible_tests = "\n".join(problem["visible_tests"])
    first = tape.call(task_id, repeat, "generate", (), 0, lambda seed: agent.generate_solution(problem, seed=seed))
    code = original = first["call"]["code"]
    versions = [{"digest": digest(code), "kind": "generate", "parent": None, "key": first["key"]}]
    belief = initial_belief(priors) if planner else None
    history, events = [], []
    feedback_of, last_belief, first_version = {}, {}, {digest(code): 0}
    unchanged = set()  # (code, answer) whose repair came back unchanged
    fail_parent = {digest(code): False}  # by code: False, or "fail" / "pass" for a repair, by its parent's tests
    version, rolled_back, asked, hint, gave_up = 0, False, False, "", False

    def new_version(new_code, kind, key):
        versions.append({"digest": digest(new_code), "kind": kind, "parent": version, "key": key})
        return len(versions) - 1

    def moved_to(new_code, fresh_belief):
        """The belief after the current code became new_code through a model call."""
        if not planner or new_code == code:
            return belief
        if new_code == original:
            return rollback_belief(belief)
        if digest(new_code) in last_belief:  # an earlier version: same code, same correctness
            return last_belief[digest(new_code)]
        return fresh_belief()

    for step in range(budget + 1):
        fingerprint = digest(code)
        feedback = feedback_of.get(fingerprint)
        tested, changed = feedback is not None, code != original
        last_belief[fingerprint] = belief
        controller.fail_parent_fact = fail_parent[fingerprint]
        controller.repair_blocked = (fingerprint, digest(hint)) in unchanged
        action = controller.choose(belief, budget - step, tested, changed, rolled_back, asked,
                                   digest(original) in feedback_of, feedback, history)
        event = {"action": action, "version": version}
        if planner:
            event["belief_correct"] = belief[1] + belief[3]
        events.append(event)
        if action in ("submit", "give_up"):
            gave_up = action == "give_up"
            break
        calls = sum(e["action"] in MODEL_CALLS for e in history)
        if action == "test":
            if tested:
                raise RuntimeError("Controller requested duplicate test evidence")
            result = tape.visible(task_id, code, lambda: sandbox.run(code, visible_tests))
            feedback_of[fingerprint] = result
            event["passed"] = bool(result["passed"])
            if planner:
                belief = controller.test_update(belief, result["passed"], changed)
        elif action == "debug":
            if not tested or calls >= priors.max_repairs:
                raise RuntimeError("Repair needs a visible test result and a remaining model call")
            context = (fingerprint, digest(hint))
            nth = sum(e.get("context") == context for e in history)
            since, ask_at = round_counts(history)
            meta = {"round": since, "asked": asked, "first_after_ask": asked and ask_at == since,
                    "parent": fingerprint, "parent_passed": bool(feedback["passed"]), "policy": controller.policy}
            entry = tape.call(task_id, repeat, "repair", context, nth, lambda seed: agent.repair_solution(
                problem, code, {"visible_test_result": feedback, "simulated_human_hint": hint}, seed=seed), meta)
            new_code = entry["call"]["code"]
            belief = moved_to(new_code, lambda: controller.repair_update(belief, asked, history, feedback["passed"]))
            event.update(context=context, same_code=new_code == code, key=entry["key"])
            if new_code == code:
                unchanged.add(context)
            if digest(new_code) in first_version and new_code != code:
                event["revisited_version"] = first_version[digest(new_code)]
            fail_parent.setdefault(digest(new_code), "pass" if feedback["passed"] else "fail")
            version = new_version(new_code, "repair", entry["key"])
            code = new_code
        elif action == "resample":
            if calls >= priors.max_repairs:
                raise RuntimeError("A fresh attempt needs a remaining model call")
            nth = sum(e["action"] == "resample" for e in history)
            entry = tape.call(task_id, repeat, "fresh", (), nth,
                              lambda seed: agent.generate_solution(problem, seed=seed),
                              {"first_attempt_passed": bool(feedback_of.get(digest(original), {}).get("passed")),
                               "policy": controller.policy})
            new_code = entry["call"]["code"]
            belief = moved_to(new_code, lambda: resample_belief(belief, controller.resample_success))
            event.update(same_code=new_code == code, key=entry["key"])
            if digest(new_code) in first_version and new_code != code:
                event["revisited_version"] = first_version[digest(new_code)]
            fail_parent.setdefault(digest(new_code), False)
            version = new_version(new_code, "fresh", entry["key"])
            code = new_code
        elif action == "rollback":
            if not changed or rolled_back:
                raise RuntimeError("Illegal rollback")
            code, version, rolled_back = original, 0, True
            if planner:
                belief = rollback_belief(belief)
        elif action == "ask":
            if asked or not problem.get("human_hint") or user is None:
                raise RuntimeError("Illegal request for help")

            def ask(seed):
                text, extra = realistic_hint(problem, code, (feedback or {}).get("feedback", ""), agent, user, seed)
                return {"hint": text, **extra}

            entry = tape.call(task_id, repeat, "ask", (fingerprint, tested), 0, ask, {"policy": controller.policy})
            hint, asked = entry["call"]["hint"], True
            event["key"] = entry["key"]
        else:
            raise ValueError("Unknown action: " + action)
        first_version.setdefault(digest(code), version)
        history.append(event)
    for event in events:
        event.pop("context", None)
    return {"task_id": task_id, "repeat": repeat, "policy": controller.policy, "events": events,
            "versions": versions, "final_version": version, "gave_up": gave_up,
            "priors": asdict(priors) if planner else None}


def utility(episode: dict, correct: bool, give_up_penalty: float, human_cost: float,
            question_call: bool = True) -> dict:
    """Paper units, her cost column (R 100, C_ver 50, test 2, model call 4.5, rollback 2.75): the
    reward if it submitted correct code, minus C_ver if it submitted, minus give_up_penalty if it
    gave up, minus every action. An ask costs 5 x human_cost plus the agent's question call."""
    from repro.adapters.run import COST_COLUMNS
    c = COST_COLUMNS["tara"]
    count = {a: sum(e["action"] == a for e in episode["events"]) for a in ("test", "debug", "resample", "rollback", "ask")}
    ask_price = SCALE * human_cost + (c["model_call"] if question_call else 0.0)
    spent = (c["test"] * count["test"] + c["model_call"] * (count["debug"] + count["resample"])
             + c["rollback"] * count["rollback"] + ask_price * count["ask"])
    submitted = not episode["gave_up"]
    return {"submitted": submitted, "correct": bool(correct), "action_cost": spent, **{f"n_{a}": n for a, n in count.items()},
            "utility": c["reward"] * (submitted and bool(correct)) - c["verify"] * submitted
                       - give_up_penalty * (not submitted) - spent}

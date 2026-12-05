"""Paper cost vectors and the give-up action for Tara's controllers, as a wrapper; src/ is unchanged.

Same behaviour as repro/patches/0001-cost-vector-and-give-up.patch (INTEGRATION.md I12-I15),
without editing src/: repro/tests/test_costs.py checks that every decision matches the patched
module on the patch's own grid. Her code stays runnable as the reference.

  PaperPriors       her Priors plus reward (20), verify_cost (10), allow_give_up (False) and
                    give_up_value (0, the paper's; negative prices leaving a task unsolved);
                    submitting is worth reward * P(correct) - verify_cost. With the defaults this
                    is her 20 * P - 10, and every decision is hers.
  GiveUpController  her Controller with "give_up" (give_up_value, ends the episode, no submission) as
                    one more terminal choice for the planner and one-step VoI; fixed policies give
                    up instead of submitting when repairs or actions are spent and tests still
                    fail, and submit on a public pass whatever the budget.
  PaperResampleController   the same for repro.adapters.resample's policies.

break_ties: her planners pick max over (value, action name), so an exact tie goes to the name
that sorts last. With a free rollback (paper columns, I14), "rollback, then repair" ties with
"repair" whenever the first version is known wrong, and rollback wins by name. break_ties=True
picks among exact ties in TIE_ORDER instead (rollback last), which changes no value.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from repro.adapters import SRC  # noqa: F401  (puts src/ on sys.path)
from repro.adapters.resample import RESAMPLE_POLICIES, SCHEDULES, ResampleController
from repro.adapters.resample import run_trajectory as _run_trajectory

from real_policies import Controller, Priors, repair_belief, rollback_belief, test_belief  # noqa: E402

TIE_ORDER = ("submit", "give_up", "test", "debug", "resample", "ask", "rollback")
TIE_TOLERANCE = 1e-9


@dataclass(frozen=True)
class PaperPriors(Priors):
    reward: float = 20.0
    verify_cost: float = 10.0
    allow_give_up: bool = False
    give_up_value: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        if not math.isfinite(self.give_up_value) or self.give_up_value > 0:
            raise ValueError("give_up_value must be zero or negative")
        if not math.isfinite(self.verify_cost) or self.verify_cost < 0:
            raise ValueError("verify_cost must be nonnegative")
        if not math.isfinite(self.reward) or self.reward <= 0:
            raise ValueError("reward must be positive")


def paper_value(belief, priors) -> float:
    reward, verify_cost = getattr(priors, "reward", 20.0), getattr(priors, "verify_cost", 10.0)
    return reward * (belief[1] + belief[3]) - verify_cost


def pick(scores):
    """Best (value, action) with exact ties broken by TIE_ORDER."""
    best = max(v for v, _ in scores)
    tied = [a for v, a in scores if v >= best - TIE_TOLERANCE]
    return min(tied, key=TIE_ORDER.index)


class GiveUpController(Controller):
    def __init__(self, kind, priors, has_hints=False, break_ties=False):
        super().__init__(kind, priors, has_hints)
        self.break_ties = break_ties

    @property
    def allow_give_up(self) -> bool:
        return bool(getattr(self.priors, "allow_give_up", False))

    @property
    def give_up_value(self) -> float:
        return float(getattr(self.priors, "give_up_value", 0.0))

    def stop_value(self, belief):
        submit = paper_value(belief, self.priors)
        return max(submit, self.give_up_value) if self.allow_give_up else submit

    def final_stop(self, belief, feedback=None):
        """The choice when no action is left. Fixed policies keep their gate (submit on a public
        pass, give up on a failure); the planners stop on the belief."""
        if self.kind.startswith("fixed"):
            return "give_up" if self.allow_give_up and feedback and not feedback["passed"] else "submit"
        return "give_up" if self.stop_value(belief) > paper_value(belief, self.priors) else "submit"

    def actions(self, remaining, tested, changed, rolled_back, asked, repairs_left=None):
        result = super().actions(remaining, tested, changed, rolled_back, asked, repairs_left)
        if self.allow_give_up:
            result.insert(1, "give_up")
        return result

    def action_value(self, action, belief, h, tested, changed, rolled_back, asked,
                     original_tested, repairs_left):
        if action == "submit":
            return paper_value(belief, self.priors)
        if action == "give_up":
            return self.give_up_value
        return super().action_value(action, belief, h, tested, changed, rolled_back, asked,
                                    original_tested, repairs_left)

    def _search(self, belief, h, tested, changed, rolled_back, asked, original_tested, repairs_left):
        if h == 0:
            return self.stop_value(belief)
        return max(self.action_value(a, belief, h, tested, changed, rolled_back, asked,
                                     original_tested, repairs_left)
                   for a in self.actions(h, tested, changed, rolled_back, asked, repairs_left))

    def terminal_choices(self, belief, remaining, changed, rolled_back, asked, tested, repairs_left):
        choices = [(paper_value(belief, self.priors), "submit")]
        if self.allow_give_up:
            choices.append((self.give_up_value, "give_up"))
        if remaining > 0:
            if tested and repairs_left > 0:
                choices.append((self.stop_value(repair_belief(belief, self.priors, asked))
                                - self.priors.debug_cost, "debug"))
            if changed and not rolled_back:
                choices.append((self.stop_value(rollback_belief(belief))
                                - self.priors.rollback_cost, "rollback"))
        return choices

    def one_step(self, belief, remaining, tested, changed, rolled_back, asked, repairs_left):
        if not self.break_ties:
            return super().one_step(belief, remaining, tested, changed, rolled_back, asked, repairs_left)
        p = self.priors
        scores = self.terminal_choices(belief, remaining, changed, rolled_back, asked, tested, repairs_left)
        if not tested:
            probability = sum(belief[i] * (p.true_pass if i % 2 else p.false_pass) for i in range(4))
            score = -p.test_cost
            for passed, likelihood in ((True, probability), (False, 1 - probability)):
                if likelihood > 1e-12:
                    posterior = test_belief(belief, passed, p)
                    score += likelihood * max(self.terminal_choices(
                        posterior, remaining - 1, changed, rolled_back, asked, True, repairs_left))[0]
            scores.append((score, "test"))
        if self.has_hints and not asked:
            score = -p.human_cost + max(self.terminal_choices(
                belief, remaining - 1, changed, rolled_back, True, tested, repairs_left))[0]
            scores.append((score, "ask"))
        return pick(scores)

    def plan(self, belief, remaining, tested, changed, rolled_back, asked, original_tested, repairs_left):
        horizon = min(remaining, 5)
        options = self.actions(horizon, tested, changed, rolled_back, asked, repairs_left)
        scores = [(self.action_value(a, belief, horizon, tested, changed, rolled_back,
                                     asked, original_tested, repairs_left), a) for a in options]
        return pick(scores) if self.break_ties else max(scores)[1]

    def choose(self, belief, remaining, tested, changed, rolled_back, asked,
               original_tested, feedback, history):
        if remaining == 0:
            return self.final_stop(belief, feedback)
        if self.kind == "pomdp" and self.break_ties:
            repairs_left = max(0, self.priors.max_repairs - sum(e["action"] == "debug" for e in history))
            return self.plan(belief, remaining, tested, changed, rolled_back, asked, original_tested, repairs_left)
        action = super().choose(belief, remaining, tested, changed, rolled_back, asked,
                                original_tested, feedback, history)
        if (action == "submit" and self.kind.startswith("fixed") and self.allow_give_up
                and not (feedback and feedback["passed"])):
            return "give_up"
        return action


class PaperResampleController(ResampleController, GiveUpController):
    def __init__(self, kind, priors, has_hints=False, resample_success=None, resample_cost=None, break_ties=False):
        super().__init__(kind, priors, has_hints, resample_success, resample_cost)
        self.break_ties = break_ties

    def choose(self, belief, remaining, tested, changed, rolled_back, asked,
               original_tested, feedback, history):
        if remaining == 0:
            return self.final_stop(belief, feedback)
        if self.policy == "pomdp_resample" and self.break_ties:
            calls_left = max(0, self.priors.max_repairs - sum(e["action"] in ("debug", "resample") for e in history))
            return self.plan(belief, remaining, tested, changed, rolled_back, asked, original_tested, calls_left)
        action = ResampleController.choose(self, belief, remaining, tested, changed, rolled_back, asked,
                                           original_tested, feedback, history)
        if (action == "submit" and self.policy in SCHEDULES and self.allow_give_up
                and not (feedback and feedback["passed"])):
            return "give_up"
        return action


def make_controller(policy, priors, has_hints=False, resample_success=None, resample_cost=None, break_ties=False):
    if policy in RESAMPLE_POLICIES:
        return PaperResampleController(policy, priors, has_hints, resample_success, resample_cost, break_ties)
    return GiveUpController(policy, priors, has_hints, break_ties)


def run_trajectory(problem, agent, sandbox, policy, priors, budget, seed, output,
                   initial_generation=None, initial_source=None, priors_metadata=None,
                   resample_success=None, resample_cost=None, resample_source=None,
                   break_ties=False, controller=None):
    """Her loop (via repro.adapters.resample) with the give-up controllers; trace["gave_up"] marks
    an episode that ended without a submission. Pass `controller` to reuse one across episodes."""
    if controller is None:
        controller = make_controller(policy, priors, bool(problem.get("human_hint")), resample_success,
                                     resample_cost, break_ties)
    return _run_trajectory(problem, agent, sandbox, policy, priors, budget, seed, output, initial_generation,
                           initial_source, priors_metadata, resample_success, resample_cost, resample_source,
                           controller=controller)

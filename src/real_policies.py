"""Small real-code controllers with explicit or training-fitted probabilities.

Unlike the toy simulator, a visible suite is deterministic for each code
version. It can supply evidence once. Human help supplies a public hint;
its reliability changes the assumed repair success, not hidden-test access.
"""
from dataclasses import dataclass
from functools import lru_cache
import math


@dataclass(frozen=True)
class Priors:
    initial_correct: float = 0.3
    repair_success: float = 0.4
    preserve_correct: float = 0.95
    false_pass: float = 0.4
    true_pass: float = 1.0
    helpful_repair: float = 0.65
    misleading_repair: float = 0.2
    human_reliability: float = 0.75
    test_cost: float = 0.4
    debug_cost: float = 0.9
    rollback_cost: float = 0.55
    human_cost: float = 1.3
    allow_human: bool = True
    max_repairs: int = 3

    def __post_init__(self):
        for name in ("initial_correct", "repair_success", "preserve_correct", "false_pass",
                     "helpful_repair", "misleading_repair", "human_reliability"):
            if not math.isfinite(getattr(self, name)) or not 0 < getattr(self, name) < 1:
                raise ValueError(name + " must lie strictly between zero and one")
        for name in ("test_cost", "debug_cost", "rollback_cost", "human_cost"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(name + " must be nonnegative")
        if not math.isfinite(self.true_pass) or not 0 < self.true_pass <= 1:
            raise ValueError("true_pass must be in (0, 1]")
        if type(self.max_repairs) is not int or self.max_repairs < 0:
            raise ValueError("max_repairs must be a nonnegative integer")


def initial_belief(priors):
    p = priors.initial_correct
    # Order: (original bad,current bad), (bad,good), (good,bad), (good,good).
    return (1 - p, 0.0, 0.0, p)


def value(belief):
    return 20 * (belief[1] + belief[3]) - 10


def repair_belief(belief, priors, asked):
    p = priors.repair_success
    if asked:
        r = priors.human_reliability
        p = r * priors.helpful_repair + (1 - r) * priors.misleading_repair
    result = []
    for offset in (0, 2):
        good = belief[offset] * p + belief[offset + 1] * priors.preserve_correct
        result.extend((belief[offset] + belief[offset + 1] - good, good))
    return tuple(result)


def rollback_belief(belief):
    return (belief[0] + belief[1], 0.0, 0.0, belief[2] + belief[3])


def test_belief(belief, passed, priors):
    weights = ((priors.false_pass, priors.true_pass) if passed
               else (1 - priors.false_pass, 1 - priors.true_pass))
    result = [p * weights[i % 2] for i, p in enumerate(belief)]
    total = sum(result)
    if total <= 0:
        raise ValueError("Observation has zero probability under assumed model")
    return tuple(p / total for p in result)


class Controller:
    def __init__(self, kind, priors, has_hints=False):
        self.kind = kind
        self.priors = priors
        self.has_hints = has_hints and priors.allow_human
        self.search = lru_cache(maxsize=20000)(self._search)

    def actions(self, remaining, tested, changed, rolled_back, asked, repairs_left=None):
        if repairs_left is None:
            repairs_left = self.priors.max_repairs
        result = ["submit"]
        if remaining:
            # The fitted repair model was collected with current test feedback.
            if tested and repairs_left > 0:
                result.append("debug")
            if not tested:
                result.append("test")
            if changed and not rolled_back:
                result.append("rollback")
            if self.has_hints and not asked:
                result.append("ask")
        return result

    def action_value(self, action, belief, h, tested, changed, rolled_back, asked,
                     original_tested, repairs_left):
        p = self.priors
        if action == "submit":
            return value(belief)
        if action == "debug":
            if not tested or repairs_left <= 0:
                raise ValueError("Repair requires current visible feedback and a remaining repair call")
            return -p.debug_cost + self.search(repair_belief(belief, p, asked), h - 1,
                                              False, True, rolled_back, asked, original_tested,
                                              repairs_left - 1)
        if action == "rollback":
            return -p.rollback_cost + self.search(rollback_belief(belief), h - 1,
                                                 original_tested, False, True, asked, original_tested,
                                                 repairs_left)
        if action == "ask":
            return -p.human_cost + self.search(belief, h - 1, tested, changed,
                                              rolled_back, True, original_tested, repairs_left)
        pass_probability = sum(belief[i] * (p.true_pass if i % 2 else p.false_pass) for i in range(4))
        expected = -p.test_cost
        for passed, probability in ((True, pass_probability), (False, 1 - pass_probability)):
            if probability > 1e-12:
                posterior = test_belief(belief, passed, p)
                expected += probability * self.search(posterior, h - 1, True, changed,
                                                      rolled_back, asked,
                                                      original_tested or not changed, repairs_left)
        return expected

    def _search(self, belief, h, tested, changed, rolled_back, asked, original_tested, repairs_left):
        if h == 0:
            return value(belief)
        return max(self.action_value(a, belief, h, tested, changed, rolled_back, asked,
                                     original_tested, repairs_left)
                   for a in self.actions(h, tested, changed, rolled_back, asked, repairs_left))

    def terminal_choices(self, belief, remaining, changed, rolled_back, asked, tested, repairs_left):
        choices = [(value(belief), "submit")]
        if remaining > 0:
            if tested and repairs_left > 0:
                choices.append((value(repair_belief(belief, self.priors, asked))
                                - self.priors.debug_cost, "debug"))
            if changed and not rolled_back:
                choices.append((value(rollback_belief(belief))
                                - self.priors.rollback_cost, "rollback"))
        return choices

    def one_step(self, belief, remaining, tested, changed, rolled_back, asked, repairs_left):
        scores = self.terminal_choices(belief, remaining, changed, rolled_back, asked, tested, repairs_left)
        if not tested:
            probability = sum(belief[i] * (self.priors.true_pass if i % 2 else self.priors.false_pass)
                              for i in range(4))
            score = -self.priors.test_cost
            for passed, likelihood in ((True, probability), (False, 1 - probability)):
                if likelihood > 1e-12:
                    posterior = test_belief(belief, passed, self.priors)
                    score += likelihood * max(self.terminal_choices(
                        posterior, remaining - 1, changed, rolled_back, asked, True, repairs_left))[0]
            scores.append((score, "test"))
        if self.has_hints and not asked:
            score = -self.priors.human_cost + max(self.terminal_choices(
                belief, remaining - 1, changed, rolled_back, True, tested, repairs_left))[0]
            scores.append((score, "ask"))
        return max(scores)[1]

    def choose(self, belief, remaining, tested, changed, rolled_back, asked,
               original_tested, feedback, history):
        if remaining == 0:
            return "submit"
        repairs = sum(e["action"] == "debug" for e in history)
        repairs_left = max(0, self.priors.max_repairs - repairs)
        if self.kind.startswith("fixed"):
            if not tested:
                return "test"
            if feedback and feedback["passed"]:
                return "submit"
            if self.kind == "fixed_escalation" and self.has_hints and repairs and not asked:
                return "ask"
            if self.kind == "fixed_rollback" and repairs and changed and not rolled_back:
                return "rollback"
            return "debug" if repairs_left else "submit"
        if self.kind == "one_step_voi":
            return self.one_step(belief, remaining, tested, changed, rolled_back, asked, repairs_left)
        horizon = min(remaining, 5)
        options = self.actions(horizon, tested, changed, rolled_back, asked, repairs_left)
        scores = [(self.action_value(a, belief, horizon, tested, changed, rolled_back,
                                     asked, original_tested, repairs_left), a) for a in options]
        return max(scores)[1]

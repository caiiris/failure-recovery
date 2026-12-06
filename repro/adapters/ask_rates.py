"""Repair success that depends on the round and on repairs since an ask, for Tara's controllers,
as a wrapper; src/ and the other adapters are unchanged.

Her model gives every plain repair `repair_success` and every repair after an ask the hint
mixture human_reliability * helpful_repair + (1 - human_reliability) * misleading_repair. Q10
(HumanEvalComm, Qwen2.5-Coder-32B) measured instead that the answer helps the repair right after
it about as much whenever the ask comes (realistic user 35.4% / 30.7% / 33.5% after 0 / 1 / 2
failed repairs), and the repairs after that fall back near the plain rate. Here

    plain[k]     P(the (k+1)-th repair fixes wrong code | no ask yet), k = repairs so far
    ask_first    P(the first repair after the ask fixes wrong code), whatever the round
    ask_later    P(a later repair after the ask fixes wrong code)

Optionally, `false_pass_repaired` replaces her false_pass for a visible test of code made by
repairing code that failed its visible tests (Q9 + Q10 train: 0.068 against 0.280 for first
attempts). Q9/Q10 have no repairs of passing code, so a test of such a repair keeps hers, as does
the first attempt. Unset, every test uses hers.

A repair past the end of `plain` uses its last rate. The repair count and the round of the ask
are observed, so the planner carries both in its state (`Count`); everything else (belief, tests,
rollback, costs, give-up) is hers and repro.adapters.costs'. preserve_correct does not depend on
either count. With plain = (p, p, p) and ask_first = ask_later = her mixture, every decision
equals the wrapped controller's (repro/tests/test_ask_rates.py).
"""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from repro.adapters import SRC  # noqa: F401  (puts src/ on sys.path)
from repro.adapters import costs

from real_policies import repair_belief, rollback_belief, test_belief  # noqa: E402

# Policies for the E6 runner (`run.py evaluate --ask-rates`): her planners with these rates.
ROUND_POLICIES = ("one_step_voi_rounds", "pomdp_rounds")


def load_ask_rates(path: Path) -> dict:
    """{"plain": [p1, ...], "ask_first": a1, "ask_later": a2, ...} from a JSON file, checked."""
    data = json.loads(Path(path).read_text())
    rates = {"plain": tuple(float(r) for r in data["plain"]), "ask_first": float(data["ask_first"]),
             "ask_later": float(data["ask_later"]),
             "false_pass_repaired": None if data.get("false_pass_repaired") is None else float(data["false_pass_repaired"])}
    checked = (*rates["plain"], rates["ask_first"], rates["ask_later"]) + (
        () if rates["false_pass_repaired"] is None else (rates["false_pass_repaired"],))
    if not rates["plain"] or any(not math.isfinite(r) or not 0 < r < 1 for r in checked):
        raise ValueError(f"{path}: rates must lie strictly between zero and one")
    return {**rates, "source": data.get("source"), "path": str(path)}


def make_round_controller(policy: str, priors, has_hints: bool, rates: dict, break_ties: bool = False):
    if policy not in ROUND_POLICIES:
        raise ValueError(f"{policy} is not one of {ROUND_POLICIES}")
    return AskRateController(policy.removesuffix("_rounds"), priors, has_hints, break_ties, plain=rates["plain"],
                             ask_first=rates["ask_first"], ask_later=rates["ask_later"],
                             false_pass_repaired=rates.get("false_pass_repaired"))


class Count(int):
    """Repair calls left (an int, so her code works unchanged) that also carries `since`, repairs
    made so far, `ask_at`, the value of `since` when the ask was made (None before it), and what
    the test model needs: `fail_parent` (the current code is a repair of code that failed its
    visible tests), `cur_failed` and `orig_failed` (the visible result of the current and of the
    original code, None if not tested)."""

    FIELDS = ("since", "ask_at", "fail_parent", "cur_failed", "orig_failed")
    DEFAULTS = (0, None, False, None, None)

    def __new__(cls, left, since=0, ask_at=None, fail_parent=False, cur_failed=None, orig_failed=None):
        obj = super().__new__(cls, left)
        obj.since, obj.ask_at = since, ask_at
        obj.fail_parent, obj.cur_failed, obj.orig_failed = fail_parent, cur_failed, orig_failed
        return obj

    def state(self) -> tuple:
        return tuple(getattr(self, f) for f in self.FIELDS)

    def replace(self, left=None, **changes) -> "Count":
        values = dict(zip(self.FIELDS, self.state()), **changes)
        return Count(int(self) if left is None else left, **values)

    def __eq__(self, other):
        if not isinstance(other, int):
            return NotImplemented
        theirs = other.state() if isinstance(other, Count) else self.DEFAULTS
        return (int(self), self.state()) == (int(other), theirs)

    def __ne__(self, other):
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    def __hash__(self):
        return hash(int(self)) if self.state() == self.DEFAULTS else hash((int(self), self.state()))

    def __repr__(self):
        return f"Count({int(self)}, " + ", ".join(f"{f}={v}" for f, v in zip(self.FIELDS, self.state())) + ")"


def counts(history) -> tuple[int, int | None]:
    """(repairs so far, repairs made before the ask or None) from the runner's completed events."""
    since, ask_at = 0, None
    for e in history:
        if e["action"] == "debug":
            since += 1
        elif e["action"] == "ask" and ask_at is None:
            ask_at = since
    return since, ask_at


class AskRateController(costs.GiveUpController):
    """Her controller (fixed_*, one_step_voi, pomdp) with repair rates by round and by repairs
    since the ask. `choose` keeps the counts on the controller while it runs: one per thread."""

    def __init__(self, kind, priors, has_hints=False, break_ties=False, *, plain, ask_first, ask_later,
                 false_pass_repaired=None):
        super().__init__(kind, priors, has_hints, break_ties)
        rates = (*plain, ask_first, ask_later) + (() if false_pass_repaired is None else (false_pass_repaired,))
        if not plain or any(not math.isfinite(r) or not 0 < r < 1 for r in rates):
            raise ValueError("rates must lie strictly between zero and one")
        self.plain, self.ask_first, self.ask_later = tuple(plain), ask_first, ask_later
        self.false_pass_repaired = false_pass_repaired
        self.since, self.ask_at = 0, None
        self._fail_parent, self._cur_failed, self._orig_failed, self._prev_feedback = False, None, None, None
        self._priors = {}
        self._base = priors
        self._repaired = priors if false_pass_repaired is None else replace(priors, false_pass=false_pass_repaired)

    def test_priors(self, changed: bool, fail_parent: bool):
        """false_pass_repaired was measured on repairs of code that failed its visible tests, so it
        is used only for those; any other code (the first attempt, a repair of passing code) has hers."""
        return self._repaired if changed and fail_parent else self._base

    def test_update(self, belief, passed, changed):
        """The runner's belief update after a visible test of the current code (after `choose`)."""
        return test_belief(belief, passed, self.test_priors(changed, self._fail_parent))

    def _with_test_priors(self, changed, fail_parent, call):
        saved, self.priors = self.priors, self.test_priors(changed, fail_parent)
        try:
            return call()
        finally:
            self.priors = saved

    def rate(self, since: int, ask_at: int | None, asked: bool) -> float:
        if asked:
            return self.ask_first if since == (since if ask_at is None else ask_at) else self.ask_later
        return self.plain[min(since, len(self.plain) - 1)]

    def repair_step(self, belief, asked, since, ask_at):
        p = self.rate(since, ask_at, asked)
        if p not in self._priors:
            self._priors[p] = replace(self.priors, repair_success=p)
        return repair_belief(belief, self._priors[p], False)

    def repair_update(self, belief, asked, history):
        """The runner's belief update after a repair; `history` is the events before it."""
        return self.repair_step(belief, asked, *counts(history))

    def _count(self, repairs_left) -> Count:
        if isinstance(repairs_left, Count):
            return repairs_left
        return Count(repairs_left, self.since, self.ask_at, self._fail_parent, self._cur_failed, self._orig_failed)

    def action_value(self, action, belief, h, tested, changed, rolled_back, asked, original_tested, repairs_left):
        c = self._count(repairs_left)
        if action == "debug":
            if not tested or c <= 0:
                raise ValueError("Repair requires current visible feedback and a remaining repair call")
            return -self.priors.debug_cost + self.search(
                self.repair_step(belief, asked, c.since, c.ask_at), h - 1, False, True, rolled_back, asked,
                original_tested, c.replace(c - 1, since=c.since + 1, fail_parent=bool(c.cur_failed), cur_failed=None))
        if action == "ask":
            return -self.priors.human_cost + self.search(belief, h - 1, tested, changed, rolled_back, True,
                                                         original_tested, c.replace(ask_at=c.since))
        if action == "rollback":
            return -self.priors.rollback_cost + self.search(
                rollback_belief(belief), h - 1, original_tested, False, True, asked, original_tested,
                c.replace(fail_parent=False, cur_failed=c.orig_failed))
        if action == "test":
            p = self.test_priors(changed, c.fail_parent)
            pass_probability = sum(belief[i] * (p.true_pass if i % 2 else p.false_pass) for i in range(4))
            expected = -p.test_cost
            for passed, probability in ((True, pass_probability), (False, 1 - pass_probability)):
                if probability > 1e-12:
                    after = c.replace(cur_failed=not passed, orig_failed=c.orig_failed if changed else not passed)
                    expected += probability * self.search(test_belief(belief, passed, p), h - 1, True, changed,
                                                          rolled_back, asked, original_tested or not changed, after)
            return expected
        return super().action_value(action, belief, h, tested, changed, rolled_back, asked, original_tested, c)

    def one_step(self, belief, remaining, tested, changed, rolled_back, asked, repairs_left):
        return self._with_test_priors(changed, self._fail_parent, lambda: super(AskRateController, self).one_step(
            belief, remaining, tested, changed, rolled_back, asked, repairs_left))

    def terminal_choices(self, belief, remaining, changed, rolled_back, asked, tested, repairs_left):
        c = self._count(repairs_left)
        choices = super().terminal_choices(belief, remaining, changed, rolled_back, asked, tested, c)
        repaired = self.stop_value(self.repair_step(belief, asked, c.since, c.ask_at)) - self.priors.debug_cost
        return [(repaired, a) if a == "debug" else (v, a) for v, a in choices]

    def observe(self, changed, feedback, history):
        """Keep the test-model facts for the real episode. Called by `choose` at every step, so the
        feedback of the previous call is the result of the code the last repair was made from."""
        if not history:
            self._fail_parent, self._orig_failed = False, None
        elif history[-1]["action"] == "debug" and feedback is None:
            self._fail_parent = self._prev_feedback is not None and not self._prev_feedback["passed"]
        elif history[-1]["action"] == "rollback":
            self._fail_parent = False
        self._cur_failed = None if feedback is None else not feedback["passed"]
        if not changed and feedback is not None:
            self._orig_failed = not feedback["passed"]
        self._prev_feedback = feedback

    def choose(self, belief, remaining, tested, changed, rolled_back, asked, original_tested, feedback, history):
        self.since, self.ask_at = counts(history)
        self.observe(changed, feedback, history)
        return super().choose(belief, remaining, tested, changed, rolled_back, asked, original_tested, feedback, history)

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

Optionally, `false_pass_repaired` replaces her false_pass for a visible test of code a repair
changed (Q9 + Q10 train: 0.068 against 0.280 for first attempts); unset, every test uses hers.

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

from real_policies import repair_belief, test_belief  # noqa: E402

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
    made so far, and `ask_at`, the value of `since` when the ask was made (None before it)."""

    def __new__(cls, left, since=0, ask_at=None):
        obj = super().__new__(cls, left)
        obj.since, obj.ask_at = since, ask_at
        return obj

    def __eq__(self, other):
        if not isinstance(other, int):
            return NotImplemented
        return (int(self), self.since, self.ask_at) == (int(other), getattr(other, "since", 0), getattr(other, "ask_at", None))

    def __ne__(self, other):
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    def __hash__(self):
        return hash((int(self), self.since, self.ask_at)) if self.since or self.ask_at is not None else hash(int(self))

    def __repr__(self):
        return f"Count({int(self)}, since={self.since}, ask_at={self.ask_at})"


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
        self._priors = {}
        self._base = priors
        self._repaired = priors if false_pass_repaired is None else replace(priors, false_pass=false_pass_repaired)

    def test_priors(self, changed: bool):
        """A visible test of code a repair changed uses false_pass_repaired; of the first attempt, hers."""
        return self._repaired if changed else self._base

    def test_update(self, belief, passed, changed):
        """The runner's belief update after a visible test."""
        return test_belief(belief, passed, self.test_priors(changed))

    def _with_test_priors(self, changed, call):
        saved, self.priors = self.priors, self.test_priors(changed)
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
        return repairs_left if isinstance(repairs_left, Count) else Count(repairs_left, self.since, self.ask_at)

    def action_value(self, action, belief, h, tested, changed, rolled_back, asked, original_tested, repairs_left):
        c = self._count(repairs_left)
        if action == "debug":
            if not tested or c <= 0:
                raise ValueError("Repair requires current visible feedback and a remaining repair call")
            return -self.priors.debug_cost + self.search(
                self.repair_step(belief, asked, c.since, c.ask_at), h - 1, False, True, rolled_back, asked,
                original_tested, Count(c - 1, c.since + 1, c.ask_at))
        if action == "ask":
            return -self.priors.human_cost + self.search(belief, h - 1, tested, changed, rolled_back, True,
                                                         original_tested, Count(c, c.since, c.since))
        if action == "test" and self._repaired is not self._base:
            return self._with_test_priors(changed, lambda: super(AskRateController, self).action_value(
                action, belief, h, tested, changed, rolled_back, asked, original_tested, c))
        return super().action_value(action, belief, h, tested, changed, rolled_back, asked, original_tested, c)

    def one_step(self, belief, remaining, tested, changed, rolled_back, asked, repairs_left):
        return self._with_test_priors(changed, lambda: super(AskRateController, self).one_step(
            belief, remaining, tested, changed, rolled_back, asked, repairs_left))

    def terminal_choices(self, belief, remaining, changed, rolled_back, asked, tested, repairs_left):
        c = self._count(repairs_left)
        choices = super().terminal_choices(belief, remaining, changed, rolled_back, asked, tested, c)
        repaired = self.stop_value(self.repair_step(belief, asked, c.since, c.ask_at)) - self.priors.debug_cost
        return [(repaired, a) if a == "debug" else (v, a) for v, a in choices]

    def choose(self, belief, remaining, tested, changed, rolled_back, asked, original_tested, feedback, history):
        self.since, self.ask_at = counts(history)
        return super().choose(belief, remaining, tested, changed, rolled_back, asked, original_tested, feedback, history)

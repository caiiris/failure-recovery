"""Repair success that depends on the attempt number, for Tara's controllers, as a wrapper (E3c).

src/ and the other adapters are unchanged; this file only subclasses repro.adapters.costs.

Tara's model has one `repair_success` for every repair. Measured rates fall with each failed
repair (A4, LCB medium, Qwen2.5-Coder-32B: 15.8% / 5.2% / 1.3% pre-release, 4.3% / 1.1% / 0.6%
post-release; with the strict label, public and all hidden tests, the first pre-release rate is
13.9%), so a constant rate overvalues the second and third repair. Here

    p_k = P(k-th repair makes the code correct | the code is wrong and k-1 repairs have failed)

and the planner's repair step uses p_k for the repair it is about to make. The number of failed
repairs is observed, so this stays a finite-horizon planning problem with one more counter in
the state; everything else (belief over original/current, test update, rollback, ask, costs,
give-up) is hers and repro.adapters.costs'.

  repair_rates      (p_1, p_2, ...); a repair past the end of the tuple uses the last rate.
  two_type_rates    the same tuple from a two-type fit (share of failures that are fixable, fix
                    rate per repair; repro/analysis/repair_fixability.py). On repair-only paths
                    the two-type model is an attempt-indexed model with these rates.

Assumptions, each a choice rather than a measurement:
  - k counts repair calls since the last fresh solution, including a repair that returned the
    same code and repairs made before a rollback (the rates are per first attempt).
  - RESAMPLE resets k (`resample_resets=True`): a fresh solution starts again at p_1. With
    False, k counts every model call after the first generation. Neither is measured: A4's rates
    are for repairs of a first attempt, not of a second fresh draw after a failure.
  - After ASK, the repair rate is her hint mixture (helpful_repair / misleading_repair), as in her
    model; the attempt number does not change it.
  - preserve_correct (repairing correct code) does not depend on k.

With a constant tuple (p, p, p) every decision and every belief equals the wrapped controller's
with repair_success = p (repro/tests/test_attempt_rates.py).
"""
from __future__ import annotations

import math
from dataclasses import replace

from repro.adapters import SRC  # noqa: F401  (puts src/ on sys.path)
from repro.adapters import costs
from repro.adapters import resample as rs
from repro.adapters.resample import RESAMPLE_POLICIES, resample_belief

from real_policies import repair_belief  # noqa: E402


def two_type_rates(share_fixable: float, fix_rate: float, n: int = 3) -> tuple[float, ...]:
    """p_k for k = 1..n when a share of failed attempts is fixable, each repair fixes a fixable
    one with probability fix_rate, and the rest are never fixed:
    p_k = share * fix_rate * (1 - fix_rate)^(k-1) / (1 - share + share * (1 - fix_rate)^(k-1))."""
    if not 0 < share_fixable < 1 or not 0 < fix_rate < 1:
        raise ValueError("share_fixable and fix_rate must lie strictly between zero and one")
    still = [share_fixable * (1 - fix_rate) ** k for k in range(n)]  # fixable and not yet fixed
    return tuple(s * fix_rate / (1 - share_fixable + s) for s in still)


class Calls(int):
    """Model calls left (an int, so her comparisons and the adapters' work unchanged) that also
    carries `since`: repairs already made since the last fresh solution. It is the planner's
    repairs_left argument, so the search and its cache tell states with different `since` apart."""

    def __new__(cls, left, since=0):
        obj = super().__new__(cls, left)
        obj.since = since
        return obj

    def __eq__(self, other):
        if not isinstance(other, int):
            return NotImplemented
        return int(self) == int(other) and self.since == getattr(other, "since", 0)

    def __ne__(self, other):
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    def __hash__(self):
        return hash((int(self), self.since)) if self.since else hash(int(self))

    def __repr__(self):
        return f"Calls({int(self)}, since={self.since})"


class AttemptRates:
    """Mixin for repro.adapters.costs' controllers. `choose` reads the repair count from the
    history; the planner then carries it forward in Calls. `choose` keeps that count on the
    controller while it runs, so use one controller per thread (run.py makes one per episode)."""

    def __init__(self, *args, repair_rates, resample_resets=True, **kwargs):
        super().__init__(*args, **kwargs)
        rates = tuple(float(r) for r in repair_rates)
        if not rates or any(not math.isfinite(r) or not 0 < r < 1 for r in rates):
            raise ValueError("repair_rates must be a non-empty sequence of rates strictly between zero and one")
        self.repair_rates = rates
        self.resample_resets = resample_resets
        self.since = 0  # repairs since the last fresh solution, set by choose()
        self._priors_at = [replace(self.priors, repair_success=r) for r in rates]

    def repair_rate(self, since: int) -> float:
        return self.repair_rates[min(since, len(self.repair_rates) - 1)]

    def repair_step(self, belief, asked, since):
        """Her repair_belief with p_(since+1) in place of repair_success."""
        return repair_belief(belief, self._priors_at[min(since, len(self.repair_rates) - 1)], asked)

    def repair_update(self, belief, asked, history):
        """The runner's belief update after a repair (repro.adapters.resample.run_trajectory calls
        this when the controller has it); `history` is the events before that repair."""
        return self.repair_step(belief, asked, self.count_since(history))

    def count_since(self, history) -> int:
        since = 0
        for e in reversed(history):
            if e["action"] == "resample":
                if self.resample_resets:
                    break
                since += 1
            since += e["action"] == "debug"
        return since

    def _calls(self, repairs_left) -> Calls:
        return repairs_left if isinstance(repairs_left, Calls) else Calls(repairs_left, self.since)

    def action_value(self, action, belief, h, tested, changed, rolled_back, asked,
                     original_tested, repairs_left):
        calls = self._calls(repairs_left)
        if action == "debug":
            if not tested or calls <= 0:
                raise ValueError("Repair requires current visible feedback and a remaining repair call")
            return -self.priors.debug_cost + self.search(
                self.repair_step(belief, asked, calls.since), h - 1, False, True, rolled_back, asked,
                original_tested, Calls(calls - 1, calls.since + 1))
        if action == "resample":
            if calls <= 0:
                raise ValueError("Resample requires a remaining model call")
            return -self.resample_cost + self.search(
                resample_belief(belief, self.resample_success), h - 1, False, True, rolled_back, asked,
                original_tested, Calls(calls - 1, 0 if self.resample_resets else calls.since + 1))
        return super().action_value(action, belief, h, tested, changed, rolled_back, asked,
                                    original_tested, calls)

    def terminal_choices(self, belief, remaining, changed, rolled_back, asked, tested, repairs_left):
        calls = self._calls(repairs_left)
        choices = super().terminal_choices(belief, remaining, changed, rolled_back, asked, tested, calls)
        repaired = self.stop_value(self.repair_step(belief, asked, calls.since)) - self.priors.debug_cost
        return [(repaired, a) if a == "debug" else (v, a) for v, a in choices]

    def choose(self, belief, remaining, tested, changed, rolled_back, asked,
               original_tested, feedback, history):
        self.since = self.count_since(history)
        return super().choose(belief, remaining, tested, changed, rolled_back, asked,
                              original_tested, feedback, history)


class AttemptRateController(AttemptRates, costs.GiveUpController):
    """Her policies (fixed_*, one_step_voi, pomdp) with attempt-indexed repair rates."""


class AttemptRateResampleController(AttemptRates, costs.PaperResampleController):
    """repro.adapters.resample's policies with attempt-indexed repair rates."""


def make_controller(policy, priors, repair_rates, has_hints=False, resample_success=None, resample_cost=None,
                    break_ties=False, resample_resets=True):
    if policy in RESAMPLE_POLICIES:
        return AttemptRateResampleController(policy, priors, has_hints, resample_success, resample_cost, break_ties,
                                             repair_rates=repair_rates, resample_resets=resample_resets)
    return AttemptRateController(policy, priors, has_hints, break_ties,
                                 repair_rates=repair_rates, resample_resets=resample_resets)


def run_trajectory(problem, agent, sandbox, policy, priors, budget, seed, output, repair_rates=None,
                   initial_generation=None, initial_source=None, priors_metadata=None,
                   resample_success=None, resample_cost=None, resample_source=None,
                   break_ties=False, resample_resets=True, controller=None):
    """repro.adapters.costs.run_trajectory with attempt-indexed repair rates in the planner and,
    through the controller's repair_update, in the runner's belief update. Pass `controller`
    (from make_controller) to reuse one across episodes."""
    if controller is None:
        if repair_rates is None:
            raise ValueError("Pass repair_rates or a controller")
        controller = make_controller(policy, priors, repair_rates, bool(problem.get("human_hint")),
                                     resample_success, resample_cost, break_ties, resample_resets)
    if not isinstance(controller, AttemptRates):
        raise TypeError("controller must come from repro.adapters.attempt_rates.make_controller")
    trace = costs.run_trajectory(problem, agent, sandbox, policy, priors, budget, seed, output,
                                 initial_generation, initial_source, priors_metadata, resample_success,
                                 resample_cost, resample_source, controller=controller)
    trace["repair_rates"] = {"rates": list(controller.repair_rates), "resample_resets": controller.resample_resets,
                             "priors_repair_success_unused": priors.repair_success,
                             "adapter": "repro.adapters.attempt_rates"}
    rs.save_json(output / "trajectory.json", trace)
    return trace

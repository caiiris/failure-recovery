"""ASK baselines for Tara's controllers, as a wrapper; src/ is unchanged (E6).

E6's baselines (PROJECT_PLAN.md) are never ask, always ask and fixed escalation. Her code has
never ask (`fixed_retry`) and fixed escalation (`fixed_escalation`: ask after a failed repair).
This adds always ask:

  always_ask   test; submit on a public pass; on a visible failure ask once, then repair as
               fixed_retry (every repair gets the answer)

On tasks without hints, or when ASK is not allowed (`priors.allow_human` False), it is
fixed_retry. It runs through repro/adapters/realistic_user.run_trajectory, with either user.
"""
from __future__ import annotations

from repro.adapters import SRC  # noqa: F401  (puts src/ on sys.path)

from repro.adapters.costs import GiveUpController

from real_policies import Controller  # noqa: E402

ASK_POLICIES = ("always_ask",)


class AlwaysAskController(Controller):
    def __init__(self, priors, has_hints=False):
        super().__init__("fixed_retry", priors, has_hints)
        self.policy = "always_ask"

    def choose(self, belief, remaining, tested, changed, rolled_back, asked,
               original_tested, feedback, history):
        if remaining and tested and not feedback["passed"] and self.has_hints and not asked:
            return "ask"
        return super().choose(belief, remaining, tested, changed, rolled_back, asked,
                              original_tested, feedback, history)


class AlwaysAskGiveUp(GiveUpController):
    """always_ask on GiveUpController: ask once at the first visible failure, then fixed_retry's
    rule with its give-up gate (give up instead of submitting code without a visible pass)."""

    def __init__(self, priors, has_hints=False):
        super().__init__("fixed_retry", priors, has_hints)
        self.policy = "always_ask"

    def choose(self, belief, remaining, tested, changed, rolled_back, asked, original_tested, feedback, history):
        if remaining and tested and not feedback["passed"] and self.has_hints and not asked:
            return "ask"
        return super().choose(belief, remaining, tested, changed, rolled_back, asked, original_tested, feedback, history)


def make_controller(policy, priors, has_hints, ask_rates=None):
    """ask_rates (repro/adapters/ask_rates.load_ask_rates) is needed by, and only used by, the
    `*_rounds` policies: her planners with repair rates by round and since the ask. Priors that
    allow give-up (repro.adapters.costs.PaperPriors) give every policy the give-up action."""
    from repro.adapters.ask_rates import ROUND_POLICIES, make_round_controller

    give_up = bool(getattr(priors, "allow_give_up", False))
    if policy == "always_ask":
        return AlwaysAskGiveUp(priors, has_hints) if give_up else AlwaysAskController(priors, has_hints)
    if policy in ROUND_POLICIES:
        if ask_rates is None:
            raise ValueError(f"{policy} needs ask_rates")
        return make_round_controller(policy, priors, has_hints, ask_rates)
    return GiveUpController(policy, priors, has_hints) if give_up else Controller(policy, priors, has_hints)

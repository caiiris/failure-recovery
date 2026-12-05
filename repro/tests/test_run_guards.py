"""repro/adapters/run.py evaluate: ASK must not be reachable in the paper cost columns, where it
has no price. No model calls."""
import pytest

from repro.adapters import costs
from repro.adapters.run import cost_priors, paper_utility, planner_may_ask_unpriced, priors_class
from repro.tests.test_resample import PROBLEM, FakeAgent, FakeSandbox

HINTED = {**PROBLEM, "human_hint": "Multiply by two."}


def test_guard_fires_only_when_ask_is_reachable_in_a_paper_column():
    for column in ("fast", "slow"):
        on = priors_class(column)(**cost_priors(column))
        off = priors_class(column)(**cost_priors(column), allow_human=False)
        assert planner_may_ask_unpriced(column, True, on)
        assert not planner_may_ask_unpriced(column, False, on)
        assert not planner_may_ask_unpriced(column, True, off)
    assert not planner_may_ask_unpriced("tara", True, priors_class("tara")())


def test_what_the_guard_prevents(tmp_path):
    """With assumed priors in the fast column the planner asks (1.3 against a repair at 10),
    and the episode then cannot be scored."""
    p = costs.PaperPriors(**cost_priors("fast"))
    trace = costs.run_trajectory(HINTED, FakeAgent(), FakeSandbox(), "pomdp", p, 7, 1, tmp_path / "t",
                                 initial_generation={"code": "bad"}, break_ties=True)
    assert "ask" in [e["action"] for e in trace["events"]]
    with pytest.raises(ValueError, match="no price"):
        paper_utility(trace, False, "fast")

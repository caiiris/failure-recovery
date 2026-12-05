"""repro/adapters/costs.py: the give-up / paper-cost wrapper must decide exactly like
repro/patches/0001-cost-vector-and-give-up.patch applied to src/, without editing src/."""
import itertools
import json
import types

import pytest

from repro.adapters import costs
from repro.adapters import resample as rs
from repro.adapters.run import COST_COLUMNS, cost_priors, paper_utility
from repro.tests.test_cost_patch import KINDS, decisions, patched  # noqa: F401  (fixture)
from repro.tests.test_resample import PROBLEM, FakeAgent, FakeSandbox

import real_policies as original

WRAPPER = types.SimpleNamespace(Controller=costs.GiveUpController, Priors=costs.PaperPriors,
                                initial_belief=original.initial_belief, test_belief=original.test_belief)
SLOW = {"allow_human": False, "reward": 100.0, "verify_cost": 90.0, "test_cost": 2.0,
        "debug_cost": 10.0, "rollback_cost": 0.0, "allow_give_up": True}
FAST = {**SLOW, "verify_cost": 5.0, "test_cost": 1.0}


@pytest.mark.parametrize("config", [
    {"allow_human": False},
    {"allow_human": False, "test_cost": 2.0, "debug_cost": 4.5, "rollback_cost": 2.75, "reward": 100.0, "verify_cost": 50.0},
    SLOW, FAST,
    {**FAST, "repair_success": 0.05, "false_pass": 0.16},
    {**SLOW, "allow_give_up": False},
], ids=["defaults", "tara_x5", "slow", "fast", "fast_lcb_rates", "slow_no_give_up"])
def test_wrapper_decides_exactly_like_the_patch(patched, config):
    assert decisions(WRAPPER, config) == decisions(patched, config)


def test_wrapper_with_her_priors_is_her_controller():
    assert decisions(WRAPPER, {"allow_human": False}) == decisions(original, {"allow_human": False})


def test_paper_priors_validate():
    with pytest.raises(ValueError):
        costs.PaperPriors(reward=0.0)
    with pytest.raises(ValueError):
        costs.PaperPriors(verify_cost=-1.0)


def failed_twice(priors):
    b = original.test_belief(original.initial_belief(priors), False, priors)
    return original.test_belief(original.repair_belief(b, priors, False), False, priors)


def test_free_rollback_ties_with_repair_and_break_ties_repairs():
    p = costs.PaperPriors(**{**FAST, "initial_correct": 0.3, "repair_success": 0.18, "max_repairs": 2})
    history = [{"action": "test"}, {"action": "debug"}, {"action": "test"}]
    args = (failed_twice(p), 4, True, True, False, False, True, {"passed": False}, history)
    plain = costs.GiveUpController("pomdp", p)
    values = {a: plain.action_value(a, args[0], 4, True, True, False, False, True, 1) for a in ("debug", "rollback")}
    assert values["debug"] == pytest.approx(values["rollback"])
    assert plain.choose(*args) == "rollback"
    assert costs.GiveUpController("pomdp", p, break_ties=True).choose(*args) == "debug"
    assert costs.GiveUpController("one_step_voi", p, break_ties=True).choose(*args) in ("debug", "give_up")


def test_break_ties_changes_no_value():
    p = costs.PaperPriors(**{**FAST, "initial_correct": 0.3})
    a, b = costs.GiveUpController("pomdp", p), costs.GiveUpController("pomdp", p, break_ties=True)
    for kind_args in itertools.product(range(1, 5), (False, True)):
        h, tested = kind_args
        belief = original.initial_belief(p)
        assert a.search(belief, h, tested, False, False, False, tested, 3) == b.search(belief, h, tested, False, False, False, tested, 3)


def test_resample_controller_with_her_priors_is_unchanged():
    p = original.Priors(initial_correct=0.2, repair_success=0.05, allow_human=False)
    failed = original.test_belief(original.initial_belief(p), False, p)
    for policy in rs.RESAMPLE_POLICIES:
        for calls, remaining in itertools.product(range(4), range(6)):
            history = [{"action": "debug"}] * calls
            mine = costs.PaperResampleController(policy, costs.PaperPriors(**{f: getattr(p, f) for f in p.__dataclass_fields__}), resample_success=0.1)
            theirs = rs.ResampleController(policy, p, resample_success=0.1)
            state = (failed, remaining, True, calls > 0, False, False, True, {"passed": False}, history)
            assert mine.choose(*state) == theirs.choose(*state)


def test_schedules_give_up_when_calls_are_spent():
    p = costs.PaperPriors(**{**SLOW, "initial_correct": 0.2, "max_repairs": 1})
    c = costs.PaperResampleController("fixed_resample", p, resample_success=0.05)
    failed = original.test_belief(original.initial_belief(p), False, p)
    assert c.choose(failed, 5, True, True, False, False, True, {"passed": False}, [{"action": "resample"}]) == "give_up"


def test_run_trajectory_gives_up_and_scores_no_submission(tmp_path):
    p = costs.PaperPriors(**{**cost_priors("slow"), "initial_correct": 0.1, "repair_success": 0.05,
                             "false_pass": 0.16, "allow_human": False})
    agent = FakeAgent()
    trace = costs.run_trajectory(PROBLEM, agent, FakeSandbox(), "fixed_retry", p, 7, 1, tmp_path / "t",
                                 initial_generation={"code": "bad"})
    assert trace["gave_up"] is True and trace["events"][-1]["action"] == "give_up"
    u = paper_utility(trace, False, "slow")
    assert u["submitted"] is False and u["utility"] == -sum(
        {"test": COST_COLUMNS["slow"]["test"], "debug": COST_COLUMNS["slow"]["model_call"]}[e["action"]]
        for e in trace["events"] if e.get("status") == "completed")
    saved = json.loads((tmp_path / "t/trajectory.json").read_text())
    assert saved["gave_up"] is True


def test_run_trajectory_without_give_up_matches_hers(tmp_path):
    from repro.tests.test_resample import strip
    from run_real import run_trajectory as hers
    p = original.Priors(initial_correct=0.3, repair_success=0.4, allow_human=False, max_repairs=2)
    ours = costs.run_trajectory(PROBLEM, FakeAgent(), FakeSandbox(), "pomdp", costs.PaperPriors(
        **{f: getattr(p, f) for f in p.__dataclass_fields__}), 7, 3, tmp_path / "a", initial_generation={"code": "bad"})
    theirs = hers(PROBLEM, FakeAgent(), FakeSandbox(), "pomdp", p, 7, 3, tmp_path / "b",
                  initial_generation={"code": "bad"})
    assert [e["action"] for e in ours["events"]] == [e["action"] for e in theirs["events"]]
    assert "gave_up" not in ours
    assert strip(ours)["versions"] == strip(theirs)["versions"]


@pytest.mark.parametrize("policy", ["fixed_retry", "fixed_rollback", "restart_cutoff1", "fixed_resample"])
def test_fixed_policies_keep_their_gate_when_the_actions_run_out(policy):
    p = costs.PaperPriors(**{**SLOW, "initial_correct": 0.3, "repair_success": 0.05})
    c = costs.make_controller(policy, p, resample_success=0.05)
    low = original.test_belief(original.initial_belief(p), False, p)
    history = [{"action": "test"}, {"action": "debug"}] * 3 + [{"action": "test"}]
    for remaining in (0, 1):  # rolled back already, so fixed_rollback has no rollback left
        assert c.choose(low, remaining, True, True, True, False, True, {"passed": True}, history) == "submit"
        assert c.choose(low, remaining, True, True, True, False, True, {"passed": False}, history) == "give_up"
    assert c.choose(low, 0, False, True, True, False, True, None, history) == "submit"  # untested: her rule

from repro.analysis import e6_give_up as g

from real_policies import Priors

PRIORS = dict(initial_correct=0.557, repair_success=0.178, preserve_correct=0.95, false_pass=0.281, true_pass=1.0,
              helpful_repair=0.354, misleading_repair=0.354, human_reliability=0.75, test_cost=0.4, debug_cost=0.9,
              rollback_cost=0.55, human_cost=1.4, allow_human=True, max_repairs=3)
RATES = {"plain": (0.178, 0.056, 0.024), "ask_first": 0.334, "ask_later": 0.052, "false_pass_repaired": 0.068}


def episode(policy, events, codes, utility, correct=False):
    return {"policy": policy, "events": events, "versions": [{"code": c} for c in codes], "utility": utility,
            "correct": correct, "ask_price": 7.0}


def walk(policy, ep, human_cost=1.4):
    priors = {**PRIORS, "human_cost": human_cost}
    as_run, with_give_up = g.controllers(policy, priors, RATES)
    return g.walk(ep, as_run, with_give_up, Priors(**priors))


def test_fixed_policy_gives_up_instead_of_submitting_a_visible_failure():
    events = [{"action": "test", "passed": False}] + [x for i in range(3) for x in (
        {"action": "debug"}, {"action": "test", "passed": False})][:6] + [{"action": "submit"}]
    ep = episode("fixed_retry", events, ["a", "b", "c", "d"], utility=-50 - 4 * 2 - 3 * 4.5)
    r = walk("fixed_retry", ep)
    assert r["status"] == "gave_up" and r["utility"] == -(4 * 2 + 3 * 4.5) and r["step"] == 7


def test_fixed_policy_on_a_pass_is_unchanged():
    ep = episode("fixed_escalation", [{"action": "test", "passed": True}, {"action": "submit"}], ["a"], 48.0, True)
    assert walk("fixed_escalation", ep) == {"status": "same", "utility": 48.0, "correct": True}


def test_planner_with_give_up_quits_at_the_first_visible_failure_unless_the_human_is_cheapest():
    events = [{"action": "test", "passed": False}, {"action": "ask"}, {"action": "debug"},
              {"action": "test", "passed": True}, {"action": "debug"}, {"action": "test", "passed": True},
              {"action": "submit"}]
    ep = episode("pomdp", events, ["a", "b", "c"], utility=0.0)
    r = walk("pomdp", ep, human_cost=2.2)
    assert r["status"] == "gave_up" and r["step"] == 1 and r["utility"] == -2.0
    assert walk("pomdp", ep, human_cost=1.4)["status"] == "same"


def test_a_recorded_action_her_controller_would_not_take_is_a_mismatch():
    r = walk("pomdp", episode("pomdp", [{"action": "submit"}], ["a"], utility=0.0))
    assert r["status"] == "mismatch" and r["as_run"] == "test"

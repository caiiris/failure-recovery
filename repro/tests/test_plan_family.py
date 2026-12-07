from pathlib import Path

from repro.analysis import plan_family as pf
from repro.rl.e1_env import E1Spec, controller_chooser, simulate

FIT = Path(__file__).resolve().parents[2] / "repro/experiments/2026-12-05_R5_e1_full_32b/fit_hec/fold_0.json"
RETRY = pf.Plan(("test", "debug", "test", "debug", "test", "debug", "test"), "give_up")


def test_plans_are_distinct_and_counted():
    names = [p.name for p in pf.plans()]
    assert len(names) == len(set(names)) == 1587
    assert len(pf.plans(rollback=False)) == 405
    assert len([p for p in pf.plans() if "resample" not in p.word and "rollback" not in p.word]) == 30


def test_dominated_endings_are_left_out():
    for p in pf.plans():
        last = p.word[-1] if p.word else None
        assert not (p.end == "give_up" and last not in (None, "test"))
        assert not (p.end == "submit" and last in ("test", "ask"))


def test_position_skips_a_test_of_code_already_tested():
    plan = pf.Plan(("test", "debug", "test", "debug", "test"), "give_up")
    # the first repair came back unchanged, so its test was skipped
    assert plan.position([{"action": "test"}, {"action": "debug"}, {"action": "debug"}]) == 4
    assert plan.next_action([{"action": "test"}, {"action": "debug"}], 5, True, {"passed": False}, False,
                            True, False, 2) == "debug"


def test_a_plan_has_the_value_of_the_rule_it_spells():
    spec = E1Spec.from_fit(FIT, 25.0, 1.0)
    rule = pf.exact_value(spec, controller_chooser(spec, "fixed_retry"))
    assert abs(rule - pf.exact_value(spec, pf.plan_chooser(spec, RETRY))) < 1e-9


def test_exact_value_agrees_with_simulation():
    spec = E1Spec.from_fit(FIT, 25.0, 1.0)
    sim = simulate(spec, pf.plan_chooser(spec, RETRY), 4000, 11)
    assert abs(sim["utility"] - pf.exact_value(spec, pf.plan_chooser(spec, RETRY))) < 3 * sim["ci95"]


def test_the_pomdp_is_the_best_plan_at_r5s_rates():
    spec = E1Spec.from_fit(FIT, 25.0, 1.0)
    best = max(pf.exact_value(spec, pf.plan_chooser(spec, p)) for p in pf.PLANS)
    assert abs(pf.exact_value(spec, controller_chooser(spec, "pomdp")) - best) < 1e-6

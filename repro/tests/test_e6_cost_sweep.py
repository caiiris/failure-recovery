"""E6 cost sweep (repro/analysis/e6_cost_sweep.py) against Tara's controller."""
from repro.analysis import e6_cost_sweep as es

RATES = {"initial_correct": 0.56, "true_pass": 1.0, "false_pass": 0.28, "repair_success": 0.18}


def test_useless_answer_is_never_worth_asking_for():
    out = es.cell(RATES, 0.18, 0.5, 3)
    assert abs(out["ask_option_worth"]) < 1e-9
    assert "ask" not in out["pomdp"].values() and "ask" not in out["one_step_voi"].values()


def test_one_repair_threshold_matches_the_formula():
    # with one repair, asking after a visible failure pays iff c_human < 20 * (p_ask - repair_success)
    for c, expected in ((3.4, "ask"), (3.8, "debug")):
        out = es.cell(RATES, 0.36, c, 1)
        assert out["pomdp"]["after_visible_failure"] == expected
        assert out["one_step_voi"]["after_visible_failure"] == expected


def test_controller_tests_before_it_asks():
    assert es.cell(RATES, 0.36, 1.3, 3)["pomdp"]["start"] == "test"

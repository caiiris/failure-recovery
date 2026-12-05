"""repro/analysis/replay.py on a hand-made recording: chains are read in order, fresh draws are the
problem's other first attempts, off-recording requests are counted, rates are counted as in
Tara's fitter. No model calls, no grading."""
import pytest

from repro.adapters import costs
from repro.analysis import replay as rp


def v(code, public, correct):
    return {"code": code, "public": public, "correct": correct}


def recording():
    return {
        "A": {"difficulty": "medium", "attempts": [
            {"key": "A_p0", "first": v("a0", False, False),
             "chains": {0: [v("a0r1", False, False), v("a0r2", True, True)]}},
            {"key": "A_p1", "first": v("a1", True, True), "chains": {}},
            {"key": "A_p2", "first": v("a2", True, False), "chains": {}}]},
        "B": {"difficulty": "hard", "attempts": [
            {"key": "B_p0", "first": v("b0", False, False), "chains": {0: [v("b0r1", False, False)] * 1}},
            {"key": "B_p1", "first": v("b1", False, False), "chains": {}},
            {"key": "B_p2", "first": v("b2", False, False), "chains": {0: []}}]},
    }


def episode(policy, problem="A", start=0, column="tara", **rates):
    rates = {"initial_correct": 0.3, "false_pass": 0.2, "repair_success": 0.3, "resample_success": 0.3, **rates}
    priors = rp.priors_for(rates, column)
    controller = costs.make_controller(policy, priors, False, rates["resample_success"], None,
                                       rp.default_break_ties(column))
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp, rp.no_trace_files():
        return rp.replay_episode(recording()[problem], start, 0, policy, controller, priors, column, Path(tmp))


def test_fixed_retry_reads_down_the_chain():
    e = episode("fixed_retry")
    assert e["correct"] and e["calls"] == 2 and e["tests"] == 3 and e["off_chain"] == 0
    assert e["utility"] == 100 - 50 - 3 * 2 - 2 * 4.5


def test_fixed_resample_draws_the_other_first_attempts_in_order():
    e = episode("fixed_resample")
    assert e["correct"] and e["resamples"] == 1 and e["calls"] == 1


def test_missing_chain_returns_the_same_code_and_is_counted():
    e = episode("fixed_retry", problem="B", start=2)
    assert not e["correct"] and e["calls"] == 3 and e["off_chain"] == 3
    assert set(e["off_chain_reasons"]) == {"no_recorded_repair"}


def test_agent_off_chain_reasons():
    agent = rp.ReplayAgent(recording()["A"], 2, 0)
    assert agent.repair_solution(None, "a2", {})["code"] == "a2"
    assert agent.off_chain == ["repair_of_passing_code"]
    agent = rp.ReplayAgent(recording()["A"], 0, 0)
    assert agent.repair_solution(None, "a0", {})["code"] == "a0r1"
    assert agent.repair_solution(None, "a0", {})["code"] == "a0"
    assert agent.off_chain == ["repair_after_rollback"]
    for _ in range(2):
        agent.generate_solution(None)
    assert agent.generate_solution(None)["code"] == "a2" and agent.off_chain[-1] == "no_fresh_draw_left"


def test_give_up_in_the_slow_column():
    e = episode("pomdp", problem="B", start=1, column="slow", repair_success=0.02, initial_correct=0.1)
    assert e["gave_up"] and not e["correct"] and e["utility"] == 0.0 and e["tests"] == 0
    e = episode("pomdp", problem="B", start=1, column="fast", repair_success=0.02, initial_correct=0.3)
    assert e["gave_up"] and e["tests"] == 1 and e["utility"] == -1.0


def test_fit_rates_counts_like_her_fitter():
    r = rp.fit_rates(recording(), ["A", "B"])
    assert r["initial_correct"] == pytest.approx((1 + 1) / (6 + 2))
    # wrong versions: a0, a0r1, a2, b0, b0r1, b1, b2 -> 1 public pass (a2)
    assert r["false_pass"] == pytest.approx((1 + 1) / (7 + 2))
    # repairs of wrong code: a0->a0r1 (no), a0r1->a0r2 (yes), b0->b0r1 (no)
    assert r["repair_success"] == pytest.approx((1 + 1) / (3 + 2))
    # failed first attempts: a0 (others 1/2 correct), b0, b1, b2 (0)
    assert r["resample_success"] == pytest.approx((0.5 + 1) / (4 + 2))


def test_baselines():
    a = recording()["A"]
    assert rp.baseline_episode(a, 1, "submit_untested", "fast")["utility"] == 95
    assert rp.baseline_episode(a, 0, "test_only", "slow")["utility"] == -2 and \
        rp.baseline_episode(a, 0, "test_only", "slow")["gave_up"]
    assert rp.baseline_episode(a, 0, "test_only", "tara")["utility"] == -50 - 2


def test_replay_and_summary_end_to_end():
    rec = recording()
    result = rp.replay(rec, columns=("tara", "fast"), policies=("fixed_retry", "pomdp", "pomdp_resample"), folds=2)
    s = rp.summarize(result, rec)
    col = s["all"]["columns"]["fast"]
    assert {"fixed_retry", "pomdp", "pomdp_resample", "submit_untested", "test_only"} <= set(col)
    assert "pomdp - fixed_retry" in col["utility_differences"]
    assert len(result["episodes"][("fast", "pomdp")]["A"]) == 3
    assert "fold 0" in rp.text_report(s, result["fits"], {"problems": 2})

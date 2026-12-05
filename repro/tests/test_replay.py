"""repro/analysis/replay.py on a hand-made recording: chains are read in order, fresh draws are the
problem's other first attempts, off-recording requests are counted, rates are counted as in
Tara's fitter. No model calls, no grading."""
import pytest

from repro.adapters import attempt_rates as ar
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


def limited_episode(policy, problem="B", start=0, column="tara", max_repairs=3, **rates):
    rates = {"initial_correct": 0.3, "false_pass": 0.2, "repair_success": 0.3, "resample_success": 0.3,
             "repair_by_round": [0.3, 0.1, 0.05], "repair_two_type": [0.3, 0.1, 0.05], **rates}
    priors = rp.priors_for(rates, column, max_repairs)
    p = recording()[problem]
    controller = rp.episode_controllers(policy, priors, rates, column)(len(p["attempts"]) - 1)
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp, rp.no_trace_files():
        return rp.replay_episode(p, start, 0, policy, controller, priors, column, Path(tmp))


def test_fixed_resample_stops_when_the_fresh_draws_are_used_up():
    """B has 2 other first attempts, both wrong: two resamples, then stop instead of a charged no-op."""
    e = limited_episode("fixed_resample")
    assert e["resamples"] == 2 and e["calls"] == 2 and e["off_chain"] == 0
    assert e["utility"] == -50 - 3 * 2 - 2 * 4.5


def test_restart_schedule_repairs_with_the_calls_left_after_the_fresh_draws():
    e = limited_episode("restart_cutoff1", max_repairs=4)
    assert e["resamples"] == 2 and e["calls"] <= 4
    assert "no_fresh_draw_left" not in e["off_chain_reasons"]


def test_planner_with_resample_never_asks_for_a_missing_fresh_draw():
    for column in ("tara", "fast"):
        for start in range(3):
            e = limited_episode("pomdp_resample", start=start, column=column, resample_success=0.6,
                                repair_success=0.01, repair_by_round=[0.01])
            assert "no_fresh_draw_left" not in e["off_chain_reasons"] and e["resamples"] <= 2


def test_fit_rates_by_round():
    r = rp.fit_rates(recording(), ["A", "B"])
    # round 1: a0->a0r1 (no), b0->b0r1 (no); round 2: a0r1->a0r2 (yes); round 3: none
    assert r["repair_by_round"] == pytest.approx([1 / 4, 2 / 3, 1 / 2])
    assert r["counts"]["repairs_by_round"] == [2, 1, 0]


def test_by_attempt_policies_use_the_per_round_rates():
    rates = {"initial_correct": 0.3, "false_pass": 0.2, "repair_success": 0.3, "resample_success": 0.3,
             "repair_by_round": [0.4, 0.02, 0.02]}
    c = rp.make_controller("pomdp_by_attempt", rp.priors_for(rates, "tara"), rates, "tara")
    assert c.repair_rates == (0.4, 0.02, 0.02) and c.kind == "pomdp"
    flat = limited_episode("pomdp", problem="A", repair_success=0.4)
    falling = limited_episode("pomdp_by_attempt", problem="A", repair_success=0.4, repair_by_round=[0.4, 0.02, 0.02])
    assert flat["calls"] > falling["calls"]


def test_two_type_fit_recovers_the_parameters_of_a_simulated_recording():
    import random
    rng = random.Random(3)
    rec = {}
    for i in range(400):
        fixable = rng.random() < 0.3
        chains = {}
        for s in range(2):
            chain = []
            for _ in range(3):
                ok = fixable and rng.random() < 0.6
                chain.append(v(f"{i}_{s}_{len(chain)}", ok, ok))
                if ok:
                    break
            chains[s] = chain
        rec[str(i)] = {"difficulty": "medium", "attempts": [{"key": f"{i}_p0", "first": v(f"{i}", False, False),
                                                             "chains": chains}]}
    share, fix = rp.two_type_fit(rec, sorted(rec))
    assert abs(share - 0.3) < 0.07 and abs(fix - 0.6) < 0.07


def test_fit_rates_reports_the_two_type_rates():
    r = rp.fit_rates(recording(), ["A", "B"])
    t = r["two_type"]
    assert r["repair_two_type"] == pytest.approx(list(ar.two_type_rates(t["share_fixable"], t["fix_rate"], 3)))


def test_best_baseline_is_chosen_on_the_training_problems_only():
    rec = recording()
    # A: test_only beats submit_untested in slow (a0 fails its test); B: every first attempt wrong.
    assert rp.best_baseline(rec, ["A"], "slow") == "test_only"
    assert rp.best_baseline(rec, ["B"], "tara") == "submit_untested"
    result = rp.replay(rec, columns=("slow",), policies=("pomdp",), folds=2)
    for f in result["fits"]:
        assert f["best_baseline"]["slow"] in rp.BASELINES
    s = rp.summarize(result, rec)
    assert "pomdp - best_baseline" in s["all"]["columns"]["slow"]["utility_differences"]


def test_two_type_policies_run():
    e = limited_episode("pomdp_two_type", problem="A", repair_two_type=[0.4, 0.1, 0.05])
    assert e["calls"] >= 0

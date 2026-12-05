import json
from pathlib import Path

from repro.analysis import repair_signals as sig
from repro.analysis import replay_hec as rh


def v(code, public, correct):
    return {"code": code, "visible_passed": public, "correct": correct}


def row(task, sample, first, repairs=None, category="1a"):
    return {"status": "ok", "task_id": task, "problem_id": task.split("#")[0], "category": category,
            "sample": sample, "first": first, "repairs": repairs or {}}


def write_rows(tmp_path: Path) -> Path:
    fixable = {"none": v("r", True, True), "ask_q": v("q", True, True), "ask": v("a", True, True),
               "fresh": v("f", False, False)}
    hopeless = {"none": v("r2", False, False), "ask_q": v("q2", False, False), "ask": v("a2", True, True),
                "fresh": v("f2", False, False)}
    rows = []
    for p in range(10):
        rows += [row(f"P{p}#1a", 0, v("bad", False, False), fixable if p % 2 else hopeless),
                 row(f"P{p}#1a", 1, v("ok", True, True)),
                 row(f"P{p}#1a", 2, v("wrong", True, False)),
                 row(f"P{p}#orig", 0, v("ok", True, True), category="original")]
    path = tmp_path / "trajectories.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return path


def test_recording_and_checks(tmp_path):
    rec = rh.load_recording(write_rows(tmp_path), "damaged")
    checks = rh.recording_checks(rec)
    assert checks["problems"] == 10 and checks["first_attempts"] == 30
    assert checks["visible_failures"] == checks["visible_failures_with_calls"] == 10
    assert checks["correct_without_visible_pass"] == 0
    assert len(rh.load_recording(write_rows(tmp_path), "original")) == 10


def test_agent_answers_one_recorded_call(tmp_path):
    a = rh.load_recording(write_rows(tmp_path), "damaged")["P1"]["attempts"][0]
    agent = rh.HecAgent(a, "ask_q")
    assert agent.repair_solution(None, "bad", {"simulated_human_hint": "x"})["code"] == "q"
    assert agent.repair_solution(None, "q", {})["code"] == "q"
    assert agent.off_chain == ["no_recorded_repair"]
    agent = rh.HecAgent(a, "ask_q")
    assert agent.repair_solution(None, "bad", {"simulated_human_hint": ""})["code"] == "r"
    agent = rh.HecAgent(a, "ask")
    assert agent.generate_solution(None)["code"] == "f"
    assert agent.generate_solution(None)["code"] == "f" and agent.off_chain == ["no_recorded_fresh_draw"]
    passing = rh.load_recording(write_rows(tmp_path), "damaged")["P1"]["attempts"][1]
    agent = rh.HecAgent(passing, "ask_q")
    assert agent.repair_solution(None, "ok", {})["code"] == "ok"
    assert agent.off_chain == ["repair_of_passing_code"]


def test_fit_rates_by_user(tmp_path):
    rec = rh.load_recording(write_rows(tmp_path), "damaged")
    f = rh.fit_rates(rec, sorted(rec), "ask")
    assert f["counts"]["visible_failures_with_calls"] == 10
    assert abs(f["repair_success"] - 6 / 12) < 1e-12 and abs(f["ask_success"] - 11 / 12) < 1e-12
    assert abs(rh.fit_rates(rec, sorted(rec), "ask_q")["ask_success"] - 6 / 12) < 1e-12


def test_replay_runs_and_prices_asks(tmp_path):
    rec = rh.load_recording(write_rows(tmp_path), "damaged")
    res = rh.replay(rec, "ask", columns=("fast",), c_humans=(0.0, 50.0), folds=2)
    s = rh.summarize(res, {"all": sorted(rec)})["all"]["columns"]["fast"]
    always0, always50 = s["always_ask@0"], s["always_ask@50"]
    assert always0["asks"]["est"] > 0 and always0["off_chain"]["est"] == 0
    assert abs((always0["utility"]["est"] - always50["utility"]["est"]) - 50 * always0["asks"]["est"]) < 1e-9
    assert s["test_only"]["gave_up"]["est"] > 0


def test_planner_threshold_is_where_repair_starts():
    rates = {"initial_correct": 0.5, "false_pass": 0.2}
    t = sig.threshold(rates, "fast", 1)
    assert t is not None and 0 < t < 1
    assert sig.repairs_after_failure(rates, "fast", t + 0.01, 1)
    assert not sig.repairs_after_failure(rates, "fast", t - 0.01, 1)
    assert sig.threshold(rates, "slow", 1) is None


def test_cluster_rate():
    r = sig.cluster_rate({"a": [1.0, 0.0], "b": [0.0]})
    assert abs(r["est"] - 1 / 3) < 1e-12 and r["n"] == 3 and r["problems"] == 2

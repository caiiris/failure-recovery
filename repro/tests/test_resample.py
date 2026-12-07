"""RESAMPLE wrapper (repro/adapters/resample.py): schedules, belief, planner choices, and
equality with Tara's run_trajectory when no resample is taken. No model calls."""
import pytest

from repro.adapters import SRC  # noqa: F401  (puts src/ on sys.path)
from repro.adapters import resample as rs
from repro.adapters.run import paper_utility
from real_policies import Priors
import run_real

PROBLEM = {"task_id": "t1", "split": "eval", "prompt": "Double x.", "visible_tests": ["assert f(1) == 2"]}


class FakeAgent:
    """Fresh solutions and repairs come from separate queues; 'good' code passes."""
    def __init__(self, fresh=(), repairs=()):
        self.fresh, self.repairs, self.calls = list(fresh), list(repairs), []

    def generate_solution(self, problem, seed=None):
        self.calls.append(("generate", seed))
        return {"code": self.fresh.pop(0) if self.fresh else f"bad_fresh{len(self.calls)}", "model": "fake"}

    def repair_solution(self, problem, code, visible_feedback, seed=None):
        self.calls.append(("repair", seed))
        return {"code": self.repairs.pop(0) if self.repairs else f"{code}+r{len(self.calls)}", "model": "fake"}


class FakeSandbox:
    def run(self, code, tests):
        return {"passed": code.startswith("good"), "feedback": "ok" if code.startswith("good") else "fail"}


def actions(trace):
    return [e["action"] for e in trace["events"][1:]]


def run(policy, tmp_path, agent, priors=Priors(), budget=7, **kw):
    return rs.run_trajectory(PROBLEM, agent, FakeSandbox(), policy, priors, budget, 238, tmp_path / policy,
                             initial_generation={"code": "bad0", "model": "fake"}, **kw)


def strip(trace):
    return {k: v for k, v in trace.items() if k not in ("policy", "resample")}


def test_luby_sequence():
    assert [rs.luby(i) for i in range(1, 16)] == [1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8]


def test_resample_belief_keeps_original_and_redraws_current():
    b = rs.resample_belief((0.5, 0.1, 0.1, 0.3), 0.2)
    assert sum(b) == pytest.approx(1)
    assert b[0] + b[1] == pytest.approx(0.6) and b[2] + b[3] == pytest.approx(0.4)
    assert b[1] / (b[0] + b[1]) == pytest.approx(0.2) and b[3] / (b[2] + b[3]) == pytest.approx(0.2)


def test_no_resample_equals_taras_fixed_retry(tmp_path):
    priors = Priors(max_repairs=2)
    ours = run("restart_cutoff2", tmp_path, FakeAgent(), priors)
    hers = run_real.run_trajectory(PROBLEM, FakeAgent(), FakeSandbox(), "fixed_retry", priors, 7, 238,
                                   tmp_path / "hers", initial_generation={"code": "bad0", "model": "fake"})
    assert "resample" not in actions(ours)
    assert strip(ours) == strip(hers)


def test_pomdp_resample_with_useless_resample_equals_taras_pomdp(tmp_path):
    priors = Priors(initial_correct=0.3, repair_success=0.4)
    ours = run("pomdp_resample", tmp_path, FakeAgent(), priors, resample_success=1e-6, resample_cost=1e6)
    hers = run_real.run_trajectory(PROBLEM, FakeAgent(), FakeSandbox(), "pomdp", priors, 7, 238,
                                   tmp_path / "hers", initial_generation={"code": "bad0", "model": "fake"})
    assert strip(ours) == strip(hers)


def test_fixed_resample_stops_on_pass_and_uses_fresh_seeds(tmp_path):
    agent = FakeAgent(fresh=["bad1", "good2"])
    trace = run("fixed_resample", tmp_path, agent)
    assert actions(trace) == ["test", "resample", "test", "resample", "test", "submit"]
    assert trace["versions"][-1]["code"] == "good2" and trace["versions"][-1]["resampled"]
    assert [c for c, _ in agent.calls] == ["generate", "generate"]
    assert all(s >= 238 + rs.RESAMPLE_SEED_OFFSET for _, s in agent.calls)


def test_resamples_share_the_repair_budget(tmp_path):
    trace = run("fixed_resample", tmp_path, FakeAgent(fresh=["b1", "b2", "b3", "b4"]), Priors(max_repairs=3), budget=20)
    assert actions(trace).count("resample") == 3 and actions(trace)[-1] == "submit"


def test_restart_cutoff1_alternates(tmp_path):
    trace = run("restart_cutoff1", tmp_path, FakeAgent(fresh=["b1", "b2"]), Priors(max_repairs=3), budget=20)
    assert actions(trace) == ["test", "debug", "test", "resample", "test", "debug", "test", "submit"]


def test_restart_luby_runs(tmp_path):
    trace = run("restart_luby", tmp_path, FakeAgent(fresh=["b1", "b2", "b3"]), Priors(max_repairs=5), budget=30)
    calls = [a for a in actions(trace) if a in rs.MODEL_CALLS]
    assert calls == ["debug", "resample", "debug", "resample", "debug"]


def test_planner_picks_resample_when_fresh_beats_repair():
    priors = Priors(initial_correct=0.3, repair_success=0.02, false_pass=0.05)
    failed = (1.0, 0.0, 0.0, 0.0)  # original and current known bad
    for kind in ("pomdp_resample", "one_step_voi_resample"):
        c = rs.ResampleController(kind, priors, resample_success=0.3)
        assert c.choose(failed, 5, True, False, False, False, True, {"passed": False}, []) == "resample"
        c = rs.ResampleController(kind, Priors(initial_correct=0.3, repair_success=0.6, false_pass=0.05),
                                  resample_success=0.02)
        assert c.choose(failed, 5, True, False, False, False, True, {"passed": False}, []) == "debug"


def test_planner_never_resamples_without_calls_left():
    c = rs.ResampleController("pomdp_resample", Priors(max_repairs=1), resample_success=0.9)
    history = [{"action": "debug"}]
    assert "resample" not in c.actions(5, True, True, False, False, 0)
    assert c.choose((1.0, 0, 0, 0), 5, True, True, False, False, True, {"passed": False}, history) != "resample"


def test_resample_repeating_a_tested_version_reuses_its_result(tmp_path):
    agent = FakeAgent(fresh=["bad1", "bad2", "bad1"])
    trace = run("fixed_resample", tmp_path, agent, Priors(max_repairs=3), budget=10)
    revisit = [e for e in trace["events"] if e.get("revisited_tested_version")]
    assert len(revisit) == 1
    assert actions(trace) == ["test", "resample", "test", "resample", "test", "resample", "submit"]


def test_resample_defaults_and_trace_record(tmp_path):
    priors = Priors(initial_correct=0.25, debug_cost=0.7)
    c = rs.ResampleController("restart_luby", priors)
    assert (c.resample_success, c.resample_cost) == (0.25, 0.7)
    trace = run("fixed_resample", tmp_path, FakeAgent(fresh=["good"]), priors,
                resample_success=0.03, resample_source="A2 post-release")
    assert trace["resample"]["success"] == 0.03 and trace["resample"]["success_source"] == "A2 post-release"


def test_unknown_policy_rejected():
    with pytest.raises(ValueError):
        rs.ResampleController("pomdp", Priors())


def test_paper_utility_prices_resample_as_a_model_call():
    trace = {"events": [{"action": "test", "status": "completed"}, {"action": "resample", "status": "completed"}]}
    u = paper_utility(trace, True, "tara")
    assert u["action_cost"] == pytest.approx(2.0 + 4.5)


class StubServerAgent(FakeAgent):
    """Stands in for LCBAgent / LocalQwenAgent in make_agent: same methods and attributes."""
    model, temperature, max_tokens = "stub", 0.7, 64


@pytest.mark.parametrize("dataset", ["fixtures", "lcb_post"])
def test_evaluate_runs_every_policy_on_each_runner(tmp_path, monkeypatch, dataset):
    import json, sys
    from repro.adapters import run as adapter
    if dataset == "lcb_post":
        from repro.paper_code.lcb_harness import CACHED_LCB
        files = ["test.jsonl"] + [f"test{i}.jsonl" for i in range(2, 7)]
        if not all((CACHED_LCB.parent / name).exists() for name in files):
            pytest.skip("needs the pinned LiveCodeBench snapshot; tests do not download it")
    tasks = tmp_path / "tasks"
    monkeypatch.setattr(sys, "argv", ["run", "prepare", "--dataset", dataset, "--out", str(tasks)])
    adapter.main()
    monkeypatch.setattr(adapter, "make_agent", lambda *a, **k: StubServerAgent())
    out = tmp_path / "eval"
    # This test is about RESAMPLE: on tasks with hints leave out the policy that always asks and
    # price asking out of the planners' reach (ASK is tested in test_realistic_user.py).
    policies = [p for p in rs.ALL_POLICIES if not (dataset == "fixtures" and p == "fixed_escalation")]
    monkeypatch.setattr(sys, "argv", ["run", "evaluate", "--tasks-dir", str(tasks), "--out", str(out), "--model", "stub",
                                      "--limit", "1", "--workers", "1", "--allow-assumed-priors", "--human-cost", "1000", "--ask-user", "hint",
                                      "--resample-success", "0.05", "--resample-source", "test",
                                      "--policies", *policies])
    adapter.main()
    run_dir = next(out.iterdir())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["status"] == "complete" and manifest["resample"]["success"] == 0.05
    for policy in policies:
        d = next(run_dir.glob(f"task000-rep0-{policy}"))
        assert json.loads((d / "trajectory.json").read_text())["status"] == "submitted"
        assert (d / "grading.json").exists() and (d / "utility.json").exists()

"""Realistic-user ASK wrapper (repro/adapters/realistic_user.py): identical to Tara's
run_trajectory without an ask; with an ask, Q9's question-and-answer protocol. No model calls."""
import pytest

from repro.adapters import SRC  # noqa: F401  (puts src/ on sys.path)
from repro.adapters import realistic_user as ru
from repro.adapters.humanevalcomm_tasks import HINT
from real_policies import Priors
import run_real

ORIGINAL = "def double(x):\n    \"\"\"Double x.\"\"\""
PROBLEM = {"task_id": "HumanEval/0#1p", "split": "eval", "prompt": "def double(x):\n    \"\"\"Change x.\"\"\"",
           "visible_tests": ["assert double(1) == 2"], "human_hint": HINT.format(original=ORIGINAL)}


class FakeAgent:
    """Coder: questions via complete(), repairs record the hint they were given."""
    def __init__(self, question="What should x become?"):
        self.question, self.calls, self.hints, self.asked = question, [], [], []

    def generate_solution(self, problem, seed=None):
        self.calls.append(("generate", seed))
        return {"code": "bad0", "model": "fake"}

    def repair_solution(self, problem, code, visible_feedback, seed=None):
        self.calls.append(("repair", seed))
        self.hints.append(visible_feedback["simulated_human_hint"])
        return {"code": f"{code}+r{len(self.calls)}", "model": "fake"}

    def complete(self, messages, seed=None, max_tokens=None):
        self.calls.append(("ask", seed))
        self.asked.append(messages[0]["content"])
        return {"raw_response": self.question}


class FakeUser:
    def __init__(self, reply="QUALITY=3 ANSWERS=```Return twice x.```"):
        self.reply, self.sent, self.model, self.temperature = reply, [], "fake-user", 1.0

    def complete(self, messages, seed=None, max_tokens=None):
        self.sent.append(messages[0]["content"])
        return {"raw_response": self.reply}


class FakeSandbox:
    def run(self, code, tests):
        return {"passed": code.startswith("good"), "feedback": "assert double(1) == 2 failed"}


def strip(trace):
    return {k: v for k, v in trace.items() if k not in ("human_kind", "ask_user")}


def run(policy, path, agent, user, priors):
    return ru.run_trajectory(PROBLEM, agent, FakeSandbox(), policy, priors, 7, 238, path, user,
                             initial_generation={"code": "bad0", "model": "fake"})


def test_without_an_ask_equals_taras_runner(tmp_path):
    priors = Priors(max_repairs=2)
    ours = run("fixed_retry", tmp_path / "ours", FakeAgent(), FakeUser(), priors)
    hers = run_real.run_trajectory(PROBLEM, FakeAgent(), FakeSandbox(), "fixed_retry", priors, 7, 238,
                                   tmp_path / "hers", initial_generation={"code": "bad0", "model": "fake"})
    assert "ask" not in [e["action"] for e in ours["events"]]
    assert strip(ours) == strip(hers)


def test_ask_uses_the_agents_questions_and_the_users_answers(tmp_path):
    agent, user = FakeAgent(), FakeUser()
    trace = run("fixed_escalation", tmp_path / "t", agent, user, Priors(max_repairs=3))
    acts = [e["action"] for e in trace["events"][1:]]
    assert acts[:5] == ["test", "debug", "test", "ask", "debug"]
    ask = next(e for e in trace["events"] if e.get("action") == "ask")
    # the agent asks from what it sees: damaged description, current code, its visible feedback
    assert "Change x." in agent.asked[0] and "Double x." not in agent.asked[0]
    assert "bad0+r" in agent.asked[0] and "assert double(1) == 2 failed" in agent.asked[0]
    # the user sees the questions and the original description
    assert "Double x." in user.sent[0] and "What should x become?" in user.sent[0]
    hint = ask["observation"]["hint"]
    assert "What should x become?" in hint and "Return twice x." in hint and "Double x." not in hint
    # the first repair had no hint; every repair after the ask gets the same hint
    assert agent.hints[0] == "" and agent.hints[1:] and all(h == hint for h in agent.hints[1:])
    assert ask["cost_units"] == Priors().human_cost and ask["user_call"]["raw_response"] == user.reply
    assert "simulated_hint_draw_for_analysis_only" not in trace
    assert trace["human_kind"] == ru.HUMAN_KIND and trace["ask_user"]["user_model"] == "fake-user"


def test_ask_seeds_stay_apart_from_repair_seeds(tmp_path):
    agent = FakeAgent()
    run("fixed_escalation", tmp_path / "t", agent, FakeUser(), Priors(max_repairs=3))
    ask_seeds = [s for kind, s in agent.calls if kind == "ask"]
    repair_seeds = [s for kind, s in agent.calls if kind == "repair"]
    assert ask_seeds and min(ask_seeds) >= 238 + ru.ASK_SEED_OFFSET and max(repair_seeds) < 238 + 100


def test_needs_a_user(tmp_path):
    with pytest.raises(ValueError):
        ru.run_trajectory(PROBLEM, FakeAgent(), FakeSandbox(), "pomdp", Priors(), 7, 238, tmp_path / "t", None)


def test_user_knows_the_plain_hint_outside_humanevalcomm():
    assert ru.user_knowledge("Count runs, not totals.") == "Count runs, not totals."
    assert ru.user_knowledge(PROBLEM["human_hint"]) == ORIGINAL


class StubServerAgent(FakeAgent):
    model, temperature, max_tokens = "stub", 0.7, 64


def test_evaluate_with_the_realistic_user(tmp_path, monkeypatch):
    import json, sys
    from repro.adapters import run as adapter
    tasks = tmp_path / "tasks"
    monkeypatch.setattr(sys, "argv", ["run", "prepare", "--dataset", "fixtures", "--out", str(tasks)])
    adapter.main()
    monkeypatch.setattr(adapter, "make_agent", lambda *a, **k: StubServerAgent())
    monkeypatch.setattr(adapter, "make_user", lambda *a, **k: FakeUser())
    out = tmp_path / "eval"
    monkeypatch.setattr(sys, "argv", ["run", "evaluate", "--tasks-dir", str(tasks), "--out", str(out), "--model", "stub",
                                      "--limit", "1", "--workers", "1", "--allow-assumed-priors",
                                      "--ask-user", "realistic", "--ask-success", "0.354", "--ask-success-source", "test",
                                      "--human-cost", "0.5", "--policies", "fixed_escalation", "pomdp"])
    adapter.main()
    run_dir = next(out.iterdir())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    # human cost 0.5 (x5 = 2.5 paper units) plus the agent's question call (one model call, 4.5)
    assert manifest["ask"] == {"user": "realistic", "success": 0.354, "success_source": "test",
                               "price_paper_units": 7.0, "planning_cost": pytest.approx(1.4),
                               "question_call_included": True}
    assert manifest["priors"]["human_cost"] == pytest.approx(1.4)
    assert manifest["priors"]["helpful_repair"] == manifest["priors"]["misleading_repair"] == 0.354
    trace = json.loads(next(run_dir.glob("task000-rep0-fixed_escalation")).joinpath("trajectory.json").read_text())
    ask = next(e for e in trace["events"] if e.get("action") == "ask")
    assert trace["human_kind"] == ru.HUMAN_KIND and "Return twice x." in ask["observation"]["hint"]
    utility = json.loads(next(run_dir.glob("task000-rep0-fixed_escalation")).joinpath("utility.json").read_text())
    assert utility["action_cost"] >= 7.0


def test_realistic_user_refuses_resample_policies(tmp_path, monkeypatch):
    import sys
    from repro.adapters import run as adapter
    tasks = tmp_path / "tasks"
    monkeypatch.setattr(sys, "argv", ["run", "prepare", "--dataset", "fixtures", "--out", str(tasks)])
    adapter.main()
    monkeypatch.setattr(sys, "argv", ["run", "evaluate", "--tasks-dir", str(tasks), "--out", str(tmp_path / "e"),
                                      "--model", "stub", "--allow-assumed-priors", "--ask-user", "realistic",
                                      "--policies", "pomdp_resample"])
    with pytest.raises(SystemExit):
        adapter.main()


def test_default_ask_user_is_taras_runner_with_a_warning(tmp_path, monkeypatch, capsys):
    import json, sys
    from repro.adapters import run as adapter
    tasks = tmp_path / "tasks"
    monkeypatch.setattr(sys, "argv", ["run", "prepare", "--dataset", "fixtures", "--out", str(tasks)])
    adapter.main()
    monkeypatch.setattr(adapter, "make_agent", lambda *a, **k: StubServerAgent())
    monkeypatch.setattr(adapter, "make_user", lambda *a, **k: pytest.fail("no user model with --ask-user hint"))
    out = tmp_path / "eval"
    monkeypatch.setattr(sys, "argv", ["run", "evaluate", "--tasks-dir", str(tasks), "--out", str(out), "--model", "stub",
                                      "--limit", "1", "--workers", "1", "--allow-assumed-priors",
                                      "--human-cost", "0.5", "--policies", "fixed_escalation"])
    adapter.main()
    run_dir = next(out.iterdir())
    assert json.loads((run_dir / "manifest.json").read_text())["ask"]["user"] == "hint"
    trace = json.loads(next(run_dir.glob("task000-rep0-fixed_escalation")).joinpath("trajectory.json").read_text())
    assert trace["human_kind"] == "simulated_public_hint_not_real_person"
    assert "simulated_hint_draw_for_analysis_only" in trace
    assert "--ask-user realistic" in capsys.readouterr().err


def test_hint_mode_equals_taras_runner_with_an_ask(tmp_path):
    priors = Priors(max_repairs=3)
    ours = ru.run_trajectory(PROBLEM, FakeAgent(), FakeSandbox(), "fixed_escalation", priors, 7, 238,
                             tmp_path / "ours", None, initial_generation={"code": "bad0", "model": "fake"},
                             user_mode="hint")
    hers = run_real.run_trajectory(PROBLEM, FakeAgent(), FakeSandbox(), "fixed_escalation", priors, 7, 238,
                                   tmp_path / "hers", initial_generation={"code": "bad0", "model": "fake"})
    assert "ask" in [e["action"] for e in ours["events"]]
    assert ours == hers


def test_always_ask_asks_after_the_first_visible_failure(tmp_path):
    agent = FakeAgent()
    trace = run("always_ask", tmp_path / "t", agent, FakeUser(), Priors(max_repairs=2))
    acts = [e["action"] for e in trace["events"][1:]]
    assert acts == ["test", "ask", "debug", "test", "debug", "test", "submit"]
    hint = next(e for e in trace["events"] if e.get("action") == "ask")["observation"]["hint"]
    assert agent.hints == [hint, hint]


def test_always_ask_does_not_ask_after_a_visible_pass(tmp_path):
    trace = ru.run_trajectory(PROBLEM, FakeAgent(), FakeSandbox(), "always_ask", Priors(), 7, 238, tmp_path / "t",
                              FakeUser(), initial_generation={"code": "good0", "model": "fake"})
    assert [e["action"] for e in trace["events"][1:]] == ["test", "submit"]


def test_always_ask_without_hints_is_fixed_retry(tmp_path):
    problem = {k: v for k, v in PROBLEM.items() if k != "human_hint"}
    priors = Priors(max_repairs=2)
    ours = ru.run_trajectory(problem, FakeAgent(), FakeSandbox(), "always_ask", priors, 7, 238, tmp_path / "ours",
                             None, initial_generation={"code": "bad0", "model": "fake"}, user_mode="hint")
    hers = run_real.run_trajectory(problem, FakeAgent(), FakeSandbox(), "fixed_retry", priors, 7, 238,
                                   tmp_path / "hers", initial_generation={"code": "bad0", "model": "fake"})
    assert {k: v for k, v in ours.items() if k != "policy"} == {k: v for k, v in hers.items() if k != "policy"}


def test_evaluate_always_ask_with_the_hint_user(tmp_path, monkeypatch):
    import json, sys
    from repro.adapters import run as adapter
    tasks = tmp_path / "tasks"
    monkeypatch.setattr(sys, "argv", ["run", "prepare", "--dataset", "fixtures", "--out", str(tasks)])
    adapter.main()
    monkeypatch.setattr(adapter, "make_agent", lambda *a, **k: StubServerAgent())
    monkeypatch.setattr(adapter, "make_user", lambda *a, **k: pytest.fail("no user model with --ask-user hint"))
    out = tmp_path / "eval"
    monkeypatch.setattr(sys, "argv", ["run", "evaluate", "--tasks-dir", str(tasks), "--out", str(out), "--model", "stub",
                                      "--limit", "1", "--workers", "1", "--allow-assumed-priors",
                                      "--policies", "always_ask", "fixed_retry"])
    adapter.main()
    run_dir = next(out.iterdir())
    assert json.loads((run_dir / "manifest.json").read_text())["status"] == "complete"
    trace = json.loads((run_dir / "task000-rep0-always_ask" / "trajectory.json").read_text())
    assert [e["action"] for e in trace["events"][1:3]] == ["test", "ask"]
    assert "simulated_hint_draw_for_analysis_only" in trace


class CyclingAgent(FakeAgent):
    """Repairs return bad1, bad2, bad1: the third repair gives back an earlier version."""
    def repair_solution(self, problem, code, visible_feedback, seed=None):
        self.calls.append(("repair", seed))
        self.hints.append(visible_feedback["simulated_human_hint"])
        return {"code": ["bad1", "bad2", "bad1"][len(self.hints) - 1], "model": "fake"}


@pytest.mark.parametrize("policy", ["fixed_retry", "always_ask", "pomdp"])
def test_a_repair_that_returns_an_earlier_version_restores_its_belief(tmp_path, policy):
    priors = Priors(max_repairs=3, initial_correct=0.5, repair_success=0.6, false_pass=0.3, human_cost=0.1,
                    helpful_repair=0.6, misleading_repair=0.6)
    hers = pytest.raises(RuntimeError, run_real.run_trajectory, PROBLEM, CyclingAgent(), FakeSandbox(), "fixed_retry",
                         priors, 7, 238, tmp_path / "hers", initial_generation={"code": "bad0", "model": "fake"})
    assert "revisited" in str(hers.value)
    trace = run(policy, tmp_path / "ours", CyclingAgent(), FakeUser(), priors)
    assert trace["status"] == "submitted"
    events = trace["events"][1:]
    back = [e for e in events if e.get("revisited_version") is not None]
    assert len(back) == 1 and back[0]["revisited_version"] == 1 and back[0]["action"] == "debug"
    assert trace["versions"][back[0]["version_after"]]["code"] == trace["versions"][1]["code"] == "bad1"
    # the belief is the one held when bad1 was last current: just before the repair that left it
    left = next(e for e in events if e["action"] == "debug" and e["version_before"] == 1)
    assert back[0]["belief_correct_after"] == pytest.approx(left["belief_correct_before"])
    # bad1's visible failure is still known, so it is not tested again
    after = events[events.index(back[0]) + 1:]
    assert "test" not in [e["action"] for e in after]

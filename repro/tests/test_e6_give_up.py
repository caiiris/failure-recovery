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


def test_penalty_prices_the_give_up_in_planning_and_scoring():
    import pytest
    from repro.adapters.costs import PaperPriors
    with pytest.raises(ValueError):
        PaperPriors(**PRIORS, give_up_value=1.0)
    events = [{"action": "test", "passed": False}] + [x for i in range(3) for x in (
        {"action": "debug"}, {"action": "test", "passed": False})] + [{"action": "submit"}]
    ep = episode("fixed_retry", events, ["a", "b", "c", "d"], utility=-50 - 4 * 2 - 3 * 4.5)
    priors = Priors(**PRIORS)
    as_run, with_give_up = g.controllers("fixed_retry", PRIORS, RATES, penalty=20)
    assert g.walk(ep, as_run, with_give_up, priors, penalty=20)["utility"] == -(4 * 2 + 3 * 4.5) - 20
    pomdp = episode("pomdp", [{"action": "test", "passed": False}, {"action": "ask"}, {"action": "debug"},
                              {"action": "test", "passed": True}, {"action": "debug"},
                              {"action": "test", "passed": True}, {"action": "submit"}], ["a", "b", "c"], 0.0)
    two = {**PRIORS, "human_cost": 2.2}
    as_run, with_give_up = g.controllers("pomdp", two, RATES, penalty=50)  # = submitting failing code
    assert g.walk(pomdp, as_run, with_give_up, Priors(**two), penalty=50)["status"] == "same"


def test_test_and_quit_is_scored_from_the_first_attempt():
    first = {"events": [{"action": "test", "passed": True}], "initial_correct": True}
    assert g.test_and_quit(first, 30) == 48.0
    assert g.test_and_quit({**first, "initial_correct": False}, 30) == -52.0
    assert g.test_and_quit({"events": [{"action": "test", "passed": False}], "initial_correct": False}, 30) == -32.0


def test_a_recorded_action_her_controller_would_not_take_is_a_mismatch():
    r = walk("pomdp", episode("pomdp", [{"action": "submit"}], ["a"], utility=0.0))
    assert r["status"] == "mismatch" and r["as_run"] == "test"


def e6_trajectory(tmp_path, policy, penalty=0.0, human_cost=2.2):
    from repro.adapters import realistic_user as ru
    from repro.adapters.costs import PaperPriors
    from repro.tests.test_realistic_user import PROBLEM, FakeAgent, FakeSandbox, FakeUser
    priors = PaperPriors(**{**PRIORS, "human_cost": human_cost}, allow_give_up=True, give_up_value=-penalty / 5)
    return ru.run_trajectory(PROBLEM, FakeAgent(), FakeSandbox(), policy, priors, 7, 238, tmp_path / f"{policy}-{penalty:g}",
                             FakeUser(), initial_generation={"code": "bad0", "model": "fake"},
                             ask_rates={**RATES, "source": "t", "path": "t"})


def test_e6_runner_ends_on_give_up(tmp_path):
    acts = lambda t: [e["action"] for e in t["events"][1:]]
    for policy in ("pomdp", "one_step_voi", "pomdp_rounds"):
        trace = e6_trajectory(tmp_path, policy)
        assert acts(trace) == ["test", "give_up"] and trace["gave_up"] and trace["status"] == "submitted"
    trace = e6_trajectory(tmp_path, "fixed_retry")
    assert acts(trace) == ["test", "debug"] * 3 + ["test", "give_up"] and trace["gave_up"]
    trace = e6_trajectory(tmp_path, "always_ask")  # the ask uses an action: the last repair is untested,
    assert acts(trace) == ["test", "ask"] + ["debug", "test"] * 2 + ["debug", "submit"]  # and is submitted
    trace = e6_trajectory(tmp_path, "pomdp", penalty=50.0)  # = C_ver: no better than submitting
    assert acts(trace)[-1] == "submit" and not trace.get("gave_up")


def test_evaluate_with_give_up_penalty_scores_and_records_it(tmp_path, monkeypatch):
    import json
    import sys
    from repro.adapters import run as adapter
    from repro.tests.test_realistic_user import FakeUser, StubServerAgent
    tasks = tmp_path / "tasks"
    monkeypatch.setattr(sys, "argv", ["run", "prepare", "--dataset", "fixtures", "--out", str(tasks)])
    adapter.main()
    monkeypatch.setattr(adapter, "make_agent", lambda *a, **k: StubServerAgent())
    monkeypatch.setattr(adapter, "make_user", lambda *a, **k: FakeUser())
    base = ["run", "evaluate", "--tasks-dir", str(tasks), "--model", "stub", "--limit", "2", "--workers", "1",
            "--allow-assumed-priors", "--ask-user", "realistic", "--ask-success", "0.354", "--human-cost", "1.3"]
    import pytest
    for bad in (["--give-up-penalty", "-1"], ["--give-up-penalty", "10", "--costs", "fast"]):
        monkeypatch.setattr(sys, "argv", base + ["--out", str(tmp_path / "bad"), "--policies", "pomdp"] + bad)
        with pytest.raises(SystemExit):
            adapter.main()
    out = tmp_path / "e"
    monkeypatch.setattr(sys, "argv", base + ["--out", str(out), "--policies", "fixed_retry", "always_ask", "pomdp",
                                             "--give-up-penalty", "20"])
    adapter.main()
    run_dir = next(out.iterdir())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["status"] == "complete" and manifest["controller"]["give_up_penalty_paper_units"] == 20
    assert manifest["priors"]["allow_give_up"] and manifest["priors"]["give_up_value"] == -4.0
    utilities = [json.loads(p.read_text()) for p in run_dir.glob("*/utility.json")]
    assert utilities
    for u in utilities:
        expected = (100 * u["correct"] - 50) if u["submitted"] else -20.0
        assert u["utility"] == pytest.approx(expected - u["action_cost"])

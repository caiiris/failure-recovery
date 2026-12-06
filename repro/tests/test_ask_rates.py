"""repro/adapters/ask_rates.py and repro/analysis/replay_hec_rounds.py: repair rates by round and by
repairs since the ask, and the replay over Q10's recorded tree. No model calls."""
import itertools
import json
import random
from dataclasses import replace
from pathlib import Path

import pytest

from repro.adapters import ask_rates as ar
from repro.adapters import costs
from repro.analysis import replay_hec_rounds as rr

import real_policies as original

FAST = {"reward": 100.0, "verify_cost": 5.0, "test_cost": 1.0, "debug_cost": 10.0, "rollback_cost": 0.0,
        "allow_give_up": True}


def priors(**kw):
    base = {"initial_correct": 0.55, "false_pass": 0.28, "repair_success": 0.18, "helpful_repair": 0.35,
            "misleading_repair": 0.35, "human_reliability": 0.5, "human_cost": 16.5, "max_repairs": 3, **FAST}
    return costs.PaperPriors(**{**base, **kw})


def histories():
    """Completed-event histories with 0-3 repairs and an ask at any point or none."""
    for n in range(4):
        yield [{"action": "debug"}] * n
        for at in range(n + 1):
            yield [{"action": "debug"}] * at + [{"action": "ask"}] + [{"action": "debug"}] * (n - at)


def failed(p):
    return original.test_belief(original.initial_belief(p), False, p)


@pytest.mark.parametrize("kind", ["pomdp", "one_step_voi", "fixed_escalation"])
@pytest.mark.parametrize("cfg", [{}, {"human_cost": 0.0}, {"repair_success": 0.05, "helpful_repair": 0.7,
                                                            "misleading_repair": 0.7}])
def test_constant_rates_decide_like_the_wrapped_controller(kind, cfg):
    p = priors(**cfg)
    mix = p.human_reliability * p.helpful_repair + (1 - p.human_reliability) * p.misleading_repair
    for ties in (False, True):
        ours = ar.AskRateController(kind, p, True, ties, plain=(p.repair_success,) * 3, ask_first=mix, ask_later=mix)
        theirs = costs.GiveUpController(kind, p, True, ties)
        for history, remaining, tested in itertools.product(list(histories()), range(9), (True, False)):
            asked = any(e["action"] == "ask" for e in history)
            for belief in (failed(p), original.initial_belief(p), (0.6, 0.1, 0.2, 0.1)):
                state = (belief, remaining, tested, bool(history), False, asked, True,
                         {"passed": False} if tested else None, history)
                assert ours.choose(*state) == theirs.choose(*state)


def test_rate_is_chosen_by_round_and_repairs_since_the_ask():
    c = ar.AskRateController("pomdp", priors(), True, plain=(0.18, 0.05, 0.02), ask_first=0.33, ask_later=0.06)
    assert [c.rate(k, None, False) for k in range(4)] == [0.18, 0.05, 0.02, 0.02]
    assert c.rate(0, 0, True) == c.rate(1, 1, True) == c.rate(2, 2, True) == c.rate(2, None, True) == 0.33
    assert c.rate(1, 0, True) == c.rate(2, 1, True) == 0.06
    assert ar.counts([{"action": "debug"}, {"action": "ask"}, {"action": "debug"}]) == (2, 1)
    assert ar.counts([{"action": "test"}]) == (0, None)


@pytest.mark.parametrize("ask_after", [0, 1])
def test_belief_value_of_a_plan_matches_simulation(ask_after):
    """After a visible failure: ask after `ask_after` repairs, 3 repairs in all, test after each,
    submit on a pass, give up at the end. The value from the controller's beliefs must equal a
    simulation of the same model, which needs the right rate at every repair; the planner, which
    may choose this plan, must value the state at least as high."""
    p = priors(human_cost=3.0)
    plain, first, later = (0.3, 0.1, 0.05), 0.5, 0.08
    c = ar.AskRateController("pomdp", p, True, True, plain=plain, ask_first=first, ask_later=later)

    def exact(belief, k, asked, ask_at):
        if k == ask_after and not asked:
            return -p.human_cost + exact(belief, k, True, k)
        if k == 3:
            return 0.0
        after = c.repair_step(belief, asked, k, ask_at)
        pass_p = sum(after[i] * (p.true_pass if i % 2 else p.false_pass) for i in range(4))
        return -p.debug_cost - p.test_cost + pass_p * costs.paper_value(original.test_belief(after, True, p), p) + (
            (1 - pass_p) * exact(original.test_belief(after, False, p), k + 1, asked, ask_at) if pass_p < 1 else 0.0)

    rng, n, total = random.Random(0), 200_000, 0.0
    for _ in range(n):
        good, u = False, 0.0
        for k in range(3):
            if k == ask_after:
                u -= p.human_cost
            rate = (first if k == ask_after else later) if k >= ask_after else plain[k]
            good = rng.random() < (p.preserve_correct if good else rate)
            u -= p.debug_cost + p.test_cost
            if good or rng.random() < p.false_pass:
                u += p.reward * good - p.verify_cost
                break
        total += u
    value = exact(failed(p), 0, False, None)
    assert total / n == pytest.approx(value, abs=0.5)  # about 4 standard errors
    planner = max(c.action_value(a, failed(p), 8, True, False, False, False, True, ar.Count(3))
                  for a in c.actions(8, True, False, False, False, ar.Count(3)))
    assert planner >= value - 1e-9


def v(code, public, correct):
    return {"code": code, "visible_passed": public, "correct": correct}


def write(tmp_path: Path):
    """Two problems; each has a failed first attempt with a full tree and a passing sibling."""
    q9, q10 = [], []
    for p in range(2):
        task = f"P{p}#1a"
        q9.append({"status": "ok", "task_id": task, "problem_id": f"P{p}", "category": "1a", "sample": 0,
                   "first": v("F", False, False), "repairs": {"none": v("N1", False, False), "ask_q": v("Q1", False, False),
                                                              "ask": v("C1", True, True), "fresh": v("fr", False, False)}})
        q9.append({"status": "ok", "task_id": task, "problem_id": f"P{p}", "category": "1a", "sample": 1,
                   "first": v("ok", True, True), "repairs": {}})
        nodes = {"N2": v("N2", False, False), "N3": v("N3", False, False), "Q2": v("Q2", True, True),
                 "NQ2": v("NQ2", False, False), "NQ3": v("NQ3", True, True), "NC2": v("NC2", True, True),
                 "NNQ3": v("NNQ3", True, False), "NNC3": v("NNC3", True, True)}
        q10.append({"status": "ok", "task_id": task, "sample": 0, "nodes": nodes})
    (tmp_path / "q9.jsonl").write_text("\n".join(json.dumps(r) for r in q9))
    (tmp_path / "q10.jsonl").write_text("\n".join(json.dumps(r) for r in q10))
    return rr.load_recording(tmp_path / "q9.jsonl", tmp_path / "q10.jsonl")


def test_agent_follows_the_recorded_tree(tmp_path):
    a = write(tmp_path)["P0"]["attempts"][0]
    hint = {"simulated_human_hint": "x"}
    agent = rr.RoundsAgent(a, "ask_q")
    assert [agent.repair_solution(None, c, h)["code"] for c, h in (("F", {}), ("N1", hint), ("NQ2", hint))] == ["N1", "NQ2", "NQ3"]
    agent = rr.RoundsAgent(a, "ask_q")
    assert [agent.repair_solution(None, c, hint)["code"] for c in ("F", "Q1")] == ["Q1", "Q2"]
    assert agent.repair_solution(None, "Q2", hint)["code"] == "Q2" and agent.off_chain == ["repair_of_passing_code"]
    agent = rr.RoundsAgent(a, "ask")
    assert [agent.repair_solution(None, c, h)["code"] for c, h in (("F", {}), ("N1", {}), ("N2", hint))] == ["N1", "N2", "NNC3"]
    agent = rr.RoundsAgent(a, "ask")
    assert agent.repair_solution(None, "N1", {})["code"] == "N1" and agent.off_chain == ["repair_after_rollback"]


def test_fit_rates_pool_the_first_repair_after_an_ask(tmp_path):
    rec = write(tmp_path)
    r = rr.fit_rates(rec, sorted(rec), "ask_q")
    assert r["round_counts"] == {"plain": [2, 2, 2], "ask_first": 6, "ask_later": 4, "false_pass_repaired": 12}
    assert r["false_pass_repaired"] == pytest.approx(3 / 14)  # of N1 Q1 N2 N3 NQ2 NNQ3 (wrong), NNQ3 passes
    assert r["plain"] == [pytest.approx(1 / 4)] * 3
    assert r["ask_first"] == pytest.approx(1 / 8)  # Q1, NQ2 wrong; NNQ3 passes visibly but is wrong
    assert r["ask_later"] == pytest.approx(5 / 6)  # Q2 and NQ3 correct
    assert rr.recording_checks(rec)["missing_children_of_visible_failures"] == 0
    del rec["P0"]["attempts"][0]["nodes"]["N3"]
    assert rr.recording_checks(rec)["missing_children_of_visible_failures"] == 1


def test_upper_bound_scores_the_first_off_chain_call_as_a_correct_submission(tmp_path):
    a = write(tmp_path)["P0"]["attempts"][0]
    del a["nodes"]["N3"]
    rates = rr.fit_rates({"P0": {"attempts": [a]}}, ["P0"], "ask_q")
    controller, p = rr.make_controller("fixed_retry", rates, "fast", None)
    with rr.no_trace_files():
        e = rr.replay_episode(a, "ask_q", controller, p, "fast", 0.0, tmp_path / "w")
    assert e["off_chain_reasons"] == ["no_recorded_repair"] and e["gave_up"]
    assert e["utility"] == -(3 * 1 + 3 * 10)
    assert e["utility_upper"] == 100 - 5 - (3 * 1 + 3 * 10)


Q12_PRIORS = dict(initial_correct=0.557, repair_success=0.178, false_pass=0.281, true_pass=1.0, helpful_repair=0.354,
                  misleading_repair=0.354, human_cost=1.4, max_repairs=3)
Q10_RATES = {"plain": (0.178, 0.056, 0.024), "ask_first": 0.334, "ask_later": 0.052, "false_pass_repaired": 0.068,
             "source": "test", "path": "test"}


class RepairPasses:
    """Visible tests fail on the first attempt and pass on any repaired code."""
    def run(self, code, tests):
        return {"passed": "+r" in code, "feedback": "assert double(1) == 2 failed"}


def e6_run(policy, path, sandbox, rates, cost=1.4):
    from repro.adapters import realistic_user as ru
    from repro.tests.test_realistic_user import PROBLEM, FakeAgent, FakeUser
    return ru.run_trajectory(PROBLEM, FakeAgent(), sandbox, policy, original.Priors(**{**Q12_PRIORS, "human_cost": cost}),
                             7, 238, path, FakeUser(), initial_generation={"code": "bad0", "model": "fake"},
                             ask_rates=rates)


@pytest.mark.parametrize("policy", ["pomdp", "one_step_voi"])
@pytest.mark.parametrize("cost", [1.4, 2.2, 3.9])
def test_round_policy_with_constant_rates_is_her_policy_in_the_e6_runner(tmp_path, policy, cost):
    from repro.tests.test_realistic_user import FakeSandbox
    constant = {**Q10_RATES, "plain": (0.178,) * 3, "ask_first": 0.354, "ask_later": 0.354}
    for false_pass in (None, Q12_PRIORS["false_pass"]):
        for sandbox in (FakeSandbox(), RepairPasses()):
            name = f"{cost}{false_pass}{type(sandbox).__name__}"
            rates = {**constant, "false_pass_repaired": false_pass}
            ours = e6_run(f"{policy}_rounds", tmp_path / f"o{name}", sandbox, rates, cost)
            hers = e6_run(policy, tmp_path / f"h{name}", sandbox, None, cost)
            drop = lambda t: {k: v for k, v in t.items() if k not in ("policy", "ask_rates")}
            assert drop(ours) == drop(hers) and ours["ask_rates"]["ask_first"] == 0.354


def test_round_rates_stop_repairing_a_visible_pass_and_ask_after_a_failed_repair(tmp_path):
    """Q12's pattern: her POMDP asks at once and repairs again after a pass; with Q10's rates the
    planner repairs first and submits on the pass. Without the false-pass rate of repaired code it
    trusts the pass too little (her 0.281 is a first-attempt rate) and asks and repairs again."""
    from repro.tests.test_realistic_user import FakeSandbox
    acts = lambda t: [e["action"] for e in t["events"][1:]]
    hers = e6_run("pomdp", tmp_path / "h", RepairPasses(), None)
    assert acts(hers)[:5] == ["test", "ask", "debug", "test", "debug"]
    ours = e6_run("pomdp_rounds", tmp_path / "o", RepairPasses(), Q10_RATES)
    assert acts(ours) == ["test", "debug", "test", "submit"]
    first_attempt_rate = e6_run("pomdp_rounds", tmp_path / "f", RepairPasses(), {**Q10_RATES, "false_pass_repaired": None})
    assert acts(first_attempt_rate)[:5] == ["test", "debug", "test", "ask", "debug"]
    stuck = e6_run("pomdp_rounds", tmp_path / "s", FakeSandbox(), Q10_RATES)
    assert acts(stuck)[:4] == ["test", "debug", "test", "ask"]
    beliefs = [e["belief_correct_after"] for e in stuck["events"] if e.get("action") == "debug"]
    assert beliefs[0] == pytest.approx(0.178) and beliefs[1] == pytest.approx(0.334)


def test_false_pass_of_repaired_code_is_used_only_for_repairs_of_failing_code():
    priors = original.Priors(**Q12_PRIORS)
    c = ar.AskRateController("pomdp", priors, True, plain=(0.178,), ask_first=0.3, ask_later=0.05, false_pass_repaired=0.068)
    b = (0.4, 0.1, 0.2, 0.3)
    low = original.test_belief(b, True, replace(priors, false_pass=0.068))
    hers = original.test_belief(b, True, priors)
    for first_passed, expected in ((False, low), (True, hers)):
        c.choose(b, 7, False, False, False, False, False, None, [])
        assert c.test_update(b, True, False) == hers  # the first attempt
        c.choose(b, 6, True, False, False, False, True, {"passed": first_passed}, [{"action": "test"}])
        c.choose(b, 5, False, True, False, False, True, None, [{"action": "test"}, {"action": "debug"}])
        assert c.test_update(b, True, True) == expected
    assert c.priors is priors


def test_with_give_up_a_passing_first_attempt_is_submitted_not_repaired():
    from repro.adapters.costs import PaperPriors
    paper = PaperPriors(**{**Q12_PRIORS, "human_cost": 2.2}, allow_give_up=True)
    rates = {k: Q10_RATES[k] for k in ("plain", "ask_first", "ask_later", "false_pass_repaired")}
    c = ar.AskRateController("pomdp", paper, True, **rates)
    b = original.initial_belief(paper)
    assert c.choose(b, 7, False, False, False, False, False, None, []) == "test"
    passed = c.test_update(b, True, False)
    assert c.choose(passed, 6, True, False, False, False, True, {"passed": True}, [{"action": "test"}]) == "submit"


def test_evaluate_needs_ask_rates_for_round_policies_and_records_them(tmp_path, monkeypatch):
    import sys
    from repro.adapters import run as adapter
    from repro.tests.test_realistic_user import FakeUser, StubServerAgent
    tasks = tmp_path / "tasks"
    monkeypatch.setattr(sys, "argv", ["run", "prepare", "--dataset", "fixtures", "--out", str(tasks)])
    adapter.main()
    monkeypatch.setattr(adapter, "make_agent", lambda *a, **k: StubServerAgent())
    monkeypatch.setattr(adapter, "make_user", lambda *a, **k: FakeUser())
    base = ["run", "evaluate", "--tasks-dir", str(tasks), "--model", "stub", "--limit", "1", "--workers", "1",
            "--allow-assumed-priors", "--ask-user", "realistic", "--ask-success", "0.354", "--human-cost", "0.5"]
    monkeypatch.setattr(sys, "argv", base + ["--out", str(tmp_path / "e0"), "--policies", "pomdp_rounds"])
    with pytest.raises(SystemExit):
        adapter.main()
    rates = tmp_path / "rates.json"
    rates.write_text(json.dumps({"plain": [0.178, 0.056, 0.024], "ask_first": 0.334, "ask_later": 0.052, "source": "t"}))
    monkeypatch.setattr(sys, "argv", base + ["--out", str(tmp_path / "e0b"), "--policies", "pomdp", "--ask-rates", str(rates)])
    with pytest.raises(SystemExit):
        adapter.main()
    out = tmp_path / "e1"
    monkeypatch.setattr(sys, "argv", base + ["--out", str(out), "--policies", "pomdp", "pomdp_rounds", "--ask-rates", str(rates)])
    adapter.main()
    run_dir = next(out.iterdir())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["status"] == "complete" and manifest["ask_rates"]["ask_later"] == 0.052
    trace = json.loads((run_dir / "task000-rep0-pomdp_rounds" / "trajectory.json").read_text())
    assert trace["policy"] == "pomdp_rounds" and trace["ask_rates"]["plain"] == [0.178, 0.056, 0.024]
    assert "ask_rates" not in json.loads((run_dir / "task000-rep0-pomdp" / "trajectory.json").read_text())


def test_replay_runs_and_stays_on_the_recording(tmp_path):
    rec = write(tmp_path)
    result = rr.replay(rec, "ask_q", columns=("fast",), c_humans=(0.0,), folds=2)
    eps = result["episodes"]
    esc = [e for q in eps[("fast", "fixed_escalation@0")].values() for e in q]
    failed = [e for e in esc if not e["first_public"]]
    assert all(e["ask_after"] == 1 and e["off_chain"] == 0 for e in failed)
    assert all(e["correct"] for e in failed)  # F -> N1 -> ask -> NQ2 -> NQ3, correct
    always = [e for q in eps[("fast", "always_ask@0")].values() for e in q if not e["first_public"]]
    assert all(e["ask_after"] == 0 and e["correct"] for e in always)  # F -> ask -> Q1 -> Q2
    summary = rr.summarize(result)
    assert "always_ask@0 - fixed_escalation@0" in summary["columns"]["fast"]["utility_differences"]

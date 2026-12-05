"""repro/adapters/latent_type.py: EM recovery, belief vs simulation, planner value vs simulation."""
from __future__ import annotations

import random
from collections import defaultdict

import numpy as np
import pytest

from repro.adapters import latent_type as lt
from repro.adapters.run import COST_COLUMNS

MODEL = lt.LatentModel(w=(0.4, 0.6), pi=(0.7, 0.08), r=((0.45, 0.3), (0.06, 0.02)), phi=0.25)


def draw_units(model, n, rng, draws=3, chains=2, rounds=3):
    units = []
    for _ in range(n):
        z = rng.choice(model.n_types, p=model.w)
        u = lt.Unit()
        for _ in range(draws):
            ok = rng.random() < model.pi[z]
            u.fresh.append(bool(ok))
            if ok:
                continue
            for _ in range(chains):
                for k in range(rounds):
                    fixed = rng.random() < model.repair(z, k)
                    u.repairs.append((k, bool(fixed)))
                    if fixed or rng.random() < model.phi:  # the chain stops at a visible pass
                        break
        units.append(u)
    return units


def test_em_recovers_parameters():
    rng = np.random.default_rng(1)
    fit, info = lt.fit_em(draw_units(MODEL, 4000, rng), MODEL.phi, n_types=2, n_rates=2, seed=0)
    assert info["units"] == 4000
    np.testing.assert_allclose(fit.w, MODEL.w, atol=0.03)
    np.testing.assert_allclose(fit.pi, MODEL.pi, atol=0.03)
    np.testing.assert_allclose(fit.r, MODEL.r, atol=0.05)


def test_one_type_is_pooled_rates():
    rng = np.random.default_rng(2)
    units = draw_units(MODEL, 500, rng)
    fit, _ = lt.fit_em(units, 0.25, n_types=1, n_rates=2)
    fresh = [x for u in units for x in u.fresh]
    first = [ok for u in units for k, ok in u.repairs if k == 0]
    assert fit.pi[0] == pytest.approx((sum(fresh) + 1) / (len(fresh) + 2))
    assert fit.r[0][0] == pytest.approx((sum(first) + 1) / (len(first) + 2))


def sim_step(model, z, correct, action, k, rng):
    """Hidden-state transition; returns (correct, event)."""
    if action == "test":
        passed = correct or rng.random() < model.phi
        return correct, {"action": "test", "observation": {"passed": passed}}
    if action == "debug":
        return rng.random() < model.repair(z, k), {"action": "debug", "same_code": False}
    if action == "resample":
        return rng.random() < model.pi[z], {"action": "resample", "same_code": False}
    raise ValueError(action)


def test_belief_matches_simulation():
    rng = random.Random(3)
    plan = ("test", "debug", "test", "debug", "test", "resample", "test")
    counts = defaultdict(lambda: [0, 0, 0])  # pattern -> [n, z == 0, current correct]
    for _ in range(200000):
        z = 0 if rng.random() < MODEL.w[0] else 1
        correct = rng.random() < MODEL.pi[z]
        history, k, pattern = [], 0, []
        for action in plan:
            if action == "debug" and history[-1]["observation"]["passed"]:
                break
            correct, event = sim_step(MODEL, z, correct, action, k, rng)
            k = k + 1 if action == "debug" else 0 if action == "resample" else k
            history.append(event)
            pattern.append((action, event.get("observation", {}).get("passed")))
            c = counts[tuple(pattern)]
            c[0] += 1
            c[1] += z == 0
            c[2] += correct
    checked = 0
    for pattern, (n, easy, ok) in counts.items():
        if n < 3000:
            continue
        history = [{"action": a, "observation": {"passed": p}} if a == "test" else {"action": a, "same_code": False}
                   for a, p in pattern]
        pz, cz, _ = lt.belief(MODEL, lt.versions_from_history(history, False, None))
        assert pz[0] == pytest.approx(easy / n, abs=0.015), pattern
        assert sum(p * c for p, c in zip(pz, cz)) == pytest.approx(ok / n, abs=0.015), pattern
        checked += 1
    assert checked >= 6


def simulate(model, controller, budget, rng):
    z = 0 if rng.random() < model.w[0] else 1
    correct = rng.random() < model.pi[z]
    history, k, spent = [], 0, 0.0
    c = COST_COLUMNS[controller.column]
    for step in range(budget + 1):
        tested = bool(history) and history[-1]["action"] == "test"
        feedback = history[-1]["observation"] if tested else None
        action = controller.choose(None, budget - step, tested, False, False, False, False, feedback, history)
        if action == "submit":
            return c["reward"] * correct - c["verify"] - spent
        if action == "give_up":
            return -spent
        correct, event = sim_step(model, z, correct, action, k, rng)
        k = k + 1 if action == "debug" else 0 if action == "resample" else k
        spent += c["test"] if action == "test" else c["model_call"]
        history.append(event)
    raise AssertionError("budget overrun")


@pytest.mark.parametrize("column", ["fast", "tara", "slow"])
def test_planner_value_matches_simulation(column):
    budget, calls, fresh = 7, 3, 2
    ctl = lt.LatentTypeController(MODEL, column, calls, fresh)
    root = ctl.value(lt._key(MODEL.w), lt._key(MODEL.pi), None, 0, calls, budget, fresh)
    rng = random.Random(4)
    u = np.array([simulate(MODEL, ctl, budget, rng) for _ in range(60000)])
    assert u.mean() == pytest.approx(root, abs=4 * u.std() / np.sqrt(len(u)) + 1e-9)


def test_planner_beats_or_ties_every_fixed_plan():
    """The root value is at least that of test-then-stop and of always submitting."""
    ctl = lt.LatentTypeController(MODEL, "fast", 3, 2)
    root = ctl.value(lt._key(MODEL.w), lt._key(MODEL.pi), None, 0, 3, 7, 2)
    p = sum(w * pi for w, pi in zip(MODEL.w, MODEL.pi))
    submit = 100 * p - 5
    test_only = -1 + 100 * p - 5 * (p + (1 - p) * MODEL.phi)  # submit on a pass, give up on a failure
    assert root >= submit - 1e-9 and root >= test_only - 1e-9


def test_identical_types_match_one_type():
    one = lt.LatentModel(w=(1 - 1e-9, 1e-9), pi=(0.3, 0.3), r=((0.2, 0.1), (0.2, 0.1)), phi=0.3)
    pooled = lt.LatentModel(w=(0.5, 0.5), pi=(0.3, 0.3), r=((0.2, 0.1), (0.2, 0.1)), phi=0.3)
    for column in ("fast", "tara", "slow"):
        a = lt.LatentTypeController(one, column, 3, 2)
        b = lt.LatentTypeController(pooled, column, 3, 2)
        for history in ([], [{"action": "test", "observation": {"passed": False}}],
                        [{"action": "test", "observation": {"passed": False}}, {"action": "debug", "same_code": False},
                         {"action": "test", "observation": {"passed": False}}]):
            tested = bool(history)
            fb = history[-1]["observation"] if tested else None
            assert (a.choose(None, 7 - len(history), tested, False, False, False, False, fb, history)
                    == b.choose(None, 7 - len(history), tested, False, False, False, False, fb, history))
            assert a.last["p_correct"] == pytest.approx(b.last["p_correct"])


def test_type_belief_moves_with_failures():
    fail = {"action": "test", "observation": {"passed": False}}
    pz0, _, _ = lt.belief(MODEL, lt.versions_from_history([], False, None))
    pz1, _, _ = lt.belief(MODEL, lt.versions_from_history([fail], True, fail["observation"]))
    pz2, _, _ = lt.belief(MODEL, lt.versions_from_history(
        [fail, {"action": "resample", "same_code": False}, fail], True, fail["observation"]))
    assert pz0[0] == pytest.approx(0.4) and pz2[0] < pz1[0] < pz0[0]


def test_runs_in_the_runner():
    """Through repro.adapters.resample.run_trajectory with the replay agent, scored by paper_utility."""
    import tempfile
    from pathlib import Path
    from repro.analysis import replay as rp
    from repro.adapters import resample as rs
    from repro.adapters.run import paper_utility
    v = lambda code, public, correct: {"code": code, "public": public, "correct": correct}
    problem = {"difficulty": "medium", "attempts": [
        {"key": "a", "first": v("a0", False, False), "chains": {0: [v("a1", False, False), v("a2", True, True)]}},
        {"key": "b", "first": v("b0", True, True), "chains": {}},
        {"key": "c", "first": v("c0", False, False), "chains": {0: [v("c1", False, False)]}}]}
    priors = rp.priors_for({"initial_correct": 0.3, "false_pass": 0.2, "repair_success": 0.2}, "fast")
    ctl = lt.LatentTypeController(MODEL, "fast", 3, 2)
    agent = rp.ReplayAgent(problem, 0, 0)
    with tempfile.TemporaryDirectory() as tmp, rp.no_trace_files():
        trace = rs.run_trajectory({"task_id": "a", "split": "eval", "prompt": "", "visible_tests": []}, agent,
                                  rp.ReplaySandbox(agent), "latent", priors, 7, 0, Path(tmp) / "t",
                                  initial_generation={"code": "a0"}, controller=ctl)
    done = [e["action"] for e in trace["events"] if e.get("status") == "completed"]
    assert done and done[0] == "test" and not agent.off_chain
    final = trace["versions"][trace["final_version"]]["code"]
    u = paper_utility(trace, agent.lookup(final)["correct"], "fast")
    assert u["action_cost"] == sum(1 if a == "test" else 10 for a in done)

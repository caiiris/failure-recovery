"""E7 environment and PPO controller (repro/rl/): same model, legality and observations as Tara's
controllers and runner. No model calls."""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from repro.adapters import costs
from repro.adapters.run import cost_priors, priors_class
from repro.rl.env import ACTIONS, RecoveryEnv, Spec, controller_chooser, observe, simulate
from repro.rl.policy import PPOController, ppo_chooser

TINY = 1e-9


def spec(column="fast", resample=False, rates=None, **fields):
    base = {"initial_correct": 0.3, "false_pass": 0.3, "repair_success": 0.15}
    base.update(fields)
    priors = priors_class(column)(**base, true_pass=1.0, allow_human=False, max_repairs=3, **cost_priors(column))
    return Spec(priors, column, resample, 0.1 if resample else None, rates)


class Recorder:
    """Stands in for a trained model: records observations, picks the first legal action in `order`."""
    def __init__(self, order):
        self.order, self.seen = order, []

    def predict(self, obs, action_masks=None, deterministic=True):
        self.seen.append(np.asarray(obs).copy())
        legal = [a for a, ok in zip(ACTIONS, action_masks) if ok]
        return ACTIONS.index(next(a for a in self.order if a in legal)), None


def test_legal_actions_are_her_controllers():
    for column in ("tara", "fast"):
        s = spec(column, resample=True)
        env = RecoveryEnv(s, "history", seed=0)
        env.reset(seed=0)
        st = env.state()
        her = s.controller().actions(st["remaining"], False, False, False, False, 3)
        assert env.legal() == [a for a in her if a in ACTIONS]
        assert ("give_up" in env.legal()) == (column != "tara")


def test_reward_accounting_matches_the_planners_objective():
    s = spec("tara")
    result = simulate(s, lambda env: "test" if not env.state()["tested"] else "submit", 20000, seed=1)
    expected = -s.priors.test_cost + 20 * s.priors.initial_correct - 10
    assert result["return_ci"][0] - 0.05 < expected < result["return_ci"][1] + 0.05


class BadAgent:
    def generate_solution(self, problem, seed=None):
        return {"code": "bad0"}

    def repair_solution(self, problem, code, visible_feedback, seed=None):
        return {"code": code + "+r"}


class FailingSandbox:
    def run(self, code, tests):
        return {"passed": False, "feedback": "failed"}


@pytest.mark.parametrize("mode", ["belief", "history"])
def test_runner_and_environment_give_the_same_observations(tmp_path, mode):
    # Near-deterministic model: the first version is wrong, tests fail, repairs never fix it,
    # exactly what BadAgent and FailingSandbox do in her runner.
    s = spec("fast", initial_correct=TINY, false_pass=TINY, repair_success=TINY)
    order = ("test", "debug", "rollback", "give_up", "submit")
    in_runner, in_env = Recorder(order), Recorder(order)
    task = {"task_id": "t", "split": "eval", "prompt": "", "visible_tests": ["assert False"]}
    trace = costs.run_trajectory(task, BadAgent(), FailingSandbox(), "ppo", s.priors, 7, 0, tmp_path / "t",
                                 initial_generation={"code": "bad0"}, controller=PPOController(in_runner, s, mode))
    simulate(s, ppo_chooser(in_env, s, mode), 1, seed=3, mode=mode)
    runner_actions = [e["action"] for e in trace["events"][1:]]
    assert runner_actions[:4] == ["test", "debug", "test", "debug"]
    assert len(in_runner.seen) == len(in_env.seen)
    for a, b in zip(in_runner.seen, in_env.seen):
        np.testing.assert_allclose(a, b, atol=1e-6)


def test_by_round_rates_drive_the_environment_and_the_belief():
    s = spec("fast", rates=(0.9, TINY, TINY))
    env = RecoveryEnv(s, "belief", seed=0)
    env.reset(seed=0)
    env.correct[0] = False
    env.step(ACTIONS.index("test"))
    before = env.belief
    env.step(ACTIONS.index("debug"))
    assert env.belief == pytest.approx(env.ref.repair_step(before, False, 0))
    fixed = []
    for i in range(400):
        env.reset(seed=i)
        env.correct[0] = False
        env.results[0] = False
        env.step(ACTIONS.index("debug"))
        fixed.append(env.correct[env.current])
    assert 0.85 < np.mean(fixed) < 0.95


def test_planner_runs_in_the_environment_and_beats_submitting_blind():
    s = spec("fast", initial_correct=0.3, false_pass=0.1, repair_success=0.3)
    pomdp = simulate(s, controller_chooser(s.controller("pomdp")), 3000, seed=5)
    blind = simulate(s, lambda env: "submit", 3000, seed=5)
    assert pomdp["return"] > blind["return"]


def test_cold_planning_uses_a_new_controller_per_episode(monkeypatch):
    from repro.rl import train_ppo
    s = spec("fast", initial_correct=0.3, false_pass=0.1, repair_success=0.3)
    used = []
    monkeypatch.setattr(train_ppo, "controller_chooser", lambda c: used.append(c) or controller_chooser(c))
    out = train_ppo.cold_planning(s, "belief", episodes=5, seed=0, policies=("pomdp",))
    assert len(used) == 5 and len({id(c) for c in used}) == 5
    assert out["pomdp"]["episodes"] == 5 and out["pomdp"]["seconds_per_decision"] > 0


def test_resample_limit_masks_resample():
    s = spec("fast", resample=True)
    c = PPOController(Recorder(("resample", "submit")), s, "history", resample_limit=1)
    hist = [{"action": "test", "version_before": 0, "observation": {"passed": False}},
            {"action": "resample", "version_before": 0}]
    assert "resample" not in c.legal(5, False, True, False, hist)
    assert "resample" in PPOController(c.model, s, "history").legal(5, False, True, False, hist)


def test_ppo_trains_and_replays(tmp_path):
    from repro.analysis import replay as rp
    from repro.rl.train_ppo import train
    s = spec("fast")
    model, seconds = train(s, "belief", 256, n_envs=2, seed=0)
    assert seconds > 0
    problem = {"attempts": [
        {"key": "q_p0", "first": {"code": "a", "public": False, "correct": False},
         "chains": {0: [{"code": "a1", "public": True, "correct": True}]}},
        {"key": "q_p1", "first": {"code": "b", "public": True, "correct": True}, "chains": {}}]}
    with rp.no_trace_files():
        ep = rp.replay_episode(problem, 0, 0, "ppo", PPOController(model, s, "belief", 1), s.priors, "fast", tmp_path)
    assert set(ep) >= {"utility", "correct", "gave_up", "calls"}


def test_spec_from_a_replay_fit():
    fit = {"initial_correct": 0.6, "false_pass": 0.2, "repair_success": 0.08, "repair_by_round": [0.15, 0.04, 0.01],
           "resample_success": 0.05}
    s = Spec.from_rates(fit, "slow", resample=True, by_round=True)
    assert s.priors.verify_cost == 90.0 and s.repair_rates == (0.15, 0.04, 0.01) and s.resample_success == 0.05
    assert s.controller().policy == "pomdp_resample"


def test_cross_fitted_replay_with_resample_and_by_round_rates():
    from repro.analysis.replay_ppo import replay_with_ppo
    def problem(i, fixable):
        return {"difficulty": "medium", "attempts": [
            {"key": f"q{i}_p0", "first": {"code": f"a{i}", "public": False, "correct": False},
             "chains": {0: [{"code": f"a{i}r", "public": fixable, "correct": fixable}]}},
            {"key": f"q{i}_p1", "first": {"code": f"b{i}", "public": True, "correct": True}, "chains": {}}]}
    recording = {f"q{i}": problem(i, i % 2 == 0) for i in range(4)}
    result = replay_with_ppo(recording, ["fast"], "history", "by_round", True, 256, folds=2, n_envs=2)
    assert result["planner"] == "pomdp_resample_by_attempt"
    assert ("fast", "pomdp_resample_by_attempt") in result["episodes"] and ("fast", "pomdp_by_attempt") in result["episodes"]
    assert sum(len(v) for v in result["episodes"][("fast", "ppo")].values()) == 8
    assert len(result["training"]) == 2

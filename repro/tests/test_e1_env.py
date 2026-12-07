from pathlib import Path

import numpy as np
import pytest

from repro.adapters.all_actions import RULES, utility
from repro.rl.e1_env import ACTIONS, E1Env, E1Spec, controller_chooser, simulate

R5 = Path("repro/experiments/2026-12-05_R5_e1_full_32b")
needs_r5 = pytest.mark.skipif(not (R5 / "fit_hec/fold_0.json").exists(), reason="R5 fits not present")


def spec(dataset="hec", g=25.0):
    return E1Spec.from_fit(R5 / f"fit_{dataset}/fold_0.json", g, user_share=1.0)


@needs_r5
def test_legal_actions_are_the_controllers_along_random_paths():
    s = spec()
    env, rng = E1Env(s), np.random.default_rng(0)
    for i in range(300):
        env.reset(seed=i)
        done = False
        while not done:
            st = env.state()
            want = s.controller("pomdp", env.has_user).actions(st["remaining"], st["tested"], st["changed"],
                                                               st["rolled_back"], st["asked"], env.calls_left())
            assert env.legal() == want
            _, _, done, _, _ = env.step(ACTIONS.index(rng.choice(env.legal())))


@needs_r5
@pytest.mark.parametrize("dataset", ["hec", "lcb_user"])
def test_the_planners_belief_is_calibrated_in_the_environment(dataset):
    """The environment samples from the model the belief is updated with: at submission, the
    planner's P(correct) matches how often the code is correct."""
    s = spec(dataset, g=50.0)
    env, choose = E1Env(s), controller_chooser(s, "pomdp")
    beliefs, correct = [], []
    for i in range(6000):
        env.reset(seed=i)
        done = False
        while not done:
            action = choose(env)
            if action == "submit":
                beliefs.append(env.belief[1] + env.belief[3])
            _, _, done, _, info = env.step(ACTIONS.index(action))
        if info["submitted"]:
            correct.append(info["correct"])
    b, c = np.asarray(beliefs), np.asarray(correct, dtype=float)
    assert abs(b.mean() - c.mean()) < 3 * c.std() / np.sqrt(len(c)) + 0.005
    for lo, hi in ((0.0, 0.5), (0.5, 0.9), (0.9, 1.01)):
        sel = (b >= lo) & (b < hi)
        if sel.sum() > 300:
            assert abs(b[sel].mean() - c[sel].mean()) < 3 * np.sqrt(0.25 / sel.sum()) + 0.01


@needs_r5
@pytest.mark.parametrize("mode", ["belief", "history"])
def test_observation_fits_the_declared_space(mode):
    env = E1Env(spec(), mode)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)


@needs_r5
def test_utility_matches_e1s_scoring():
    s = spec(g=25.0)
    env, rng = E1Env(s), np.random.default_rng(1)
    for i in range(200):
        env.reset(seed=i)
        total, done = 0.0, False
        while not done:
            _, _, done, _, info = env.step(ACTIONS.index(rng.choice(env.legal())))
            total += info["utility"]
        episode = {"events": env.history, "gave_up": not info["submitted"]}
        assert total == pytest.approx(utility(episode, info["correct"], 25.0, 1.3)["utility"])


@needs_r5
def test_test_only_matches_its_closed_form():
    s = spec(g=25.0)
    r = s.rates
    c0, fp = r["initial_correct"], r["false_pass"]
    want = c0 * (100 - 50 - 2) + (1 - c0) * (fp * (-50 - 2) + (1 - fp) * (-25 - 2))
    got = simulate(s, controller_chooser(s, "test_only"), 20000, seed=3)
    assert got["utility"] == pytest.approx(want, abs=3 * got["ci95"])


@needs_r5
def test_pomdp_is_at_least_as_good_as_every_rule_in_its_model():
    s = spec(g=25.0)
    pomdp = simulate(s, controller_chooser(s, "pomdp"), 8000, seed=7, keep_returns=True)
    for rule in RULES:
        other = simulate(s, controller_chooser(s, rule), 8000, seed=7, keep_returns=True)
        d = np.asarray(pomdp["returns"]) - np.asarray(other["returns"])
        assert d.mean() > -2 * d.std(ddof=1) / np.sqrt(len(d)), rule

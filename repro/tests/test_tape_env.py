from pathlib import Path

import numpy as np
import pytest

from repro.rl.e1_env import ACTIONS, E1Spec
from repro.rl.tape_env import TapeEnv, build_trees, load_episodes

R5 = Path("repro/experiments/2026-12-05_R5_e1_full_32b")
needs_r5 = pytest.mark.skipif(not (R5 / "eval/episodes_hec.jsonl.gz").exists(), reason="R5 episodes not present")


@pytest.fixture(scope="module")
def hec():
    episodes = load_episodes(R5 / "eval/episodes_hec.jsonl.gz")
    trees, _ = build_trees(episodes)
    spec = E1Spec.from_fit(R5 / "fit_hec/fold_0.json", 0.0, 1.0)
    return episodes, trees, spec


@needs_r5
def test_replaying_every_recorded_episode_gives_its_exported_utility(hec):
    episodes, trees, spec = hec
    envs = {g: TapeEnv(list(trees.values()), spec, g) for g in (0.0, 25.0, 50.0)}
    for e in episodes:
        env = envs[float(e["give_up_penalty"])]
        env.reset(options={"tree": trees[(e["task_id"], int(e["repeat"]))]})
        total = 0.0
        for a in e["actions"]:
            assert a in env.legal()
            _, reward, done, _, info = env.step(ACTIONS.index(a))
            total += info["utility"]
            assert reward == pytest.approx(info["utility"] / 100)
        assert done
        assert total == pytest.approx(float(e["utility"]))


@needs_r5
def test_every_complete_path_is_a_recorded_episode(hec):
    episodes, trees, spec = hec
    recorded = {}
    for e in episodes:
        recorded.setdefault((e["task_id"], int(e["repeat"])), set()).add(tuple(e["actions"]))
    env, rng = TapeEnv(list(trees.values()), spec, 25.0), np.random.default_rng(0)
    for i in range(3000):
        env.reset(seed=i)
        done = False
        while not done:
            _, _, done, _, _ = env.step(ACTIONS.index(rng.choice(env.legal())))
        assert env.prefix in recorded[env.tree.key]


@needs_r5
def test_visible_result_is_shown_only_after_a_test(hec):
    _, trees, spec = hec
    env = TapeEnv(list(trees.values()), spec, 25.0)
    for tree in list(trees.values())[:200]:
        obs, _ = env.reset(options={"tree": tree})
        assert obs[11] == 1.0  # current version untested
        obs, _, _, _, _ = env.step(ACTIONS.index("test"))
        passed = tree.versions[("test",)][0]["visible_passed"]
        assert (obs[9], obs[10], obs[11]) == (float(passed), float(not passed), 0.0)

"""PPO on R5's real episodes (E7, model-free): an environment that replays the recorded paths.

Every R5 episode (`eval/episodes_<set>.jsonl.gz`, all policies, all G) is a path of actions on one
(task, repeat). Model calls and visible tests come from a tape, so two episodes with the same
actions so far are in the same state; the paths of one (task, repeat) form a tree. An episode here
starts at the root of a random training (task, repeat) and may take only actions some recorded
episode took from that node (the mask); every path it can follow is therefore a recorded episode,
whose outcome (visible results, hidden grade) is known. No fitted rate enters: the observation is
the `history` one of `repro.rl.e1_env` (counters, visible results, kind of code), with no belief.

Reward: E1's utility at G (paper units: R 100, C_ver 50, test 2, model call 4.5, rollback 2.75,
ask 5 x 1.3 + 4.5), undiscounted; PPO sees it divided by 100.

Known gap: when a model call returns code seen before (1.3% of R5's episodes), the live runner
knows its visible result; the export has no code fingerprints, so the observation shows it as
untested unless a recorded repair follows (a repair needs a visible result). The mask, built from
what the runner did, is exact.
"""
from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from repro.adapters.all_actions import RULES
from repro.rl.e1_env import ACTIONS, E1Env, E1Spec

COST = {"test": 2.0, "debug": 4.5, "resample": 4.5, "rollback": 2.75, "ask": 5 * 1.3 + 4.5}
REWARD, VERIFY = 100.0, 50.0


def load_episodes(path: Path) -> list[dict]:
    return [r for r in map(json.loads, gzip.open(path, "rt")) if r["policy"] != "probe_repair_pass"]


def walk(episode: dict):
    """Yield (prefix, state) before each action: state has the current version index, whether its
    visible result is known, and the version list; checks the reconstruction against the episode."""
    versions, actions, tests = episode["versions"], episode["actions"], list(episode["tests_passed"])
    current, made, known = 0, 0, set()
    for i, action in enumerate(actions):
        yield tuple(actions[:i]), {"current": current, "known": frozenset(known)}
        if action == "test":
            passed = tests.pop(0)
            if passed != versions[current]["visible_passed"]:
                raise ValueError(f"{episode['task_id']}: test result does not match the version")
            known.add(current)
        elif action in ("debug", "resample"):
            if action == "debug" and current not in known:
                known.add(current)  # code seen and tested before (a revisit): the runner had its result
            made += 1
            current = made
        elif action == "rollback":
            current = 0
    if current != episode["final_version"]:
        raise ValueError(f"{episode['task_id']}: final version does not match")


def utility(actions, version: dict, give_up_penalty: float) -> float:
    spent = sum(COST.get(a, 0.0) for a in actions)
    if actions[-1] == "submit":
        return REWARD * bool(version["correct"]) - VERIFY - spent
    return -give_up_penalty - spent


class Tree:
    """The recorded paths of one (task, repeat)."""

    def __init__(self, key, episodes):
        self.key = key
        self.children = defaultdict(set)      # prefix -> recorded next actions
        self.state = {}                       # prefix -> {"current", "known"}
        self.versions = {}                    # prefix -> version list of an episode through it
        self.recorded = defaultdict(dict)     # (policy, G) -> utility, as exported
        for e in episodes:
            full = tuple(e["actions"])
            for p in range(len(full) + 1):
                prefix, made = full[:p], sum(a in ("debug", "resample") for a in full[:p])
                mine = [(v["correct"], v["visible_passed"], v["kind"]) for v in e["versions"][:made + 1]]
                theirs = self.versions.setdefault(prefix, e["versions"])
                if [(v["correct"], v["visible_passed"], v["kind"]) for v in theirs[:made + 1]] != mine:
                    raise ValueError(f"{key}: two paths with the same actions disagree on their versions")
            for prefix, state in walk(e):
                self.children[prefix].add(full[len(prefix)])
                if prefix in self.state and self.state[prefix]["current"] != state["current"]:
                    raise ValueError(f"{key}: two paths with the same actions reach different versions")
                self.state.setdefault(prefix, state)
            final = e["versions"][e["final_version"]]
            g = float(e["give_up_penalty"])
            if abs(utility(full, final, g) - float(e["utility"])) > 1e-6:
                raise ValueError(f"{key}: utility does not match the export")
            self.recorded[(e["policy"], g)] = float(e["utility"])


def build_trees(episodes: list[dict]) -> dict:
    by = defaultdict(list)
    for e in episodes:
        by[(e["task_id"], int(e["repeat"]))].append(e)
    folds = {k: int(v[0]["fold"]) for k, v in by.items()}
    return {k: Tree(k, v) for k, v in by.items()}, folds


class TapeEnv(E1Env):
    """Replays recorded paths; `spec` only supplies budget and model-call limits for the observation."""

    def __init__(self, trees: list[Tree], spec: E1Spec, give_up_penalty: float):
        super().__init__(spec, "history")
        self.trees, self.g = trees, give_up_penalty

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        tree = (options or {}).get("tree") or self.trees[self.rng.integers(len(self.trees))]
        self.tree, self.prefix, self.has_user = tree, (), True
        self.rolled_back, self.asked, self.history, self.belief = False, False, [], None
        self._sync()
        return self.observation(), {}

    def _sync(self):
        """Mirror the tree node into the fields E1Env.observation reads."""
        state, versions = self.tree.state.get(self.prefix), self.tree.versions[self.prefix]
        if state is None:  # terminal
            return
        self.current = state["current"]
        self.versions = []
        for i, v in enumerate(versions):
            if v["kind"] == "repair":
                kind = "pass" if versions[v["parent"]]["visible_passed"] else "fail"
            else:
                kind = False
            self.versions.append({"correct": v["correct"], "kind": kind,
                                  "passed": v["visible_passed"] if i in state["known"] else None})

    def legal(self) -> list[str]:
        return [a for a in ACTIONS if a in self.tree.children[self.prefix]]

    def step(self, action):
        name = ACTIONS[int(action)]
        if name not in self.tree.children[self.prefix]:
            raise ValueError(f"{name} is not on the tape at {self.prefix} of {self.tree.key}")
        self.history.append({"action": name, "version": self.current})
        self.prefix += (name,)
        if name == "rollback":
            self.rolled_back = True
        elif name == "ask":
            self.asked = True
        done = name in ("submit", "give_up")
        if done:
            final = self.tree.versions[self.prefix][self.current]
            value = REWARD * bool(final["correct"]) - VERIFY if name == "submit" else -self.g
            info = {"utility": value, "correct": bool(final["correct"]), "submitted": name == "submit"}
        else:
            value = -COST.get(name, 0.0)
            info = {"utility": value}
            self._sync()
        return self.observation(), value / REWARD, done, False, info


def play(trees: list[Tree], spec: E1Spec, g: float, model, controller_legal=None) -> list[dict]:
    """The model's deterministic path on every tree. `off_tape`: the first step where its choice
    among the controller-legal actions (no mask from the tape) was not on the tape."""
    env, out = TapeEnv(trees, spec, g), []
    for tree in trees:
        obs, _ = env.reset(options={"tree": tree})
        total, done, off = 0.0, False, None
        while not done:
            if controller_legal is not None and off is None:
                free = controller_legal(env)
                a_free, _ = model.predict(obs, action_masks=np.array([a in free for a in ACTIONS]), deterministic=True)
                if ACTIONS[int(a_free)] not in env.legal():
                    off = len(env.prefix)
            a, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
            obs, _, done, _, info = env.step(int(a))
            total += info["utility"]
        out.append({"key": tree.key, "utility": total, "actions": list(env.prefix), "off_tape_step": off})
    return out


def rule_on_training(trees: list[Tree], g: float) -> str:
    """E1's primary baseline: the fixed rule with the best mean utility on these (training) trees."""
    means = {r: np.mean([t.recorded[(r, g)] for t in trees]) for r in RULES if (r, g) in trees[0].recorded}
    return max(means, key=means.get)

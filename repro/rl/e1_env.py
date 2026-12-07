"""E1's planner model as a Gymnasium environment, for PPO (E7 on E1); src/ and E1's code unchanged.

The environment is the model `repro.adapters.all_actions.AllActionsController` plans in, with one
fold's fitted rates (`R5 fit_<set>/fold_k.json`), so PPO and E1's POMDP solve the same problem:

  hidden state   is the first version correct, is the current version correct
  start          first version correct with initial_correct
  test           a correct version passes; a wrong one passes with false_pass (first attempt, fresh
                 attempt, rollback), false_pass_repaired (repair of code that failed its visible
                 tests) or false_pass_after_pass (repair of code that passed them); one test per version
  debug          wrong code becomes correct with plain[k] (k = repairs since the last fresh attempt,
                 no answer), ask_first / ask_later (first / later repair after the answer), or
                 repair_after_pass (the code had passed its visible tests); correct code stays
                 correct with preserve_correct
  rollback       back to the first version
  resample       a fresh attempt, correct with resample_success; the round count restarts
  ask            the user's answer, used by the repairs after it (only on tasks with a user)
  submit         R * correct - C_ver, ends the episode
  give_up        -G, ends the episode
Costs, budget (7 actions, 3 model calls) and legal actions are the controller's (`actions()`); the
belief the observation carries is updated with the controller's own functions, as `run_episode`
does. The one thing the model has that the live runner does not need: a repair always returns new
code (the live runner blocks a planner's second try at code whose repair came back unchanged).

Reward: the planner's objective, undiscounted, in her units (R 20); PPO sees it divided by R.
`info["utility"]` is the step's value in paper units (x5), as E1 reports.

Observation, always: actions left, model calls left, repairs since the last fresh attempt, whether
the task has a user, asked, whether the answer has been used by a repair, tested / changed / rolled
back, the current version's visible result (pass, fail, untested), the first version's, and what
the current code is (first or fresh attempt, repair of failing code, repair of passing code).
mode="belief" adds the planner's belief: P(current correct) and P(first version correct).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import gymnasium as gym
import numpy as np

from repro.adapters import SRC  # noqa: F401  (puts src/ on sys.path)
from repro.adapters.all_actions import SCALE, AllActionsController, make_priors, round_counts
from repro.adapters.resample import resample_belief

from real_policies import initial_belief, rollback_belief, test_belief  # noqa: E402

ACTIONS = ("submit", "give_up", "test", "debug", "rollback", "resample", "ask")
MODES = ("belief", "history")
KINDS = (False, "fail", "pass")


@dataclass(frozen=True)
class E1Spec:
    rates: dict
    give_up_penalty: float
    user_share: float
    human_cost: float = 1.3
    max_repairs: int = 3
    budget: int = 7
    source: str = field(default="", compare=False)

    @classmethod
    def from_fit(cls, path: Path, give_up_penalty: float, user_share: float, human_cost: float = 1.3) -> "E1Spec":
        data = json.loads(Path(path).read_text())
        rates = {k: tuple(v) if isinstance(v, list) else v for k, v in data["rates"].items()}
        return cls(rates, give_up_penalty, user_share, human_cost, source=str(path))

    def priors(self, has_user: bool):
        return make_priors(self.rates, self.give_up_penalty, self.human_cost, has_user, self.max_repairs)

    def controller(self, policy: str = "pomdp", has_user: bool = True) -> AllActionsController:
        return AllActionsController(policy, self.priors(has_user), has_user, self.rates)


def observation_size(mode: str) -> int:
    return 18 + (2 if mode == "belief" else 0)


class E1Env(gym.Env):
    """One episode = one task attempt in E1's model. `state()` gives the keyword arguments of the
    controller's `choose`, so her planners run in the environment unchanged."""

    metadata = {"render_modes": []}

    def __init__(self, spec: E1Spec, mode: str = "belief"):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.spec, self.mode = spec, mode
        self.ref = {u: spec.controller("pomdp", u) for u in (False, True)}
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self.observation_space = gym.spaces.Box(0.0, 1.0, (observation_size(mode),), np.float32)
        self.rng = np.random.default_rng()

    # ------------------------------------------------------------ state
    @property
    def tracker(self) -> AllActionsController:
        return self.ref[self.has_user]

    def calls_left(self) -> int:
        return max(0, self.spec.max_repairs - sum(e["action"] in ("debug", "resample") for e in self.history))

    def remaining(self) -> int:
        return self.spec.budget - len(self.history)

    def feedback(self):
        r = self.versions[self.current]["passed"]
        return None if r is None else {"passed": r}

    def state(self) -> dict:
        return {"belief": self.belief, "remaining": self.remaining(), "tested": self.feedback() is not None,
                "changed": self.current != 0, "rolled_back": self.rolled_back, "asked": self.asked,
                "original_tested": self.versions[0]["passed"] is not None, "feedback": self.feedback(),
                "history": self.history}

    def prepare(self, controller: AllActionsController) -> None:
        """What `run_episode` sets on a controller before `choose`."""
        controller.fail_parent_fact = self.versions[self.current]["kind"]
        controller.repair_blocked = False

    def legal(self) -> list[str]:
        s = self.state()
        return self.tracker.actions(s["remaining"], s["tested"], s["changed"], s["rolled_back"], s["asked"],
                                    self.calls_left())

    def action_masks(self) -> np.ndarray:
        legal = set(self.legal())
        return np.array([a in legal for a in ACTIONS])

    def observation(self) -> np.ndarray:
        since, ask_at = round_counts(self.history)
        cur, first = self.versions[self.current], self.versions[0]
        result = lambda r: (r is True, r is False, r is None)
        vec = [self.remaining() / self.spec.budget, self.calls_left() / self.spec.max_repairs,
               min(since, self.spec.max_repairs) / self.spec.max_repairs, self.has_user, self.asked,
               self.asked and ask_at != since, self.feedback() is not None, self.current != 0, self.rolled_back,
               *result(cur["passed"]), *result(first["passed"]), *(cur["kind"] == k for k in KINDS)]
        if self.mode == "belief":
            vec += [self.belief[1] + self.belief[3], self.belief[2] + self.belief[3]]
        return np.asarray(vec, dtype=np.float32)

    # ------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.has_user = bool(self.rng.random() < self.spec.user_share)
        p = self.tracker.priors
        correct = bool(self.rng.random() < p.initial_correct)
        self.versions = [{"correct": correct, "kind": False, "passed": None}]
        self.current, self.rolled_back, self.asked, self.history = 0, False, False, []
        self.belief = initial_belief(p)
        return self.observation(), {}

    def step(self, action):
        name = ACTIONS[int(action)]
        if name not in self.legal():
            raise ValueError(f"illegal action {name} in state {self.state()}")
        t, p, rng = self.tracker, self.tracker.priors, self.rng
        cur = self.versions[self.current]
        changed = self.current != 0
        event = {"action": name, "version": self.current}
        terminated, value = False, 0.0
        if name == "submit":
            value, terminated = p.reward * cur["correct"] - p.verify_cost, True
        elif name == "give_up":
            value, terminated = t.give_up_value, True
        elif name == "test":
            tp = t.test_priors(changed, cur["kind"])
            passed = bool(cur["correct"] or rng.random() < tp.false_pass)
            cur["passed"] = passed
            self.belief = test_belief(self.belief, passed, tp)
            event["passed"] = passed
            value = -p.test_cost
        elif name == "debug":
            since, ask_at = round_counts(self.history)
            parent_passed = bool(cur["passed"])
            fix = self.spec.rates["repair_after_pass"] if parent_passed else t.rate(since, ask_at, self.asked)
            ok = rng.random() < (p.preserve_correct if cur["correct"] else fix)
            self.belief = t.step_after_repair(self.belief, self.asked, since, ask_at, parent_passed)
            self._new_version(bool(ok), "pass" if parent_passed else "fail")
            value = -p.debug_cost
        elif name == "resample":
            self.belief = resample_belief(self.belief, t.resample_success)
            self._new_version(bool(rng.random() < t.resample_success), False)
            value = -t.resample_cost
        elif name == "rollback":
            self.current, self.rolled_back = 0, True
            self.belief = rollback_belief(self.belief)
            value = -p.rollback_cost
        elif name == "ask":
            self.asked = True
            value = -p.human_cost
        self.history.append(event)
        info = {"utility": SCALE * value, "action": name}
        if terminated:
            info.update(correct=bool(cur["correct"]), submitted=name == "submit")
        return self.observation(), value / p.reward, terminated, False, info

    def _new_version(self, correct: bool, kind) -> None:
        self.versions.append({"correct": correct, "kind": kind, "passed": None})
        self.current = len(self.versions) - 1


def controller_chooser(spec: E1Spec, policy: str):
    """choose(env) for one of E1's policies; one controller per user/no-user, as in R5."""
    controllers = {u: spec.controller(policy, u) for u in (False, True)}

    def choose(env: E1Env) -> str:
        c = controllers[env.has_user]
        env.prepare(c)
        return c.choose(**env.state())
    return choose


def model_chooser(model, mode: str):
    def choose(env: E1Env) -> str:
        action, _ = model.predict(env.observation(), action_masks=env.action_masks(), deterministic=True)
        return ACTIONS[int(action)]
    return choose


def simulate(spec: E1Spec, choose, episodes: int, seed: int, mode: str = "belief", keep_returns: bool = False) -> dict:
    """Run `choose(env)` for `episodes` episodes; episode i uses seed + i, so policies see the same
    draws where their paths agree. Utility in paper units with a normal 95% interval."""
    env = E1Env(spec, mode)
    utility, correct, gave_up, calls, asks, tests = [], [], [], [], [], []
    for i in range(episodes):
        env.reset(seed=seed + i)
        total, done, info = 0.0, False, {}
        while not done:
            _, _, done, _, info = env.step(ACTIONS.index(choose(env)))
            total += info["utility"]
        utility.append(total)
        correct.append(info["correct"] and info["submitted"])
        gave_up.append(not info["submitted"])
        calls.append(sum(e["action"] in ("debug", "resample") for e in env.history))
        asks.append(sum(e["action"] == "ask" for e in env.history))
        tests.append(sum(e["action"] == "test" for e in env.history))
    u = np.asarray(utility)
    out = {"episodes": episodes, "utility": float(u.mean()), "ci95": float(1.96 * u.std(ddof=1) / np.sqrt(len(u))),
           "correct_submitted": float(np.mean(correct)), "gave_up": float(np.mean(gave_up)),
           "model_calls": float(np.mean(calls)), "asks": float(np.mean(asks)), "tests": float(np.mean(tests))}
    if keep_returns:
        out["returns"] = utility
    return out

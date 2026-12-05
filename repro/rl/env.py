"""Tara's recovery model as a Gymnasium environment, for PPO (E7); src/ is unchanged.

The environment is the model her planners plan in, with the same fitted numbers, so PPO and the
POMDP solve the same problem:
  hidden state   is the first version correct, is the current version correct
  start          first version correct with initial_correct
  test           passes with true_pass if correct, false_pass if not; one test per code version
  debug          wrong code becomes correct with the repair rate (repair_success, or p_k for the
                 k-th repair since the last fresh solution with repair_rates, as
                 repro/adapters/attempt_rates.py); correct code stays correct with preserve_correct
  rollback       back to the first version
  resample       a fresh solution, correct with resample_success (repro/adapters/resample.py)
  submit         reward * correct - verify_cost, ends the episode
  give_up        0, ends the episode (paper columns only, repro/adapters/costs.py)
Every other action costs its price from the priors. Which actions are legal in a state is decided
by her controller's own `actions()` (via repro.adapters.costs / attempt_rates), with the same
budget (7 actions) and shared model-call limit (max_repairs), so PPO cannot do anything her planner
could not. ASK is not included (LCB has no hints).

Reward: exactly the planner's objective in the priors' units (no shaping). PPO sees it divided by
priors.reward, which rescales returns and changes no policy.

Observation (`observe`, shared with repro/rl/policy.py so training and deployment see the same
vector), always: share of actions left, of model calls left, repairs since the last fresh solution,
fresh solutions taken, whether the current version is tested / changed / rolled back, the current
version's test result (pass, fail, untested) and the first version's (pass, fail, untested).
mode="belief" adds the planner's belief: P(current correct) and P(first version correct).
mode="history" leaves it out, so PPO has to infer it from what happened.
"""
from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from repro.adapters import SRC  # noqa: F401  (puts src/ on sys.path)
from repro.adapters import attempt_rates as ar
from repro.adapters import costs
from repro.adapters.resample import resample_belief
from repro.adapters.run import cost_priors, default_break_ties, priors_class

from real_policies import initial_belief, repair_belief, rollback_belief, test_belief  # noqa: E402

ACTIONS = ("submit", "give_up", "test", "debug", "rollback", "resample")
MODEL_CALLS = ("debug", "resample")
MODES = ("belief", "history")
BUDGET = 7


@dataclass(frozen=True)
class Spec:
    """One fitted model: priors (her Priors or costs.PaperPriors), the cost column they came from,
    and the optional extensions."""
    priors: object
    column: str
    resample: bool = False
    resample_success: float | None = None
    repair_rates: tuple | None = None
    budget: int = BUDGET

    @classmethod
    def from_rates(cls, rates: dict, column: str, resample: bool, by_round: bool, max_repairs: int = 3,
                   budget: int = BUDGET) -> "Spec":
        """From a fit_rates() dict (repro/analysis/replay.py), as the replay builds its priors."""
        fields = {k: rates[k] for k in ("initial_correct", "false_pass", "repair_success")}
        priors = priors_class(column)(**fields, true_pass=1.0, allow_human=False, max_repairs=max_repairs,
                                      **cost_priors(column))
        return cls(priors, column, resample, rates["resample_success"] if resample else None,
                   tuple(rates["repair_by_round"]) if by_round else None, budget)

    @property
    def reward(self) -> float:
        return getattr(self.priors, "reward", 20.0)

    @property
    def verify_cost(self) -> float:
        return getattr(self.priors, "verify_cost", 10.0)

    def controller(self, policy: str = "pomdp"):
        """Her controller for this model (planner, one-step VoI or a fixed rule); with resample=True
        the RESAMPLE version of it (`pomdp` -> `pomdp_resample`)."""
        if self.resample:
            policy = {"pomdp": "pomdp_resample", "one_step_voi": "one_step_voi_resample"}.get(policy, policy)
        args = (False, self.resample_success, None, default_break_ties(self.column))
        if self.repair_rates is not None:
            return ar.make_controller(policy, self.priors, self.repair_rates, *args)
        return costs.make_controller(policy, self.priors, *args)


def calls_used(history) -> int:
    return sum(e["action"] in MODEL_CALLS for e in history)


def repairs_since_fresh(history) -> int:
    since = 0
    for e in reversed(history):
        if e["action"] == "resample":
            break
        since += e["action"] == "debug"
    return since


def first_version_result(history):
    for e in history:
        if e["action"] == "test" and e.get("version_before") == 0:
            return bool(e["observation"]["passed"])
    return None


def legal_actions(spec: Spec, controller, remaining, tested, changed, rolled_back, history) -> list[str]:
    calls_left = max(0, spec.priors.max_repairs - (calls_used(history) if spec.resample
                                                    else sum(e["action"] == "debug" for e in history)))
    return [a for a in controller.actions(remaining, tested, changed, rolled_back, False, calls_left) if a in ACTIONS]


def observe(spec: Spec, mode: str, belief, remaining, tested, changed, rolled_back, feedback, history) -> np.ndarray:
    m = max(1, spec.priors.max_repairs)
    current = None if not tested or feedback is None else bool(feedback["passed"])
    first = first_version_result(history)
    onehot = lambda r: [r is True, r is False, r is None]
    x = [remaining / spec.budget, max(0, spec.priors.max_repairs - calls_used(history)) / m,
         repairs_since_fresh(history) / m, sum(e["action"] == "resample" for e in history) / m,
         tested, changed, rolled_back, *onehot(current), *onehot(first)]
    if mode == "belief":
        x += [belief[1] + belief[3], belief[2] + belief[3]]
    elif mode != "history":
        raise ValueError(f"mode must be one of {MODES}")
    return np.asarray(x, dtype=np.float32)


def observation_size(mode: str) -> int:
    return 13 + (2 if mode == "belief" else 0)


class RecoveryEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, spec: Spec, mode: str, seed: int | None = None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.spec, self.mode = spec, mode
        self.ref = spec.controller("pomdp")
        self.observation_space = gym.spaces.Box(0.0, 1.0, (observation_size(mode),), np.float32)
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------ state, as her runner sees it
    def state(self) -> dict:
        """Keyword arguments of Controller.choose for the current state."""
        tested = self.current in self.results
        return {"belief": self.belief, "remaining": self.spec.budget - self.steps, "tested": tested,
                "changed": self.current != 0, "rolled_back": self.rolled_back, "asked": False,
                "original_tested": 0 in self.results,
                "feedback": {"passed": self.results[self.current]} if tested else None,
                "history": self.history}

    def legal(self) -> list[str]:
        s = self.state()
        return legal_actions(self.spec, self.ref, s["remaining"], s["tested"], s["changed"], s["rolled_back"],
                             self.history)

    def action_masks(self) -> np.ndarray:
        legal = set(self.legal())
        return np.array([a in legal for a in ACTIONS])

    def observation(self) -> np.ndarray:
        s = self.state()
        return observe(self.spec, self.mode, s["belief"], s["remaining"], s["tested"], s["changed"],
                       s["rolled_back"], s["feedback"], self.history)

    # ------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        p = self.spec.priors
        self.correct = [bool(self.rng.random() < p.initial_correct)]  # per code version
        self.current, self.steps, self.rolled_back = 0, 0, False
        self.results, self.history = {}, []
        self.belief = initial_belief(p)
        return self.observation(), {}

    def step(self, action):
        name = ACTIONS[int(action)]
        if name not in self.legal():
            raise ValueError(f"illegal action {name} in state {self.state()}")
        p, rng = self.spec.priors, self.rng
        event = {"action": name, "version_before": self.current}
        terminated, value = False, 0.0
        if name == "submit":
            value, terminated = self.spec.reward * self.correct[self.current] - self.spec.verify_cost, True
        elif name == "give_up":
            terminated = True
        elif name == "test":
            passed = bool(rng.random() < (p.true_pass if self.correct[self.current] else p.false_pass))
            self.results[self.current] = passed
            self.belief = test_belief(self.belief, passed, p)
            event["observation"] = {"passed": passed}
            value = -p.test_cost
        elif name == "debug":
            since = repairs_since_fresh(self.history)
            rate = (self.ref.repair_rate(since) if self.spec.repair_rates is not None else p.repair_success)
            ok = rng.random() < (p.preserve_correct if self.correct[self.current] else rate)
            self.belief = (self.ref.repair_step(self.belief, False, since) if self.spec.repair_rates is not None
                           else repair_belief(self.belief, p, False))
            self._new_version(bool(ok))
            value = -p.debug_cost
        elif name == "rollback":
            self.current, self.rolled_back = 0, True
            self.belief = rollback_belief(self.belief)
            value = -p.rollback_cost
        elif name == "resample":
            q = self.ref.resample_success
            self._new_version(bool(rng.random() < q))
            self.belief = resample_belief(self.belief, q)
            value = -self.ref.resample_cost
        self.history.append(event)
        self.steps += 1
        info = {"value": value, "action": name}
        if terminated:
            info["correct"] = self.correct[self.current]
            info["submitted"] = name == "submit"
        return self.observation(), value / self.spec.reward, terminated, False, info

    def _new_version(self, correct: bool):
        self.correct.append(correct)
        self.current = len(self.correct) - 1


def simulate(spec: Spec, choose, episodes: int, seed: int, mode: str = "history") -> dict:
    """Run `choose(env) -> action name` for `episodes` episodes; episode i uses seed + i, so
    different policies see the same draws where their paths agree. Returns the mean return
    (priors' units) with a normal 95% interval, and correctness / give-up / action counts."""
    env = RecoveryEnv(spec, mode)
    returns, correct, gave_up, calls, tests = [], [], [], [], []
    for i in range(episodes):
        env.reset(seed=seed + i)
        total, done, info = 0.0, False, {}
        while not done:
            _, _, done, _, info = env.step(ACTIONS.index(choose(env)))
            total += info["value"]
        returns.append(total)
        correct.append(info["correct"] and info["submitted"])
        gave_up.append(not info["submitted"])
        calls.append(calls_used(env.history))
        tests.append(sum(e["action"] == "test" for e in env.history))
    r = np.asarray(returns)
    half = 1.96 * r.std(ddof=1) / np.sqrt(len(r)) if len(r) > 1 else 0.0
    return {"episodes": episodes, "return": float(r.mean()), "return_ci": [float(r.mean() - half), float(r.mean() + half)],
            "correct": float(np.mean(correct)), "gave_up": float(np.mean(gave_up)),
            "model_calls": float(np.mean(calls)), "tests": float(np.mean(tests)), "returns": returns}


def controller_chooser(controller):
    """choose(env) for one of her controllers (planner, one-step VoI, fixed rule)."""
    return lambda env: controller.choose(**env.state())

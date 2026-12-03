"""Synthetic POMDP simulation of coding-agent recovery."""

import random
from dataclasses import dataclass
from functools import lru_cache

# 0 = correct code; 1 = small bug; 2 = large bug.
STATE_NAMES = ("correct", "small_bug", "large_bug")
START = (0.17, 0.55, 0.28)

# Each row is P(next code state | current code state, debug action).
DEBUG_TRANSITIONS = (
    (0.86, 0.12, 0.02),
    (0.55, 0.30, 0.15),
    (0.12, 0.25, 0.63),
)

# P(visible test passes | actual code state).
TEST_PASS = (0.94, 0.33, 0.08)

# After a rollback, the agent uses a different repair prompt/strategy.
# This assumption is simulated; it has NOT been measured from Qwen.
ALTERNATIVE_DEBUG = (
    (0.86, 0.12, 0.02),
    (0.60, 0.28, 0.12),
    (0.43, 0.28, 0.29),
)

# Costs are expressed as arbitrary units, NOT actual dollars/tokens.
COSTS = {"test": 0.40, "debug": 0.90, "rollback": 0.55, "ask": 1.30}


def sample(probs, rng):
    """Draw an index from a list of probabilities."""
    x = rng.random()
    total = 0.0
    for i, p in enumerate(probs):
        total += p
        if x < total:
            return i
    return len(probs) - 1


def initial_belief(start_probs=START):
    """Belief over 9 (original-state, current-state) combinations."""
    return tuple(start_probs[i] if i == j else 0.0 for i in range(3) for j in range(3))


def normalize(values):
    total = sum(values)
    if total <= 0:
        raise ValueError("Observation has zero model probability")
    return tuple(x / total for x in values)


def debug_belief(belief, transitions=DEBUG_TRANSITIONS):
    """Predict the code state after a debugging attempt."""
    updated = [0.0] * 9
    for original in range(3):
        for current in range(3):
            for next_state in range(3):
                updated[3 * original + next_state] += (
                    belief[3 * original + current] * transitions[current][next_state]
                )
    return tuple(updated)


def rollback_belief(belief):
    """Roll back to the exact original code checkpoint."""
    updated = [0.0] * 9
    for original in range(3):
        updated[3 * original + original] = sum(belief[3 * original:3 * original + 3])
    return tuple(updated)


def observation_weights(action, outcome, test_pass=TEST_PASS, human_accuracy=0.75):
    """Likelihood of a test result or noisy human diagnosis for each state."""
    if action == "test":
        if outcome not in ('pass', 'fail'):
            raise ValueError('Test outcome must be pass or fail')
        return tuple(p if outcome == "pass" else 1 - p for p in test_pass)
    if action != 'ask':
        raise ValueError('Only test and ask produce observations')
    # The simulated human names a likely bug category, sometimes incorrectly.
    hint_state = STATE_NAMES.index(outcome)
    return tuple(human_accuracy if i == hint_state else
                 (1 - human_accuracy) / 2 for i in range(3))


def observe_belief(belief, action, outcome, test_pass=TEST_PASS, human_accuracy=0.75):
    weights = observation_weights(action, outcome, test_pass, human_accuracy)
    return normalize([belief[3 * orig + curr] * weights[curr]
                      for orig in range(3) for curr in range(3)])


def outcome_probabilities(belief, action, test_pass=TEST_PASS, human_accuracy=0.75):
    outcomes = ("pass", "fail") if action == "test" else STATE_NAMES
    answer = []
    for outcome in outcomes:
        weights = observation_weights(action, outcome, test_pass, human_accuracy)
        p = sum(belief[3 * orig + curr] * weights[curr]
                for orig in range(3) for curr in range(3))
        if p > 0:
            answer.append((outcome, p))
    return answer


def prob_correct(belief):
    return sum(belief[3 * orig] for orig in range(3))


def submit_value(belief):
    """+10 for correct, -10 for an incorrect submitted solution."""
    return 20 * prob_correct(belief) - 10


@dataclass
class Settings:
    human_accuracy: float = 0.75
    human_cost: float = 1.30
    max_actions: int = 7
    # Controller assumptions can differ from actual environment dynamics.
    model_debug: tuple = DEBUG_TRANSITIONS
    model_alternative_debug: tuple = ALTERNATIVE_DEBUG
    model_test_pass: tuple = TEST_PASS
    environment_alternative_debug: tuple = ALTERNATIVE_DEBUG
    allow_human: bool = True

    def __post_init__(self):
        if not 0 <= self.human_accuracy <= 1:
            raise ValueError('Human accuracy must be between 0 and 1')
        if self.human_cost < 0 or self.max_actions < 0:
            raise ValueError('Costs and action limits must be nonnegative')
        for transitions in (self.model_debug, self.model_alternative_debug,
                            self.environment_alternative_debug):
            if len(transitions) != 3 or any(len(row) != 3 for row in transitions):
                raise ValueError('Repair transitions must be a 3 by 3 matrix')
            for row in transitions:
                if any(not 0 <= p <= 1 for p in row) or abs(sum(row) - 1) > 1e-9:
                    raise ValueError('Each repair transition row must sum to 1')
        if len(self.model_test_pass) != 3 or any(not 0 <= p <= 1
                                               for p in self.model_test_pass):
            raise ValueError('Test pass probabilities must be between 0 and 1')

    def action_cost(self, action):
        return self.human_cost if action == "ask" else COSTS[action]


class Planner:
    """Finite-horizon belief-state planning using a small lookahead tree."""

    def __init__(self, settings, depth):
        if depth < 1:
            raise ValueError('Planner depth must be at least one')
        self.settings = settings
        self.depth = depth
        self._value = lru_cache(maxsize=120000)(self._value_uncached)

    def options(self, belief, remaining, can_rollback, used_rollback, asked):
        options = ["submit"]
        if remaining > 0:
            options.extend(("test", "debug"))
            if can_rollback and not used_rollback:
                options.append("rollback")
            if not asked and self.settings.allow_human:
                options.append("ask")
        return options

    def _action_value(self, action, belief, remaining, can_rollback, used_rollback, asked):
        if action == "submit":
            return submit_value(belief)
        cost = self.settings.action_cost(action)
        remaining -= 1
        if action == "debug":
            transition = (self.settings.model_alternative_debug if used_rollback
                          else self.settings.model_debug)
            new_belief = debug_belief(belief, transition)
            return -cost + self._value(new_belief, remaining, True, used_rollback, asked)
        if action == "rollback":
            new_belief = rollback_belief(belief)
            return -cost + self._value(new_belief, remaining, False, True, asked)
        expectation = 0.0
        for outcome, p in outcome_probabilities(
            belief, action, self.settings.model_test_pass, self.settings.human_accuracy
        ):
            new_belief = observe_belief(
                belief, action, outcome, self.settings.model_test_pass,
                self.settings.human_accuracy
            )
            next_asked = asked or action == "ask"
            expectation += p * self._value(new_belief, remaining, can_rollback,
                                            used_rollback, next_asked)
        return -cost + expectation

    def _value_uncached(self, belief, remaining, can_rollback, used_rollback, asked):
        if remaining == 0:
            return submit_value(belief)
        return max(self._action_value(a, belief, remaining, can_rollback,
                                      used_rollback, asked)
                   for a in self.options(belief, remaining, can_rollback, used_rollback, asked))

    def choose(self, belief, remaining, can_rollback, used_rollback, asked):
        # Replan after each observation using the remaining action budget.
        horizon = min(remaining, self.depth)
        scored = [(self._action_value(a, belief, horizon, can_rollback,
                                      used_rollback, asked), a)
                  for a in self.options(belief, horizon, can_rollback, used_rollback, asked)]
        return max(scored)[1]


class SimulatedTask:
    """Hidden simulator state. No class method exposes the state to policies."""

    def __init__(self, rng, settings, start_probs=START):
        self.rng = rng
        self.settings = settings
        self.current = sample(start_probs, rng)
        self.original = self.current
        self.used_rollback = False
        # Pair the nth test/repair/hint across policies without letting a test
        # consume a random number that would otherwise determine a repair.
        stream_seed = rng.getrandbits(64)
        self.action_rngs = {a: random.Random(f'{stream_seed}:{a}')
                            for a in ('test', 'debug', 'ask')}

    def act(self, action):
        if action == "debug":
            transition = (self.settings.environment_alternative_debug
                          if self.used_rollback else DEBUG_TRANSITIONS)
            self.current = sample(transition[self.current], self.action_rngs[action])
            return None
        if action == "rollback":
            self.current = self.original
            self.used_rollback = True
            return None
        if action == "test":
            return ("pass" if self.action_rngs[action].random() < TEST_PASS[self.current]
                    else "fail")
        if action == "ask":
            p = [((1 - self.settings.human_accuracy) / 2)] * 3
            p[self.current] = self.settings.human_accuracy
            return STATE_NAMES[sample(p, self.action_rngs[action])]
        return None


class FixedPolicy:
    def __init__(self, kind):
        self.kind = kind

    def choose(self, belief, remaining, can_rollback, used_rollback, asked, history):
        tests = sum(h["action"] == "test" for h in history)
        debugs = sum(h["action"] == "debug" for h in history)
        last = history[-1] if history else None
        if self.kind == "submit_now":
            return "submit"
        if self.kind == "fixed_retry":
            if last and last["action"] == "test" and last["observation"] == "pass":
                return "submit"
            if remaining == 0:
                return "submit"
            if tests == 0 or (last and last["action"] == "debug"):
                return "test"
            if debugs < 2:
                return "debug"
            return "submit"
        if self.kind == "three_retries":
            if last and last["action"] == "test" and last["observation"] == "pass":
                return "submit"
            if remaining == 0:
                return "submit"
            if tests == 0 or (last and last["action"] == "debug"):
                return "test"
            if debugs < 3:
                return "debug"
            return "submit"
        if self.kind == "fixed_escalation":
            # A human label is useful only if the baseline acts on it.
            if last and last["action"] == "ask":
                if last["observation"] == "correct":
                    return "submit"
                return "debug" if remaining > 0 else "submit"
            if last and last["action"] == "test" and last["observation"] == "pass":
                return "submit"
            if remaining == 0:
                return "submit"
            if tests == 0 or (last and last["action"] == "debug"):
                return "test"
            if debugs >= 1 and not asked:
                return "ask"
            if debugs < 2:
                return "debug"
            return "submit"
        if self.kind == "rollback_rule":
            if last and last["action"] == "test" and last["observation"] == "pass":
                return "submit"
            if remaining == 0:
                return "submit"
            if tests == 0 or (last and last["action"] == "debug"):
                return "test"
            if debugs >= 1 and can_rollback and not used_rollback:
                return "rollback"
            if debugs < 3:
                return "debug"
            return "submit"
        raise ValueError(self.kind)


class OneStepVoI:
    """Buy one observation, then choose one terminal submit/repair/rollback.

    Information has no value if the only later choice is to submit. Allowing
    one code-changing action makes the downstream decision explicit. Unlike
    the POMDP planner this baseline cannot plan a repair-test-repair sequence.
    """

    def __init__(self, settings):
        self.settings = settings

    def terminal_choices(self, belief, remaining, can_rollback, used_rollback):
        choices = [(submit_value(belief), "submit")]
        if remaining > 0:
            transitions = (self.settings.model_alternative_debug if used_rollback
                           else self.settings.model_debug)
            choices.append((submit_value(debug_belief(belief, transitions))
                            - self.settings.action_cost('debug'), 'debug'))
            if can_rollback and not used_rollback:
                choices.append((submit_value(rollback_belief(belief))
                                - self.settings.action_cost('rollback'), 'rollback'))
        return choices

    def choose(self, belief, remaining, can_rollback, used_rollback, asked):
        scores = self.terminal_choices(belief, remaining, can_rollback, used_rollback)
        if remaining > 0:
            information = ['test']
            if not asked and self.settings.allow_human:
                information.append('ask')
            for action in information:
                expected = -self.settings.action_cost(action)
                for outcome, probability in outcome_probabilities(
                    belief, action, self.settings.model_test_pass,
                    self.settings.human_accuracy
                ):
                    posterior = observe_belief(
                        belief, action, outcome, self.settings.model_test_pass,
                        self.settings.human_accuracy)
                    expected += probability * max(self.terminal_choices(
                        posterior, remaining - 1, can_rollback, used_rollback))[0]
                scores.append((expected, action))
        return max(scores)[1]


def run_episode(kind, seed, settings, start_probs=START, save_trace=False):
    rng = random.Random(seed)
    env = SimulatedTask(rng, settings, start_probs)
    belief = initial_belief(start_probs)
    history = []
    spent = 0.0
    can_rollback = False
    used_rollback = False
    asked = False
    planner = None
    if kind in ("myopic_voi", "one_step_voi"):
        planner = OneStepVoI(settings)
    elif kind in ("short_lookahead", "pomdp"):
        planner = Planner(settings, depth=2 if kind == "short_lookahead" else 5)
    else:
        fixed = FixedPolicy(kind)

    for step in range(settings.max_actions + 1):
        remaining = settings.max_actions - step
        if planner:
            action = planner.choose(belief, remaining, can_rollback, used_rollback, asked)
        else:
            action = fixed.choose(belief, remaining, can_rollback, used_rollback, asked, history)
        if action == "submit":
            break
        observation = env.act(action)
        spent += settings.action_cost(action)
        if action == "debug":
            transition = settings.model_alternative_debug if used_rollback else settings.model_debug
            belief = debug_belief(belief, transition)
            can_rollback = True
        elif action == "rollback":
            belief = rollback_belief(belief)
            can_rollback = False
            used_rollback = True
        else:
            belief = observe_belief(belief, action, observation,
                                    settings.model_test_pass, settings.human_accuracy)
            if action == "ask":
                asked = True
        history.append({"action": action, "observation": observation,
                        "belief_correct": round(prob_correct(belief), 4)})

    correct = (env.current == 0)
    initially_incorrect = env.original != 0
    reward = (10 if correct else -10) - spent
    return {"policy": kind, "seed": seed, "correct": int(correct),
            "reward": round(reward, 4), "cost": round(spent, 4),
            "actions": len(history), "tests": sum(x["action"] == "test" for x in history),
            "debugs": sum(x["action"] == "debug" for x in history),
            "rollbacks": sum(x["action"] == "rollback" for x in history),
            "asks": sum(x["action"] == "ask" for x in history),
            "initially_incorrect": int(initially_incorrect),
            "recovered": int(initially_incorrect and correct),
            "initial_state_for_grading_only": STATE_NAMES[env.original],
            "final_state_for_grading_only": STATE_NAMES[env.current],
            "trace": history if save_trace else None}

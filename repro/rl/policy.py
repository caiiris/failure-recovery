"""A trained PPO policy as one of Tara's controllers (E7), so it runs through her runner
(repro.adapters.costs.run_trajectory) and the offline replay like any other policy.

`choose` builds the same observation and action mask as repro/rl/env.py from the arguments her
runner passes, and asks the network for its most likely legal action. Everything else (priors,
the runner's belief update hooks) comes from her controller for the same model.

resample_limit: in the offline replay a problem has only its other first attempts as fresh draws
(repro/analysis/replay.py). With a limit, RESAMPLE is masked out once that many were taken; her
planners are switched to their version without RESAMPLE at that point instead.
"""
from __future__ import annotations

import numpy as np

from repro.rl.env import ACTIONS, Spec, legal_actions, observe


class PPOController:
    def __init__(self, model, spec: Spec, mode: str, resample_limit: int | None = None):
        self.model, self.spec, self.mode, self.resample_limit = model, spec, mode, resample_limit
        self.ref = spec.controller("pomdp")
        self.kind = "ppo"

    def __getattr__(self, name):
        return getattr(self.ref, name)

    def legal(self, remaining, tested, changed, rolled_back, history) -> list[str]:
        legal = legal_actions(self.spec, self.ref, remaining, tested, changed, rolled_back, history)
        if self.resample_limit is not None and sum(e["action"] == "resample" for e in history) >= self.resample_limit:
            legal = [a for a in legal if a != "resample"]
        return legal

    def choose(self, belief, remaining, tested, changed, rolled_back, asked, original_tested, feedback, history):
        legal = set(self.legal(remaining, tested, changed, rolled_back, history))
        obs = observe(self.spec, self.mode, belief, remaining, tested, changed, rolled_back, feedback, history)
        mask = np.array([a in legal for a in ACTIONS])
        action, _ = self.model.predict(obs, action_masks=mask, deterministic=True)
        return ACTIONS[int(action)]


def ppo_chooser(model, spec: Spec, mode: str):
    """choose(env) for repro.rl.env.simulate, through PPOController (the deployment path)."""
    controller = PPOController(model, spec, mode)
    return lambda env: controller.choose(**env.state())

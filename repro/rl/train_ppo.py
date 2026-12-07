"""Train PPO in one fitted recovery model and compare it with Tara's policies in that model (E7).

  .venv/bin/python -m repro.rl.train_ppo --replay-json repro/experiments/<A7>/eval/replay_q7.json --fold 0 \\
      --costs fast --observation belief --repair-rates by_round --resample off --out repro/experiments/<run>/ppo

The model's numbers come from a fit_rates() dict (repro/analysis/replay.py): one fold's training
fit from a replay JSON (--replay-json, --fold), or a JSON file holding such a dict (--rates).
The cost column, observation, repair-rate model and RESAMPLE have no defaults: they are the
experiment's choices (repro/rl/env.py).

Algorithm: MaskablePPO (sb3-contrib) with its default MlpPolicy and hyperparameters; illegal
actions are masked. Output: model.zip and run.json with the settings, training time, and an
in-model comparison on the same simulated episodes (seed + i for episode i) of PPO, her POMDP,
one-step VoI, fixed retry and the two trivial baselines: mean return, paired difference with the
POMDP, and time per decision. The in-model comparison is a check of training, not a result: the
POMDP is near-optimal in its own model. Results come from the offline replay
(repro/analysis/replay_ppo.py) and live runs.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from repro.rl.env import MODES, RecoveryEnv, Spec, controller_chooser, simulate
from repro.rl.policy import ppo_chooser

COLUMNS = ("tara", "fast", "slow")
COMPARED = ("pomdp", "one_step_voi", "fixed_retry")


def train(spec: Spec, mode: str, timesteps: int, n_envs: int = 8, seed: int = 0, **ppo_kwargs):
    """ppo_kwargs go to MaskablePPO (gamma, ent_coef, n_steps, batch_size, learning_rate); absent
    keys keep sb3-contrib's defaults."""
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.env_util import make_vec_env
    env = make_vec_env(lambda: RecoveryEnv(spec, mode), n_envs=n_envs, seed=seed)
    model = MaskablePPO("MlpPolicy", env, seed=seed, verbose=0, device="cpu", **ppo_kwargs)
    start = time.perf_counter()
    model.learn(total_timesteps=timesteps)
    return model, time.perf_counter() - start


def baseline_chooser(name: str):
    def submit_untested(env):
        return "submit"

    def test_only(env):
        s = env.state()
        if not s["tested"]:
            return "test"
        return "submit" if s["feedback"]["passed"] or "give_up" not in env.legal() else "give_up"
    return {"submit_untested": submit_untested, "test_only": test_only}[name]


def timed(choose):
    seconds, calls = [0.0], [0]

    def wrapped(env):
        start = time.perf_counter()
        action = choose(env)
        seconds[0] += time.perf_counter() - start
        calls[0] += 1
        return action
    return wrapped, lambda: seconds[0] / max(1, calls[0])


def paired(a: list, b: list) -> dict:
    d = np.asarray(a) - np.asarray(b)
    half = 1.96 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
    return {"est": float(d.mean()), "lo": float(d.mean() - half), "hi": float(d.mean() + half)}


def compare_in_model(spec: Spec, mode: str, model, episodes: int, seed: int) -> dict:
    choosers = {"ppo": ppo_chooser(model, spec, mode),
                **{p: controller_chooser(spec.controller(p)) for p in COMPARED},
                **{b: baseline_chooser(b) for b in ("submit_untested", "test_only")}}
    out = {}
    for name, choose in choosers.items():
        wrapped, per_decision = timed(choose)
        out[name] = simulate(spec, wrapped, episodes, seed, mode)
        out[name]["seconds_per_decision"] = per_decision()
    for name in out:
        if name != "pomdp":
            out[name]["minus_pomdp"] = paired(out[name]["returns"], out["pomdp"]["returns"])
    for r in out.values():
        r.pop("returns")
    return out


def cold_planning(spec: Spec, mode: str, episodes: int, seed: int, policies=("pomdp", "one_step_voi")) -> dict:
    """Planning time with an empty search cache: a new controller for every episode. Her controller
    caches its search per instance, so `compare_in_model`'s times (one controller for all episodes)
    are warm-cache times."""
    out = {}
    for policy in policies:
        seconds, decisions = 0.0, 0
        for i in range(episodes):
            choose = controller_chooser(spec.controller(policy))
            start_decisions = decisions

            def counted(env):
                nonlocal decisions
                decisions += 1
                return choose(env)

            start = time.perf_counter()
            simulate(spec, counted, 1, seed + i, mode)
            seconds += time.perf_counter() - start
            assert decisions > start_decisions
        out[policy] = {"episodes": episodes, "seconds_per_episode": seconds / episodes,
                       "seconds_per_decision": seconds / decisions}
    return out


def load_rates(args) -> tuple[dict, str]:
    if args.rates:
        return json.loads(args.rates.read_text()), str(args.rates)
    fits = json.loads(args.replay_json.read_text())["fits"]
    fit = next(f for f in fits if f["fold"] == args.fold)
    return fit, f"{args.replay_json} fold {args.fold} (training folds' fit)"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--rates", type=Path, help="JSON file with a fit_rates() dict")
    src.add_argument("--replay-json", type=Path, help="replay_<dataset>.json from repro.analysis.replay")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--costs", choices=COLUMNS, required=True)
    ap.add_argument("--observation", choices=MODES, required=True)
    ap.add_argument("--repair-rates", choices=("pooled", "by_round"), required=True)
    ap.add_argument("--resample", choices=("on", "off"), required=True)
    ap.add_argument("--timesteps", type=int, default=200_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-episodes", type=int, default=20_000)
    ap.add_argument("--cold-episodes", type=int, default=500)
    ap.add_argument("--gamma", type=float, help="discount (sb3 default 0.99; the planner's objective is undiscounted)")
    ap.add_argument("--ent-coef", type=float, help="entropy bonus (sb3 default 0.0)")
    ap.add_argument("--n-steps", type=int, help="rollout length per environment (sb3 default 2048)")
    ap.add_argument("--batch-size", type=int, help="minibatch size (sb3 default 64)")
    ap.add_argument("--learning-rate", type=float, help="sb3 default 3e-4")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rates, source = load_rates(args)
    spec = Spec.from_rates(rates, args.costs, args.resample == "on", args.repair_rates == "by_round")
    ppo_kwargs = {k: getattr(args, k) for k in ("gamma", "ent_coef", "n_steps", "batch_size", "learning_rate")
                  if getattr(args, k) is not None}
    model, seconds = train(spec, args.observation, args.timesteps, args.n_envs, args.seed, **ppo_kwargs)
    args.out.mkdir(parents=True, exist_ok=True)
    model.save(args.out / "model.zip")
    comparison = compare_in_model(spec, args.observation, model, args.eval_episodes, args.seed + 10**6)
    cold = cold_planning(spec, args.observation, args.cold_episodes, args.seed + 2 * 10**6)
    run = {"settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
           "rates_source": source, "rates": {k: v for k, v in rates.items() if k != "counts"},
           "priors": asdict(spec.priors), "repair_rates": spec.repair_rates, "resample_success": spec.resample_success,
           "ppo_kwargs": ppo_kwargs, "training_seconds": seconds, "in_model_comparison": comparison, "cold_planning": cold}
    (args.out / "run.json").write_text(json.dumps(run, indent=1) + "\n")
    print(f"trained {args.timesteps} steps in {seconds:.0f} s")
    for name, r in cold.items():
        print(f"  {name:16s} cold cache: {1e3 * r['seconds_per_episode']:.2f} ms/episode, "
              f"{1e3 * r['seconds_per_decision']:.3f} ms/decision ({r['episodes']} episodes)")
    for name, r in comparison.items():
        diff = r.get("minus_pomdp")
        print(f"  {name:16s} return {r['return']:8.3f}  correct {100 * r['correct']:5.1f}%  gave up {100 * r['gave_up']:5.1f}%"
              f"  calls {r['model_calls']:.2f}  {1e3 * r['seconds_per_decision']:.3f} ms/decision"
              + (f"  minus POMDP {diff['est']:+.3f} [{diff['lo']:+.3f}, {diff['hi']:+.3f}]" if diff else ""))


if __name__ == "__main__":
    main()

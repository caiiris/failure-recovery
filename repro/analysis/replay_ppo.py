"""PPO in the cross-fitted offline replay (E7; no model calls).

For each fold of repro/analysis/replay.py (same seed, same fold assignment), PPO is trained in the
model fitted on the other folds (repro/rl/env.py, repro/rl/train_ppo.py) and replayed on the held-out
fold's recorded outputs, next to her policies and the baselines replayed by replay.py on the same
folds. The summary has replay.py's format, plus PPO's paired differences with the POMDP and with
the best baseline, and the training time per fold.

The cost columns, observation, repair-rate model and RESAMPLE have no defaults (repro/rl/env.py).
With --repair-rates by_round the POMDP rows compared are `pomdp_by_attempt`, so both use the same
model; with --resample on, `pomdp_resample` (or `pomdp_resample_by_attempt`).

  .venv/bin/python -m repro.analysis.replay_ppo --datasets q7 --columns fast --observation belief \\
      --repair-rates by_round --resample off --out repro/experiments/<run>/eval
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from repro.analysis import replay as rp
from repro.rl.env import MODES, Spec
from repro.rl.policy import PPOController
from repro.rl.train_ppo import train


def planner_for(repair_rates: str, resample: bool) -> str:
    name = "pomdp_resample" if resample else "pomdp"
    return name + "_by_attempt" if repair_rates == "by_round" and name in ("pomdp", "pomdp_resample") else name


def replay_with_ppo(recording: dict, columns, mode: str, repair_rates: str, resample: bool, timesteps: int,
                    folds: int = rp.FOLDS, seed: int = rp.SEED, n_envs: int = 8, train_seed: int = 0) -> dict:
    """seed: fold assignment (replay.py's, so folds match A7); train_seed: PPO's seed (plus the fold)."""
    planner = planner_for(repair_rates, resample)
    compared = tuple(dict.fromkeys(("fixed_retry", "pomdp", "one_step_voi", planner_for(repair_rates, False), planner)))
    result = rp.replay(recording, columns=columns, policies=compared, folds=folds, seed=seed)
    fold_of = result["fold_of"]
    ids = sorted(recording)
    training = []
    with tempfile.TemporaryDirectory() as tmp, rp.no_trace_files():
        for fold in range(folds):
            test = [q for q in ids if fold_of[q] == fold]
            rates = rp.fit_rates(recording, [q for q in ids if fold_of[q] != fold])
            for column in columns:
                spec = Spec.from_rates(rates, column, resample, repair_rates == "by_round", rp.MAX_REPAIRS, rp.BUDGET)
                model, seconds = train(spec, mode, timesteps, n_envs, train_seed + fold)
                training.append({"fold": fold, "column": column, "seconds": seconds})
                for q in test:
                    problem = recording[q]
                    controller = PPOController(model, spec, mode, len(problem["attempts"]) - 1)
                    for start in range(len(problem["attempts"])):
                        for sample in rp.samples(problem):
                            result["episodes"][(column, "ppo")][q].append(rp.replay_episode(
                                problem, start, sample, "ppo", controller, spec.priors, column, Path(tmp)))
    result["training"] = training
    result["planner"] = planner
    return result


def add_ppo_differences(summary: dict, result: dict, recording: dict) -> None:
    table = {(c, p): rp.per_problem(eps) for (c, p), eps in result["episodes"].items()}
    ids = sorted(recording)
    for g in summary.values():
        for column, col in g["columns"].items():
            for base in (result["planner"], "pomdp", "best_baseline"):
                if (column, base) in table:
                    d = {q: table[(column, "ppo")][q]["utility"] - table[(column, base)][q]["utility"] for q in ids}
                    col["utility_differences"][f"ppo - {base}"] = rp.boot_mean(d, ids)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--datasets", nargs="+", choices=sorted(rp.DATASETS), required=True)
    ap.add_argument("--columns", nargs="+", choices=rp.COLUMNS, required=True)
    ap.add_argument("--observation", choices=MODES, required=True)
    ap.add_argument("--repair-rates", choices=("pooled", "by_round"), required=True)
    ap.add_argument("--resample", choices=("on", "off"), required=True)
    ap.add_argument("--timesteps", type=int, default=200_000)
    ap.add_argument("--folds", type=int, default=rp.FOLDS)
    ap.add_argument("--train-seed", type=int, default=0, help="PPO seed (fold k uses train_seed + k); folds stay fixed")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        recording = rp.build_recording(name, args.out)
        checks = rp.recording_checks(recording, name)
        result = replay_with_ppo(recording, args.columns, args.observation, args.repair_rates,
                                 args.resample == "on", args.timesteps, args.folds, train_seed=args.train_seed)
        summary = rp.summarize(result, recording, {"all": sorted(recording)})
        add_ppo_differences(summary, result, recording)
        payload = {"dataset": name, "checks": checks, "settings": {k: str(v) if isinstance(v, Path) else v
                                                                    for k, v in vars(args).items()},
                   "planner_compared": result["planner"], "training": result["training"],
                   "training_seconds_total": float(np.sum([t["seconds"] for t in result["training"]])),
                   "fits": result["fits"], "summary": summary}
        stem = f"replay_ppo_{name}_{args.observation}_{args.repair_rates}_resample-{args.resample}_seed{args.train_seed}"
        (args.out / f"{stem}.json").write_text(json.dumps(payload, indent=1) + "\n")
        report = rp.text_report(summary, result["fits"], checks)
        (args.out / f"{stem}.txt").write_text(report)
        print(report)


if __name__ == "__main__":
    main()

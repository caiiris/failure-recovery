"""PPO in E1's fitted model (E7 on E1): a small grid, selection by PPO's own return, then a
comparison with E1's policies in the same model.

  .venv/bin/python -m repro.rl.train_e1_ppo --fit repro/experiments/2026-12-05_R5_e1_full_32b/fit_hec/fold_0.json \\
      --give-up 25 --observation belief --out repro/experiments/<run>/hec_fold0_g25

Protocol (fixed before any run, 2026-12-06):
  - discount 1.0: the objective (E1's utility) is undiscounted over at most 7 actions;
  - grid: entropy bonus x training steps (checkpoints of one run per seed) x seeds; other
    hyperparameters are sb3-contrib's defaults;
  - selection: the grid point with the highest mean PPO utility over seeds, in the training
    fold's model, on episodes 10^6 + i. E1's planners are not run before the selection is written;
  - comparison: the selected PPO models and E1's policies on new episodes (2 x 10^6 + i), the same
    draws for every policy. In-model, so it checks training; held-out results come separately.
Everything (every grid point and seed, training times) goes into grid.json and run.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from repro.adapters.all_actions import RULES
from repro.rl.e1_env import MODES, E1Env, E1Spec, controller_chooser, model_chooser, simulate

COMPARED = RULES + ("one_step_voi", "pomdp")
SELECT_SEED, COMPARE_SEED = 10**6, 2 * 10**6


def train_with_checkpoints(spec: E1Spec, mode: str, steps: list[int], ent_coef: float, seed: int, n_envs: int,
                           eval_episodes: int, out: Path) -> list[dict]:
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.env_util import make_vec_env
    env = make_vec_env(lambda: E1Env(spec, mode), n_envs=n_envs, seed=seed)
    model = MaskablePPO("MlpPolicy", env, seed=seed, verbose=0, device="cpu", gamma=1.0, ent_coef=ent_coef)
    rows, done, seconds = [], 0, 0.0
    for target in steps:
        start = time.perf_counter()
        model.learn(total_timesteps=target - done, reset_num_timesteps=done == 0)
        seconds += time.perf_counter() - start
        done = target
        path = out / f"ent{ent_coef}_seed{seed}_{target}.zip"
        model.save(path)
        r = simulate(spec, model_chooser(model, mode), eval_episodes, SELECT_SEED, mode)
        rows.append({"ent_coef": ent_coef, "seed": seed, "steps": target, "training_seconds": seconds,
                     "model": str(path), **{k: r[k] for k in ("utility", "ci95", "correct_submitted", "gave_up",
                                                               "model_calls", "asks", "tests")}})
        print(f"  ent {ent_coef:<5} seed {seed} {target:>8} steps  {seconds:6.0f} s  utility {r['utility']:7.2f}"
              f"  correct {100 * r['correct_submitted']:4.1f}%  gave up {100 * r['gave_up']:4.1f}%"
              f"  calls {r['model_calls']:.2f}  asks {r['asks']:.2f}", flush=True)
    return rows


def select(rows: list[dict]) -> dict:
    groups = {}
    for r in rows:
        groups.setdefault((r["ent_coef"], r["steps"]), []).append(r)
    table = [{"ent_coef": e, "steps": s, "mean_utility": float(np.mean([r["utility"] for r in g])),
              "seeds": [r["seed"] for r in g], "utilities": [r["utility"] for r in g]}
             for (e, s), g in sorted(groups.items())]
    best = max(table, key=lambda t: (t["mean_utility"], -t["steps"], -t["ent_coef"]))
    return {"table": table, "selected": best}


def paired(a, b) -> dict:
    d = np.asarray(a) - np.asarray(b)
    half = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    return {"est": float(d.mean()), "lo": float(d.mean() - half), "hi": float(d.mean() + half)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", type=Path, required=True, help="R5 fit_<set>/fold_k.json")
    ap.add_argument("--give-up", type=float, required=True, help="G in paper units (0, 25, 50)")
    ap.add_argument("--observation", choices=MODES, required=True)
    ap.add_argument("--user-share", type=float, default=1.0, help="share of tasks with a user (1.0 in R5)")
    ap.add_argument("--ent-coefs", type=float, nargs="+", default=[0.0, 0.01, 0.05])
    ap.add_argument("--steps", type=int, nargs="+", default=[200_000, 1_000_000])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--eval-episodes", type=int, default=20_000)
    ap.add_argument("--train-only", action="store_true", help="train and write grid rows, no selection")
    ap.add_argument("--rows-from", type=Path, nargs="+", help="grid.json files of --train-only runs: select and compare")
    ap.add_argument("--torch-threads", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    import torch
    torch.set_num_threads(args.torch_threads)
    args.out.mkdir(parents=True, exist_ok=True)
    spec = E1Spec.from_fit(args.fit, args.give_up, args.user_share)
    steps = sorted(args.steps)

    rows = []
    if args.rows_from:
        for path in args.rows_from:
            rows += json.loads(path.read_text())["rows"]
    else:
        for ent in args.ent_coefs:
            for seed in args.seeds:
                rows += train_with_checkpoints(spec, args.observation, steps, ent, seed, args.n_envs,
                                               args.eval_episodes, args.out)
    if args.train_only:
        (args.out / "grid.json").write_text(json.dumps({"settings": {k: str(v) if isinstance(v, Path) else v
                                                                     for k, v in vars(args).items()}, "rows": rows}, indent=1) + "\n")
        return
    choice = select(rows)
    grid = {"settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "rows": rows, **choice, "total_training_seconds": sum(
                max(r["training_seconds"] for r in rows if (r["ent_coef"], r["seed"]) == key)
                for key in {(r["ent_coef"], r["seed"]) for r in rows})}
    (args.out / "grid.json").write_text(json.dumps(grid, indent=1, default=str) + "\n")
    sel = choice["selected"]
    print(f"selected: ent {sel['ent_coef']}, {sel['steps']} steps, mean PPO utility {sel['mean_utility']:.2f} "
          f"(seeds {sel['utilities']})", flush=True)

    from sb3_contrib import MaskablePPO
    results = {}
    for r in rows:
        if (r["ent_coef"], r["steps"]) == (sel["ent_coef"], sel["steps"]):
            model = MaskablePPO.load(r["model"], device="cpu")
            results[f"ppo_seed{r['seed']}"] = simulate(spec, model_chooser(model, args.observation),
                                                       args.eval_episodes, COMPARE_SEED, args.observation, True)
    for p in COMPARED:
        start = time.perf_counter()
        results[p] = simulate(spec, controller_chooser(spec, p), args.eval_episodes, COMPARE_SEED,
                              args.observation, True)
        results[p]["seconds"] = time.perf_counter() - start
    for name, r in results.items():
        if name != "pomdp":
            r["minus_pomdp"] = paired(r["returns"], results["pomdp"]["returns"])
    for r in results.values():
        r.pop("returns")
    run = {**grid, "comparison": results, "spec": {"source": spec.source, "give_up_penalty": spec.give_up_penalty,
                                                    "user_share": spec.user_share, "human_cost": spec.human_cost,
                                                    "rates": spec.rates}}
    (args.out / "run.json").write_text(json.dumps(run, indent=1, default=str) + "\n")
    for name, r in results.items():
        d = r.get("minus_pomdp")
        print(f"  {name:16s} utility {r['utility']:7.2f}  correct {100 * r['correct_submitted']:4.1f}%"
              f"  gave up {100 * r['gave_up']:4.1f}%  calls {r['model_calls']:.2f}  asks {r['asks']:.2f}"
              + (f"  minus POMDP {d['est']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]" if d else ""))


if __name__ == "__main__":
    main()

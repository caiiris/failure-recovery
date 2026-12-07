"""Model-free PPO on R5's real episodes (E7): train on four folds' recorded paths, select by PPO's
own return on them, compare on the held-out fold with E1's POMDP and its best rule.

  .venv/bin/python -m repro.rl.train_tape_ppo --dataset hec --fold 0 --give-up 25 --out <dir>

Protocol (as repro/rl/train_e1_ppo.py, fixed before any run, 2026-12-06):
  - discount 1.0; grid entropy {0, 0.01, 0.05} x steps {200k, 1M} (checkpoints) x seeds {0, 1, 2};
  - selection: highest mean utility over seeds on the training folds' (task, repeat) trees, each
    played once deterministically; the held-out fold is not read before the selection is written;
  - comparison on the held-out fold: the selected models against the POMDP's and the rules'
    recorded episodes on the same (task, repeat); the baseline rule is the one with the best mean on
    the training folds (E1's primary comparison). Intervals cluster by problem.
  - off_tape: how often PPO, choosing among every action the controller allows (no tape mask),
    picks one no recorded episode took; it bounds what a live evaluation would add.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from repro.adapters.all_actions import RULES
from repro.rl.e1_env import E1Env, E1Spec
from repro.rl.tape_env import TapeEnv, build_trees, load_episodes, play, rule_on_training

R5 = Path("repro/experiments/2026-12-05_R5_e1_full_32b")


def setup(dataset: str, fold: int):
    episodes = load_episodes(R5 / f"eval/episodes_{dataset}.jsonl.gz")
    problem = {(e["task_id"], int(e["repeat"])): e["problem_id"] for e in episodes}
    trees, folds = build_trees(episodes)
    train = [t for k, t in sorted(trees.items()) if folds[k] != fold]
    test = [t for k, t in sorted(trees.items()) if folds[k] == fold]
    spec = E1Spec.from_fit(R5 / f"fit_{dataset}/fold_{fold}.json", 0.0, 1.0)
    return train, test, spec, problem


def train_with_checkpoints(train, spec, g, steps, ent_coef, seed, n_envs, out: Path) -> list[dict]:
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.env_util import make_vec_env
    env = make_vec_env(lambda: TapeEnv(train, spec, g), n_envs=n_envs, seed=seed)
    model = MaskablePPO("MlpPolicy", env, seed=seed, verbose=0, device="cpu", gamma=1.0, ent_coef=ent_coef)
    rows, done, seconds = [], 0, 0.0
    for target in steps:
        start = time.perf_counter()
        model.learn(total_timesteps=target - done, reset_num_timesteps=done == 0)
        seconds += time.perf_counter() - start
        done = target
        path = out / f"ent{ent_coef}_seed{seed}_{target}.zip"
        model.save(path)
        u = float(np.mean([r["utility"] for r in play(train, spec, g, model)]))
        rows.append({"ent_coef": ent_coef, "seed": seed, "steps": target, "training_seconds": seconds,
                     "train_utility": u, "model": str(path)})
        print(f"  ent {ent_coef:<5} seed {seed} {target:>8} steps  {seconds:6.0f} s  training-fold utility {u:7.2f}",
              flush=True)
    return rows


def clustered(diff: dict, problem: dict) -> dict:
    """Mean difference over (task, repeat) with a 95% interval clustered by problem."""
    by = defaultdict(list)
    for key, d in diff.items():
        by[problem[key]].append(d)
    n = sum(len(v) for v in by.values())
    mean = sum(sum(v) for v in by.values()) / n
    resid = np.array([sum(x - mean for x in v) for v in by.values()])
    se = np.sqrt(len(by) / (len(by) - 1) * (resid ** 2).sum()) / n
    return {"est": float(mean), "lo": float(mean - 1.96 * se), "hi": float(mean + 1.96 * se), "problems": len(by)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["hec", "lcb_user"], required=True)
    ap.add_argument("--fold", type=int, required=True, help="held-out fold")
    ap.add_argument("--give-up", type=float, required=True)
    ap.add_argument("--ent-coefs", type=float, nargs="+", default=[0.0, 0.01, 0.05])
    ap.add_argument("--steps", type=int, nargs="+", default=[200_000, 1_000_000])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--torch-threads", type=int, default=2)
    ap.add_argument("--train-only", action="store_true")
    ap.add_argument("--rows-from", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    import torch
    torch.set_num_threads(args.torch_threads)
    args.out.mkdir(parents=True, exist_ok=True)
    train, test, spec, problem = setup(args.dataset, args.fold)
    g = args.give_up

    rows = []
    if args.rows_from:
        for p in args.rows_from:
            rows += json.loads(p.read_text())["rows"]
    else:
        for ent in args.ent_coefs:
            for seed in args.seeds:
                rows += train_with_checkpoints(train, spec, g, sorted(args.steps), ent, seed, args.n_envs, args.out)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    if args.train_only:
        (args.out / "grid.json").write_text(json.dumps({"settings": settings, "rows": rows}, indent=1, default=str) + "\n")
        return

    groups = defaultdict(list)
    for r in rows:
        groups[(r["ent_coef"], r["steps"])].append(r)
    table = [{"ent_coef": e, "steps": s, "mean_train_utility": float(np.mean([r["train_utility"] for r in v])),
              "train_utilities": [r["train_utility"] for r in v]} for (e, s), v in sorted(groups.items())]
    sel = max(table, key=lambda t: (t["mean_train_utility"], -t["steps"], -t["ent_coef"]))
    print(f"selected: ent {sel['ent_coef']}, {sel['steps']} steps, mean training-fold utility "
          f"{sel['mean_train_utility']:.2f} ({[round(u, 2) for u in sel['train_utilities']]})", flush=True)

    from sb3_contrib import MaskablePPO
    controller_legal = lambda env: E1Env.legal(env)  # noqa: E731  every action the controller allows
    rule = rule_on_training(train, g)
    keys = [t.key for t in test]
    rec = lambda policy: {t.key: t.recorded[(policy, g)] for t in test}  # noqa: E731
    pomdp = rec("pomdp")
    results = {}
    for r in groups[(sel["ent_coef"], sel["steps"])]:
        model = MaskablePPO.load(r["model"], device="cpu")
        played = play(test, spec, g, model, controller_legal)
        u = {p["key"]: p["utility"] for p in played}
        results[f"ppo_seed{r['seed']}"] = {
            "utility": float(np.mean(list(u.values()))), "minus_pomdp": clustered({k: u[k] - pomdp[k] for k in keys}, problem),
            "minus_rule": clustered({k: u[k] - rec(rule)[k] for k in keys}, problem),
            "off_tape_share": float(np.mean([p["off_tape_step"] is not None for p in played])),
            "same_as_pomdp_path": None}
    for policy in RULES + ("one_step_voi", "pomdp"):
        if (policy, g) in test[0].recorded:
            u = rec(policy)
            results[policy] = {"utility": float(np.mean(list(u.values())))}
            if policy != "pomdp":
                results[policy]["minus_pomdp"] = clustered({k: u[k] - pomdp[k] for k in keys}, problem)
    run = {"settings": settings, "rows": rows, "table": table, "selected": sel, "rule_from_training": rule,
           "n_train_trees": len(train), "n_test_trees": len(test), "comparison": results,
           "total_training_seconds": sum(max(r["training_seconds"] for r in v if r["seed"] == s)
                                         for e in {r["ent_coef"] for r in rows}
                                         for s in {r["seed"] for r in rows}
                                         for v in [[r for r in rows if r["ent_coef"] == e]])}
    (args.out / "run.json").write_text(json.dumps(run, indent=1, default=str) + "\n")
    print(f"held-out fold {args.fold}: {len(test)} (task, repeat); rule chosen on training folds: {rule}")
    for name, r in results.items():
        line = f"  {name:16s} utility {r['utility']:7.2f}"
        if "minus_pomdp" in r:
            d = r["minus_pomdp"]
            line += f"  minus POMDP {d['est']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]"
        if "minus_rule" in r:
            d = r["minus_rule"]
            line += f"  minus {rule} {d['est']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]"
        if "off_tape_share" in r:
            line += f"  would leave the tape {100 * r['off_tape_share']:.1f}%"
        print(line)


if __name__ == "__main__":
    main()

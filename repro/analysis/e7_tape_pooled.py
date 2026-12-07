"""Pooled held-out comparison for model-free E7 (A24): PPO selected per fold, the lookup table
(policy iteration over observations on the same training trees), E1's POMDP and the rule chosen on
the training folds, over every held-out (task, repeat) of the five folds; intervals clustered by
problem.

  .venv/bin/python -m repro.analysis.e7_tape_pooled --dataset hec --give-up 25 \\
      --runs repro/experiments/2026-12-06_A24_e7_ppo_in_e1_model/tape --out <json>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from repro.rl.tape_env import node_table, play, play_table, table_policy_iteration
from repro.rl.train_tape_ppo import clustered, setup


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["hec", "lcb_user"], required=True)
    ap.add_argument("--give-up", type=float, required=True)
    ap.add_argument("--runs", type=Path, required=True, help="folder with <dataset>_g<G>_fold<k>/run.json")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    from sb3_contrib import MaskablePPO
    g, tag = args.give_up, f"{args.dataset}_g{int(args.give_up)}"
    pomdp, rule, table, ppo, problem, folds = {}, {}, {}, {}, {}, []
    table_seconds = 0.0
    for f in range(5):
        train, test, spec, prob = setup(args.dataset, f)
        problem.update(prob)
        run = json.loads((args.runs / f"{tag}_fold{f}" / "run.json").read_text())
        sel = run["selected"]
        for t in test:
            pomdp[t.key], rule[t.key] = t.recorded[("pomdp", g)], t.recorded[(run["rule_from_training"], g)]
        start = time.perf_counter()
        nodes = node_table(train, spec, g)
        policy, history = table_policy_iteration(nodes, [i for i, n in enumerate(nodes) if n["prefix"] == ()])
        table_seconds += time.perf_counter() - start
        table.update({p["key"]: p["utility"] for p in play_table(policy, test, spec, g)})
        for r in run["rows"]:
            if (r["ent_coef"], r["steps"]) == (sel["ent_coef"], sel["steps"]):
                model = MaskablePPO.load(r["model"], device="cpu")
                for p in play(test, spec, g, model):
                    ppo.setdefault(p["key"], []).append(p["utility"])
        folds.append({"fold": f, "selected": sel, "rule": run["rule_from_training"],
                      "observations": len({n["obs"] for n in nodes}), "table_training_history": history})
    keys = sorted(pomdp)
    mean_ppo = {k: float(np.mean(ppo[k])) for k in keys}
    out = {"dataset": args.dataset, "give_up": g, "n": len(keys), "folds": folds, "table_seconds": table_seconds,
           "utility": {name: float(np.mean([d[k] for k in keys])) for name, d in
                       (("pomdp", pomdp), ("rule", rule), ("table", table), ("ppo", mean_ppo))}}
    for name, d in (("ppo", mean_ppo), ("table", table), ("rule", rule)):
        out[f"{name}_minus_pomdp"] = clustered({k: d[k] - pomdp[k] for k in keys}, problem)
    out["ppo_minus_rule"] = clustered({k: mean_ppo[k] - rule[k] for k in keys}, problem)
    out["ppo_minus_table"] = clustered({k: mean_ppo[k] - table[k] for k in keys}, problem)
    out["ppo_same_as_pomdp"] = float(np.mean([abs(mean_ppo[k] - pomdp[k]) < 1e-9 for k in keys]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    u = out["utility"]
    print(f"{tag}: {len(keys)} held-out (task, repeat)  POMDP {u['pomdp']:.2f}  PPO {u['ppo']:.2f}  table {u['table']:.2f}  "
          f"rule {u['rule']:.2f}  (table fit {table_seconds:.1f} s)")
    for name in ("ppo_minus_pomdp", "table_minus_pomdp", "rule_minus_pomdp", "ppo_minus_rule", "ppo_minus_table"):
        d = out[name]
        print(f"  {name:18s} {d['est']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]")
    print(f"  PPO (mean of seeds) has the POMDP's utility on {100 * out['ppo_same_as_pomdp']:.0f}% of episodes")


if __name__ == "__main__":
    main()

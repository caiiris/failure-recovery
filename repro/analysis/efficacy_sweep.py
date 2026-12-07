"""Does planning pay more when recovery works better? A synthetic sweep in E1's fitted model.

  .venv/bin/python -m repro.analysis.efficacy_sweep --out <folder>/eval [--episodes 20000]

The world is E1's model with one fold's fitted rates (`repro.rl.e1_env`, as for PPO), with every
repair and ask success rate multiplied by a factor (1, 1.5, 2, 3, 4; capped at 0.95): plain[k],
ask_first, ask_later, repair_after_pass and the constant rates. Fresh attempts, the prior and the
false-pass rates are unchanged. The POMDP plans with the true (scaled) rates.

Comparator: the best member of the rule family of `review_checks` (23 rules, plus giving up at
once), chosen on `--episodes` simulated episodes and scored on as many others, so the choice does
not profit from the evaluation draws. Every policy is scored on the same evaluation draws (episode
i uses seed + i), and the POMDP minus the rule is a paired difference with a normal 95% interval.

This is the model's prediction of what better repair and asking would do, not a measurement.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from repro.analysis.review_checks import SUCCESS, FamilyController, capped, extended_family, family
from repro.rl.e1_env import E1Spec, controller_chooser, simulate

ROOT = Path(__file__).resolve().parents[2]
R5 = ROOT / "repro/experiments/2026-12-05_R5_e1_full_32b"
FACTORS = (1.0, 1.5, 2.0, 3.0, 4.0)
GIVE_UP = (0.0, 25.0, 50.0)
SETS = ("hec", "lcb_user")
SELECT_SEED, EVAL_SEED = 10_000_000, 20_000_000


def scaled_spec(short: str, fold: int, factor: float, g: float) -> E1Spec:
    spec = E1Spec.from_fit(R5 / f"fit_{short}" / f"fold_{fold}.json", g, user_share=1.0)
    rates = dict(spec.rates)
    for f in SUCCESS:
        if f == "resample_success":
            continue
        rates[f] = tuple(capped(v * factor) for v in rates[f]) if f == "plain" else capped(rates[f] * factor)
    return replace(spec, rates=rates)


def rule_chooser(spec: E1Spec, rule):
    controllers = {u: FamilyController(rule, spec.priors(u), u, spec.rates) for u in (False, True)}

    def choose(env):
        c = controllers[env.has_user]
        c.taken = []
        env.prepare(c)
        return c.choose(**env.state())
    return choose


def give_up_now(env):
    return "give_up"


def run(job) -> dict:
    short, fold, factor, g, episodes, extended = job
    spec = scaled_spec(short, fold, factor, g)
    rules = {r.name: rule_chooser(spec, r) for r in (extended_family() if extended else family())}
    rules["give_up_now"] = give_up_now
    selection = {name: simulate(spec, choose, episodes, SELECT_SEED)["utility"] for name, choose in rules.items()}
    best = max(sorted(selection), key=selection.get)
    pomdp = simulate(spec, controller_chooser(spec, "pomdp"), episodes, EVAL_SEED, keep_returns=True)
    rule = simulate(spec, rules[best], episodes, EVAL_SEED, keep_returns=True)
    diff = np.asarray(pomdp.pop("returns")) - np.asarray(rule.pop("returns"))
    half = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
    top = sorted(selection, key=lambda k: -selection[k])[:3]
    return {"set": short, "fold": fold, "factor": factor, "give_up": g, "episodes": episodes, "extended": extended,
            "rates": {k: spec.rates[k] for k in ("plain", "ask_first", "ask_later")},
            "pomdp": pomdp, "best_rule": best, "best_rule_eval": rule,
            "pomdp_minus_best_rule": {"mean": round(float(diff.mean()), 3), "lo": round(float(diff.mean() - half), 3),
                                      "hi": round(float(diff.mean() + half), 3)},
            "selection_top3": {k: round(selection[k], 3) for k in top}}


def render(results: list[dict]) -> str:
    r0 = results[0]
    lines = [f"POMDP minus the best rule of the {'extended ' if r0['extended'] else ''}family (chosen on separate draws), "
             f"E1's fitted model, fold {r0['fold']},",
             "repair and ask success rates x factor. Paper units; paired, normal 95% interval.", ""]
    for short in SETS:
        lines.append(f"== {short}")
        for g in GIVE_UP:
            for r in [x for x in results if x["set"] == short and x["give_up"] == g]:
                d = r["pomdp_minus_best_rule"]
                lines.append(f"  G={g:<3g} x{r['factor']:<4g} p1 {r['rates']['plain'][0]:.2f} a1 {r['rates']['ask_first']:.2f}  "
                             f"POMDP {r['pomdp']['utility']:6.2f}  best rule {r['best_rule_eval']['utility']:6.2f} "
                             f"({r['best_rule']})  diff {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]  "
                             f"POMDP calls {r['pomdp']['model_calls']:.2f} asks {r['pomdp']['asks']:.2f}")
            lines.append("")
    return "\n".join(lines) + "\n"


def plot(results: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(SETS), figsize=(9, 3.4), sharey=True)
    for ax, short in zip(axes, SETS):
        for g, marker in zip(GIVE_UP, "osd"):
            rs = sorted([x for x in results if x["set"] == short and x["give_up"] == g], key=lambda x: x["factor"])
            f = [x["factor"] for x in rs]
            m = np.array([x["pomdp_minus_best_rule"]["mean"] for x in rs])
            lo = np.array([x["pomdp_minus_best_rule"]["lo"] for x in rs])
            hi = np.array([x["pomdp_minus_best_rule"]["hi"] for x in rs])
            ax.errorbar(f, m, yerr=[m - lo, hi - m], marker=marker, capsize=3, label=f"G = {g:g}")
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xlabel("repair and ask success rates x factor")
        ax.set_title({"hec": "HumanEvalComm rates", "lcb_user": "LiveCodeBench rates"}[short], fontsize=9)
    axes[0].set_ylabel("POMDP minus best rule (utility)")
    axes[0].legend(fontsize=8)
    fig.savefig(path, dpi=160, bbox_inches="tight")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=20000)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--extended", action="store_true", help="add the blind-submit twins to the family")
    args = parser.parse_args()
    jobs = [(s, args.fold, f, g, args.episodes, args.extended) for s in SETS for f in FACTORS for g in GIVE_UP]
    with ProcessPoolExecutor(max_workers=args.workers or os.cpu_count()) as pool:
        results = list(pool.map(run, jobs))
    args.out.mkdir(parents=True, exist_ok=True)
    name = "efficacy_sweep" + (f"_fold{args.fold}" if args.fold else "") + ("_extended" if args.extended else "")
    (args.out / f"{name}.json").write_text(json.dumps(results, indent=1))
    text = render(results)
    (args.out / f"{name}.txt").write_text(text)
    plot(results, args.out / f"{name}.png")
    print(text)


if __name__ == "__main__":
    main()

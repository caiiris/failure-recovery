"""E2's joint table and E5's regime map, from repro.analysis.cost_replay's per-problem sums.

  .venv/bin/python -m repro.analysis.cost_tables e2 --replay <eval>/replay_{hec,lcb_user}_e2.json.gz --out <eval>
  .venv/bin/python -m repro.analysis.cost_tables e5 --replay <eval>/replay_{hec,lcb_user}_e5.json.gz --out <eval>

As e1_summary: a problem's value is the mean over its episodes (task variants and repeats), each
number is the mean over problems with a 95% percentile bootstrap over problems (B = 10,000), and a
difference is taken per problem on the same episodes. Planner episodes off the tape are bounded,
not scored (cost_replay); a cell that has any is reported by its bounds and has no interval.

  fixed rules  E1's rules, give_up_now and the paper's heuristics that verify once (FIXED). The comparator
               "best fixed rule" is cross-fitted as in R5: for each fold, the fixed rule with the
               highest mean utility on the other folds' problems, scored on that fold.
  E2           every method at the three cost columns (Tara's, paper fast, paper slow) and G = 0, 25,
               50, each minus the POMDP; on LCB also the post-release problems alone.
  E5           over C_ver x C_gen (test 2, rollback 2.75, human 6.5) at each G: the method with the
               highest mean utility (ORACLE methods are left out: E1 has no second verification),
               and the POMDP minus the best fixed rule.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from repro.adapters.all_actions import RULES
from repro.analysis.cost_replay import (COLUMNS, E5_GEN, E5_VER, GIVE_UP_NOW, ORACLE, PAPER_BAYES,
                                        PAPER_HEURISTICS, Point)

BOOT, SEED = 10000, 238
FIXED = tuple(RULES) + (GIVE_UP_NOW,) + tuple(h for h in PAPER_HEURISTICS if h not in ORACLE)
PLANNERS = ("pomdp", "one_step_voi") + PAPER_BAYES
ORDER = FIXED + ORACLE + PLANNERS
MAIN = "pomdp"
BEST = "best_fixed_rule"
LABEL = {"hec": "HumanEvalComm", "lcb_user": "LiveCodeBench (user set)", "lcb_user_post": "LiveCodeBench, post-release"}


def load(path: Path) -> dict:
    with gzip.open(path, "rt") as handle:
        return json.load(handle)


def means(data: dict, policy: str, point: str, g: float, problems=None) -> dict | None:
    """problem -> (utility low, utility high, correct and submitted, submitted, off-tape share)."""
    cell = data["cells"].get(f"{policy}|{point}|{g:g}")
    if cell is None:
        return None
    out = {}
    for problem, (n, off, lo, hi, cs, sub) in cell.items():
        if problems is None or problem in problems:
            scored = n - off
            out[problem] = (lo / n, hi / n, cs / scored if scored else np.nan, sub / scored if scored else np.nan,
                            off / n)
    return out


def boot(values: dict, rng) -> dict:
    keys = sorted(values)
    v = np.array([values[k] for k in keys], dtype=float)
    draws = v[rng.integers(0, len(v), size=(BOOT, len(v)))].mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"mean": round(float(v.mean()), 3), "lo": round(float(lo), 3), "hi": round(float(hi), 3), "n_problems": len(v)}


def summary(m: dict, rng) -> dict:
    off = float(np.mean([x[4] for x in m.values()]))
    out = {"off_tape_share": round(off, 4)}
    if off == 0:
        out["utility"] = boot({k: x[0] for k, x in m.items()}, rng)
        out["correct_submitted"] = boot({k: x[2] for k, x in m.items()}, rng)
        out["submitted"] = boot({k: x[3] for k, x in m.items()}, rng)
    else:
        out["utility_bounds"] = [round(float(np.mean([x[0] for x in m.values()])), 3),
                                 round(float(np.mean([x[1] for x in m.values()])), 3)]
    return out


def best_fixed(data: dict, point: str, g: float, problems=None) -> tuple[dict, dict]:
    """Per problem, the cross-fitted best fixed rule's utility, and the rule chosen for each fold."""
    fold_of = data["fold_of_problem"]
    fixed = {r: means(data, r, point, g, problems) for r in FIXED}
    out, chosen = {}, {}
    for fold in sorted(set(fold_of.values())):
        def train_mean(rule):
            return np.mean([x[0] for p, x in fixed[rule].items() if fold_of[p] != fold])
        rule = max(FIXED, key=train_mean)
        chosen[str(fold)] = rule
        for p, x in fixed[rule].items():
            if fold_of[p] == fold:
                out[p] = x
    return out, chosen


def difference(a: dict, b: dict, rng) -> dict:
    common = sorted(set(a) & set(b))
    if all(a[p][4] == 0 and b[p][4] == 0 for p in common):
        return boot({p: a[p][0] - b[p][0] for p in common}, rng)
    return {"bounds": [round(float(np.mean([a[p][0] - b[p][1] for p in common])), 3),
                       round(float(np.mean([a[p][1] - b[p][0] for p in common])), 3)], "n_problems": len(common)}


def fmt(x: dict | None, key: str = "utility", scale: float = 1.0) -> str:
    if x is None:
        return "-"
    if "bounds" in x:
        return f"[{x['bounds'][0]:.1f} to {x['bounds'][1]:.1f}] (bounds)"
    if key in x:
        x = x[key]
    elif "utility_bounds" in x:
        lo, hi = x["utility_bounds"]
        return f"[{lo:.1f} to {hi:.1f}] (bounds)"
    s = scale
    return f"{s * x['mean']:.1f} [{s * x['lo']:.1f}, {s * x['hi']:.1f}]" if s != 1 else \
        f"{x['mean']:.1f} [{x['lo']:.1f}, {x['hi']:.1f}]"


# ---------------------------------------------------------------- E2

def e2(datasets: dict) -> tuple[dict, str]:
    result, lines = {}, []
    sets = dict(datasets)
    if "lcb_user" in datasets:
        sets["lcb_user_post"] = datasets["lcb_user"]
    for name, data in sets.items():
        problems = None
        if name == "lcb_user_post":
            problems = {p for p, s in data["stratum_of_problem"].items() if s.startswith("post")}
        result[name] = {}
        for column, point in COLUMNS.items():
            for g in data["give_up"]:
                rng = np.random.default_rng(SEED)
                key = f"{column}_G{g:g}"
                main = means(data, MAIN, point.name, g, problems)
                best, chosen = best_fixed(data, point.name, g, problems)
                rows = {}
                for policy in ORDER:
                    m = means(data, policy, point.name, g, problems)
                    rows[policy] = {**summary(m, rng), "minus_pomdp": difference(m, main, rng)} if policy != MAIN \
                        else summary(m, rng)
                rows[BEST] = {**summary(best, rng), "chosen_by_fold": chosen,
                              "pomdp_minus": difference(main, best, rng)}
                result[name][key] = {"point": point.name, "give_up": g, "policies": rows}
                n = len(main)
                lines.append(f"== {LABEL[name]}, {column} ({point.name}), G = {g:g}, {n} problems")
                lines.append(f"  {'policy':22s} {'utility':24s} {'correct & submitted (%)':26s} {'minus pomdp':24s}")
                for policy in ORDER + (BEST,):
                    r = rows[policy]
                    diff = r.get("minus_pomdp")
                    lines.append(f"  {policy + (' *' if policy in ORACLE else ''):22s} {fmt(r):24s} "
                                 f"{fmt(r, 'correct_submitted', 100):26s} {fmt(diff) if diff else '':24s}")
                lines.append(f"  pomdp - best fixed rule: {fmt(rows[BEST]['pomdp_minus'])}; chosen by fold: "
                             f"{sorted(set(chosen.values()))}")
                lines.append("")
    lines.append("* verifies more than once (a verifier that reveals correctness); not available to E1's policies")
    return result, "\n".join(lines) + "\n"


# ---------------------------------------------------------------- E5

def e5(datasets: dict) -> tuple[dict, str]:
    result, lines = {}, []
    for name, data in datasets.items():
        result[name] = {}
        for g in data["give_up"]:
            grid = {}
            for v in E5_VER:
                for c in E5_GEN:
                    point = Point(v, c).name
                    rng = np.random.default_rng(SEED)
                    m = {pol: means(data, pol, point, g) for pol in FIXED + PLANNERS}
                    scored = {pol: float(np.mean([x[0] for x in mm.values()])) for pol, mm in m.items()
                              if all(x[4] == 0 for x in mm.values())}
                    unscored = sorted(set(m) - set(scored))
                    ranking = sorted(scored, key=lambda pol: -scored[pol])
                    best, chosen = best_fixed(data, point, g)
                    winner, second = ranking[0], ranking[1]
                    grid[f"{v:g}|{c:g}"] = {
                        "winner": winner, "winner_utility": round(scored[winner], 3), "second": second,
                        "winner_minus_second": difference(m[winner], m[second], rng),
                        "pomdp_minus_best_fixed": difference(m[MAIN], best, rng), "best_fixed_by_fold": chosen,
                        "unscored": unscored, "utility": {pol: round(u, 3) for pol, u in scored.items()}}
            result[name][f"G{g:g}"] = grid
            lines.append(f"== {LABEL[name]}, G = {g:g}: winner (point estimate) and pomdp - best fixed rule")
            lines.append("  C_ver \\ C_gen " + "".join(f"{c:>40g}" for c in E5_GEN))
            for v in E5_VER:
                cells = []
                for c in E5_GEN:
                    x = grid[f"{v:g}|{c:g}"]
                    d = x["pomdp_minus_best_fixed"]
                    mark = "" if "bounds" in d else ("+" if d["lo"] > 0 else "-" if d["hi"] < 0 else "=")
                    cells.append(f"{x['winner']:>16s} {fmt(d):>20s}{mark:>2s}")
                lines.append(f"  {v:>12g} " + "  ".join(cells))
            lines.append("")
    lines.append("+ / - : pomdp above / below the best fixed rule with a 95% interval excluding 0; = : not resolved")
    return result, "\n".join(lines) + "\n"


def plot_e5(result: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    sets = list(result)
    gs = list(result[sets[0]])
    fig, axes = plt.subplots(len(sets), len(gs), figsize=(4.6 * len(gs), 4.2 * len(sets)), squeeze=False)
    fig.subplots_adjust(hspace=0.35)
    for i, name in enumerate(sets):
        for j, g in enumerate(gs):
            ax = axes[i][j]
            grid = result[name][g]
            z = np.full((len(E5_VER), len(E5_GEN)), np.nan)
            for a, v in enumerate(E5_VER):
                for b, c in enumerate(E5_GEN):
                    d = grid[f"{v:g}|{c:g}"]["pomdp_minus_best_fixed"]
                    if "mean" in d:
                        z[a, b] = d["mean"]
            image = ax.imshow(z, cmap="RdBu", norm=TwoSlopeNorm(0, vmin=-6, vmax=6), aspect="auto", origin="lower")
            for a, v in enumerate(E5_VER):
                for b, c in enumerate(E5_GEN):
                    x = grid[f"{v:g}|{c:g}"]
                    d = x["pomdp_minus_best_fixed"]
                    if "mean" in d:
                        star = "*" if d["lo"] > 0 or d["hi"] < 0 else ""
                        text = f"{d['mean']:+.1f}{star}\n{short(x['winner'])}"
                    else:
                        text = f"off tape\n{short(x['winner'])}"
                    ax.text(b, a, text, ha="center", va="center", fontsize=6.5)
            ax.set_xticks(range(len(E5_GEN)), [f"{c:g}" for c in E5_GEN])
            ax.set_yticks(range(len(E5_VER)), [f"{v:g}" for v in E5_VER])
            ax.set_xlabel("C_gen (one model call)")
            ax.set_ylabel("C_ver (submit)")
            ax.set_title(f"{LABEL[name]}, G = {g[1:]}", fontsize=9)
    fig.colorbar(image, ax=axes, shrink=0.6, label="POMDP minus best fixed rule (utility)")
    fig.suptitle("Cell: POMDP minus the cross-fitted best fixed rule (* = 95% interval excludes 0); "
                 "below it, the method with the highest mean utility", fontsize=9)
    fig.savefig(path, dpi=160, bbox_inches="tight")


def short(policy: str) -> str:
    return {"submit_untested": "submit", "test_only": "test once", "fixed_retry": "retry", "fixed_escalation": "escal.",
            "always_ask": "ask", "fixed_resample": "resample", "gate_test": "gate test", "gate_syn": "gate syn",
            "fixed_pipeline": "pipeline", "best_of_3_repo": "bo3 repo", "pomdp": "POMDP", "one_step_voi": "VoI",
            "bayes_greedy": "B greedy", "bayes_dp_h3": "B DP3", GIVE_UP_NOW: "give up"}.get(policy, policy)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("table", choices=("e2", "e5"))
    parser.add_argument("--replay", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    datasets = {}
    for path in args.replay:
        data = load(path)
        datasets[data["dataset"]] = data
    result, text = (e2 if args.table == "e2" else e5)(datasets)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.table}.json").write_text(json.dumps(result, indent=1))
    (args.out / f"{args.table}.txt").write_text(text)
    if args.table == "e5":
        plot_e5(result, args.out / "e5_regime_map.png")
    print(text)


if __name__ == "__main__":
    main()

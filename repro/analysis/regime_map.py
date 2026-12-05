"""Regime map: in which worlds does planning beat the simple baselines? Exact, no data, no model calls.

A synthetic world generates the coding episode; the controllers (repro/adapters/costs.py,
resample.py, attempt_rates.py, unchanged) act in it through the same belief updates as the
runner (repro/adapters/resample.run_trajectory), and every policy's expected utility is computed
exactly by enumerating the test outcomes (the only observations). Nothing here reads a recording
or a fitted rate: a world is a point in parameter space, and a dataset can be placed on the map
later from its fitted parameters (`evaluate_world`).

World (the two-type repair model, A4 / repair_fixability.py):
  c0       P(first attempt correct)
  f        P(public tests pass | code wrong); correct code always passes (true_pass 1)
  pi       share of wrong attempts that are fixable
  r        P(a repair fixes fixable wrong code); unfixable wrong code is never fixed
  s        P(a repair keeps correct code correct); broken code is fixable (preserve_correct)
  q        P(a fresh solution is correct); a wrong fresh solution is fixable with probability pi
pi = 1 is the constant-rate world of Tara's model, with repair_success r.

What the controllers are told, as if fitted on a large training set from this world:
  initial_correct c0, false_pass f, true_pass 1, preserve_correct s, resample_success q, and
  pooled  repair_success = the pooled rate a 3-round chain fit would give (src/fit_real_model.py
          and replay.fit_rates count every repair of wrong code); misspecified unless pi = 1
  p_k     the per-round rates two_type_rates(pi, r): exact on repair-only paths (*_by_attempt)
So the pooled planners are wrong only about how repair success decays, and the attempt planners
are right about it.

Policies: submit_untested and test_only (the simple baselines; test_only submits on a pass and
otherwise gives up, or submits where give-up is off), fixed_retry, fixed_resample,
restart_cutoff1, one_step_voi, pomdp, pomdp_resample (pooled rate), and one_step_voi_by_attempt,
pomdp_by_attempt, pomdp_resample_by_attempt (per-round rates). Budget 7 actions, 3 model calls,
no ASK, cost columns as in repro/adapters/run.py.

  .venv/bin/python -m repro.analysis.regime_map --out repro/experiments/<run>/eval
"""
from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, asdict
from pathlib import Path

from repro.adapters import attempt_rates as ar
from repro.adapters import costs
from repro.adapters import resample as rs
from repro.adapters.run import COST_COLUMNS, cost_priors, default_break_ties, priors_class

from real_policies import initial_belief, repair_belief, rollback_belief, test_belief  # noqa: E402

BUDGET, MAX_REPAIRS = 7, 3
BASELINES = ("submit_untested", "test_only")
POOLED = ("fixed_retry", "fixed_resample", "restart_cutoff1", "one_step_voi", "pomdp", "pomdp_resample")
BY_ATTEMPT = {"one_step_voi_by_attempt": "one_step_voi", "pomdp_by_attempt": "pomdp",
              "pomdp_resample_by_attempt": "pomdp_resample"}
POLICIES = BASELINES + POOLED + tuple(BY_ATTEMPT)
PLANNERS = ("one_step_voi", "pomdp", "pomdp_resample") + tuple(BY_ATTEMPT)
G, F, U = "good", "fixable", "unfixable"
PRUNE = 1e-14
TOLERANCE = 1e-9  # utilities closer than this are a tie


@dataclass(frozen=True)
class World:
    c0: float
    f: float
    pi: float
    r: float
    q: float
    s: float = 0.95

    def wrong(self, mass: float) -> dict:
        return {F: mass * self.pi, U: mass * (1 - self.pi)}

    def draw(self, p_good: float) -> dict:
        return {G: p_good, **self.wrong(1 - p_good)}

    def by_round(self, n: int = MAX_REPAIRS) -> tuple[float, ...]:
        return ar.two_type_rates(min(self.pi, 1 - 1e-12), self.r, n) if self.pi < 1 else (self.r,) * n

    def pooled(self, n: int = MAX_REPAIRS) -> float:
        """E[correct repairs] / E[repairs] over 3-round chains on first attempts that failed their
        public tests, stopping at a public pass (what a chain fit counts)."""
        reach, num, den = 1.0, 0.0, 0.0
        for p in self.by_round(n):
            num += reach * p
            den += reach
            reach *= (1 - p) * (1 - self.f)
        return num / den


# ---------------------------------------------------------------- controllers for a world

class SubmitUntested:
    def __init__(self, priors):
        self.priors = priors

    def choose(self, *state):
        return "submit"


class TestOnly(SubmitUntested):
    def choose(self, belief, remaining, tested, changed, rolled_back, asked, original_tested, feedback, history):
        if not tested and remaining:
            return "test"
        if feedback and feedback["passed"]:
            return "submit"
        return "give_up" if getattr(self.priors, "allow_give_up", False) else "submit"


def planner_priors(world: World, column: str):
    return priors_class(column)(initial_correct=world.c0, repair_success=min(max(world.pooled(), 1e-6), 1 - 1e-6),
                                preserve_correct=world.s, false_pass=world.f, true_pass=1.0, allow_human=False,
                                max_repairs=MAX_REPAIRS, **cost_priors(column))


def make_controller(policy: str, world: World, column: str):
    p = planner_priors(world, column)
    if policy == "submit_untested":
        return SubmitUntested(p)
    if policy == "test_only":
        return TestOnly(p)
    q, ties = min(max(world.q, 1e-6), 1 - 1e-6), default_break_ties(column)
    if policy in BY_ATTEMPT:
        rates = tuple(min(max(x, 1e-6), 1 - 1e-6) for x in world.by_round())
        return ar.make_controller(BY_ATTEMPT[policy], p, rates, False, q, None, ties)
    return costs.make_controller(policy, p, False, q, None, ties)


# ---------------------------------------------------------------- exact evaluation

def transition(dist: dict, action: str, world: World) -> dict:
    """Hidden (original, current) after a repair or a fresh solution; masses, not normalized."""
    out = {}

    def add(o, c, m):
        if m > PRUNE:
            out[(o, c)] = out.get((o, c), 0.0) + m

    for (o, c), m in dist.items():
        if action == "debug":
            nxt = {G: {G: world.s, F: 1 - world.s}, F: {G: world.r, F: 1 - world.r}, U: {U: 1.0}}[c]
        else:  # resample
            nxt = world.draw(world.q)
        for c2, p in nxt.items():
            add(o, c2, m * p)
    return out


def evaluate(controller, world: World, column: str, budget: int = BUDGET) -> dict:
    """Expected utility, P(correct submission), P(give up), expected model calls and tests."""
    price = COST_COLUMNS[column]
    prices = {"test": price["test"], "debug": price["model_call"], "resample": price["model_call"],
              "rollback": price["rollback"]}
    priors = controller.priors
    first = world.draw(world.c0)
    dist0 = {(o, o): m for o, m in first.items()}
    totals = {"utility": 0.0, "correct": 0.0, "gave_up": 0.0, "calls": 0.0, "tests": 0.0}

    def node(dist, step, belief, tested, feedback, original_tested, original_feedback,
             changed, rolled_back, history, spent):
        mass = sum(dist.values())
        if mass <= PRUNE:
            return
        action = controller.choose(belief, budget - step, tested, changed, rolled_back, False,
                                   original_tested, feedback, history)
        if action in ("submit", "give_up"):
            good = sum(m for (o, c), m in dist.items() if c == G)
            submitted = action == "submit"
            totals["utility"] += (price["reward"] * good - price["verify"] * mass) * submitted - spent * mass
            totals["correct"] += good * submitted
            totals["gave_up"] += mass * (not submitted)
            calls = sum(e["action"] in ("debug", "resample") for e in history)
            totals["calls"] += mass * calls
            totals["tests"] += mass * sum(e["action"] == "test" for e in history)
            return
        if step >= budget:
            raise RuntimeError("controller acted with no budget left")
        history2 = history + [{"action": action}]
        spent2 = spent + prices[action]
        if action == "test":
            if tested:
                raise RuntimeError("duplicate test")
            for passed in (True, False):
                sub = {}
                for (o, c), m in dist.items():
                    p = 1.0 if c == G else world.f
                    m2 = m * (p if passed else 1 - p)
                    if m2 > PRUNE:
                        sub[(o, c)] = m2
                if not sub:
                    continue
                fb = {"passed": passed}
                node(sub, step + 1, test_belief(belief, passed, priors), True, fb,
                     original_tested or not changed, fb if not changed else original_feedback,
                     changed, rolled_back, history2, spent2)
        elif action == "debug":
            update = getattr(controller, "repair_update", None)
            b2 = update(belief, False, history) if update else repair_belief(belief, priors, False)
            node(transition(dist, "debug", world), step + 1, b2, False, None, original_tested, original_feedback,
                 True, rolled_back, history2, spent2)
        elif action == "resample":
            b2 = rs.resample_belief(belief, controller.resample_success)
            node(transition(dist, "resample", world), step + 1, b2, False, None, original_tested,
                 original_feedback, True, rolled_back, history2, spent2)
        elif action == "rollback":
            back = {}
            for (o, c), m in dist.items():
                back[(o, o)] = back.get((o, o), 0.0) + m
            node(back, step + 1, rollback_belief(belief), original_tested, original_feedback, original_tested,
                 original_feedback, False, True, history2, spent2)
        else:
            raise ValueError("unexpected action " + action)

    node(dist0, 0, initial_belief(priors), False, None, False, None, False, False, [], 0.0)
    return totals


def evaluate_world(world: World, column: str, policies=POLICIES) -> dict:
    """Every policy's exact expectations in one world, plus each policy's gap to the better
    simple baseline and to fixed retry. Use this to place a dataset on the map from its fitted
    (c0, f, pi, r, q)."""
    out = {p: evaluate(make_controller(p, world, column), world, column) for p in policies}
    best = max(BASELINES, key=lambda b: out[b]["utility"])
    top = max(v["utility"] for v in out.values())
    for p in out:
        out[p]["gap_to_best_baseline"] = out[p]["utility"] - out[best]["utility"]
        if "fixed_retry" in out:
            out[p]["gap_to_fixed_retry"] = out[p]["utility"] - out["fixed_retry"]["utility"]
    return {"world": asdict(world), "column": column, "pooled_repair_success": world.pooled(),
            "repair_by_round": list(world.by_round()), "best_baseline": best,
            "best_policies": [p for p in out if out[p]["utility"] >= top - TOLERANCE], "policies": out}


# ---------------------------------------------------------------- the map

GRID = {
    "c0": (0.1, 0.3, 0.5, 0.7),
    "f": (0.05, 0.2),
    "pi": (0.1, 0.25, 0.5, 0.75, 1.0),
    "r": (0.1, 0.25, 0.5, 0.75),
    "q_over_c0": (0.25, 1.0),
}
COLUMNS = ("tara", "fast", "slow")


def cells(grid=GRID, columns=COLUMNS):
    for column, c0, f, pi, r, k in itertools.product(columns, grid["c0"], grid["f"], grid["pi"], grid["r"],
                                                     grid["q_over_c0"]):
        yield World(c0=c0, f=f, pi=pi, r=r, q=k * c0), column


def _one(args):
    world, column = args
    return evaluate_world(world, column)


def summarize(results: list[dict]) -> dict:
    """Per column and policy: share of worlds where it beats the better baseline (strictly), its
    largest gap, and where planning depth (pomdp vs one-step) or attempt rates change anything."""
    out = {}
    for column in sorted({r["column"] for r in results}):
        rows = [r for r in results if r["column"] == column]
        col = {"worlds": len(rows), "policies": {}}
        for p in POLICIES:
            gaps = [r["policies"][p]["gap_to_best_baseline"] for r in rows]
            win = [r for r, g in zip(rows, gaps) if g > TOLERANCE]
            col["policies"][p] = {"share_beats_best_baseline": len(win) / len(rows),
                                  "max_gap": max(gaps), "mean_gap": sum(gaps) / len(gaps),
                                  "best_in_share": sum(p in r["best_policies"] for r in rows) / len(rows)}
        pairs = {"pomdp - one_step_voi": ("pomdp", "one_step_voi"),
                 "pomdp_by_attempt - pomdp": ("pomdp_by_attempt", "pomdp"),
                 "pomdp_by_attempt - one_step_voi_by_attempt": ("pomdp_by_attempt", "one_step_voi_by_attempt"),
                 "pomdp_resample_by_attempt - pomdp_by_attempt": ("pomdp_resample_by_attempt", "pomdp_by_attempt")}
        col["pairs"] = {}
        for name, (a, b) in pairs.items():
            d = [r["policies"][a]["utility"] - r["policies"][b]["utility"] for r in rows]
            col["pairs"][name] = {"share_positive": sum(x > TOLERANCE for x in d) / len(d),
                                  "share_negative": sum(x < -TOLERANCE for x in d) / len(d),
                                  "max": max(d), "min": min(d)}
        col["p1_threshold"] = p1_thresholds(rows)
        out[column] = col
    return out


def p1_thresholds(rows: list[dict], policy: str = "pomdp_by_attempt") -> list[dict]:
    """For each (c0, f, q/c0): the smallest first-repair rate p_1 = pi * r at which `policy` beats
    the better baseline, and the largest at which it does not. If the second is above the first,
    p_1 alone does not decide it (the decay, pi against r, matters too)."""
    groups = {}
    for r in rows:
        w = r["world"]
        key = (w["c0"], w["f"], round(w["q"] / w["c0"], 6))
        groups.setdefault(key, []).append((w["pi"] * w["r"], r["policies"][policy]["gap_to_best_baseline"] > TOLERANCE))
    out = []
    for (c0, f, k), items in sorted(groups.items()):
        wins = [p1 for p1, win in items if win]
        losses = [p1 for p1, win in items if not win]
        out.append({"c0": c0, "f": f, "q_over_c0": k, "min_p1_win": min(wins) if wins else None,
                    "max_p1_no_win": max(losses) if losses else None})
    return out


def text_report(summary: dict) -> str:
    lines = []
    for column, col in summary.items():
        lines.append(f"== column {column} ({col['worlds']} worlds)")
        lines.append(f"  {'policy':28s} beats best baseline   best (ties count)   max gap   mean gap (grid-weighted)")
        for p, s in col["policies"].items():
            lines.append(f"  {p:28s} {100 * s['share_beats_best_baseline']:6.1f}%            "
                         f"{100 * s['best_in_share']:6.1f}%    {s['max_gap']:7.2f}   {s['mean_gap']:7.2f}")
        for name, s in col["pairs"].items():
            lines.append(f"  {name:46s} >0 in {100 * s['share_positive']:5.1f}%, <0 in "
                         f"{100 * s['share_negative']:5.1f}%, range [{s['min']:.2f}, {s['max']:.2f}]")
        lines.append("  pomdp_by_attempt beats the better baseline: smallest p_1 = pi*r that wins / largest that does not")
        fmt = lambda x: "  none" if x is None else f"{x:6.3f}"
        for t in col["p1_threshold"]:
            lines.append(f"    c0 {t['c0']:.1f}  f {t['f']:.2f}  q/c0 {t['q_over_c0']:.2f}:  "
                         f"{fmt(t['min_p1_win'])} / {fmt(t['max_p1_no_win'])}")
    return "\n".join(lines) + "\n"


def plot(results: list[dict], path: Path, policy: str = "pomdp_by_attempt", f: float = 0.2, k: float = 0.25) -> None:
    """Gap of `policy` to the better baseline over (pi, r), one panel per (column, c0), at one f
    and q/c0. Each cell is annotated with p_1 = pi * r."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    columns = sorted({r["column"] for r in results})
    c0s = sorted({r["world"]["c0"] for r in results})
    pis, rs_ = sorted({r["world"]["pi"] for r in results}), sorted({r["world"]["r"] for r in results})
    fig, axes = plt.subplots(len(columns), len(c0s), figsize=(3.2 * len(c0s), 2.9 * len(columns)), squeeze=False)
    index = {(r["column"], r["world"]["c0"], r["world"]["pi"], r["world"]["r"]): r for r in results
             if abs(r["world"]["f"] - f) < 1e-9 and abs(r["world"]["q"] - k * r["world"]["c0"]) < 1e-9}
    vmax = max(1e-9, max(abs(v["policies"][policy]["gap_to_best_baseline"]) for v in index.values()))
    for i, column in enumerate(columns):
        for j, c0 in enumerate(c0s):
            ax = axes[i][j]
            z = np.array([[index[(column, c0, pi, r)]["policies"][policy]["gap_to_best_baseline"] for r in rs_]
                          for pi in pis])
            im = ax.imshow(z, origin="lower", cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
            ax.set_xticks(range(len(rs_)), [f"{x:g}" for x in rs_], fontsize=7)
            ax.set_yticks(range(len(pis)), [f"{x:g}" for x in pis], fontsize=7)
            for a, pi in enumerate(pis):
                for b, r in enumerate(rs_):
                    ax.text(b, a, f"{z[a, b]:.1f}", ha="center", va="center", fontsize=6)
            ax.set_title(f"{column}, c0 {c0:g}", fontsize=8)
            if j == 0:
                ax.set_ylabel("share fixable (pi)", fontsize=7)
            if i == len(columns) - 1:
                ax.set_xlabel("fix rate per repair (r)", fontsize=7)
    fig.colorbar(im, ax=axes, shrink=0.6, label=f"{policy} minus better baseline (paper units)")
    fig.suptitle(f"{policy} vs the better of submit untested / test once (f {f:g}, q = {k:g} c0)", fontsize=9)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    todo = list(cells())
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(_one, todo, chunksize=8))
    summary = summarize(results)
    payload = {"budget": BUDGET, "max_repairs": MAX_REPAIRS, "grid": GRID, "columns": COLUMNS,
               "cost_columns": {c: COST_COLUMNS[c] for c in COLUMNS}, "summary": summary, "worlds": results}
    (args.out / "regime_map.json").write_text(json.dumps(payload, indent=1) + "\n")
    report = text_report(summary)
    (args.out / "regime_map.txt").write_text(report)
    for policy in ("pomdp_by_attempt", "pomdp", "pomdp_resample_by_attempt"):
        plot(results, args.out / f"regime_map_{policy}.png", policy)
    print(report)


if __name__ == "__main__":
    main()

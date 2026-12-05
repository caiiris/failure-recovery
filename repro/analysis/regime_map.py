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
  a        P(a repair fixes wrong code | the agent has asked), for either kind of wrong code and
           every later repair (Tara's ask model: the answer stays in every repair prompt)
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
cost columns as in repro/adapters/run.py.

ASK (`--ask`, a second grid). One ask per episode, priced at C_human plus one model call (the
agent's question call, as repro/adapters/run.py prices the realistic user). The planners are told
the true a (helpful_repair = misleading_repair = a) and plan with that price. Policies added:
always_ask (test; on a visible failure ask, then repair as fixed_retry), fixed_escalation (hers:
ask after a failed repair), one_step_voi_ask, pomdp_ask, pomdp_by_attempt_ask. The ask map
reports where the option to ask is worth anything, where a planner beats the best fixed rule
(the best of the baselines, fixed_retry, always_ask and fixed_escalation, chosen per world), and
where depth matters. `ask_threshold` gives, for one world, the largest C_human at which a
controller ever asks, against a.

  .venv/bin/python -m repro.analysis.regime_map --out repro/experiments/<run>/eval [--ask]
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
# The ask map. A policy named <planner>_ask is that planner with ASK available.
ASK_FIXED = ("always_ask", "fixed_escalation")
ASK_PLANNERS = ("one_step_voi_ask", "pomdp_ask", "pomdp_by_attempt_ask")
NO_ASK = BASELINES + ("fixed_retry", "one_step_voi", "pomdp", "pomdp_by_attempt")
ASK_MAP_POLICIES = NO_ASK + ASK_FIXED + ASK_PLANNERS
FIXED_RULES = BASELINES + ("fixed_retry",) + ASK_FIXED
TARA_SCALE = 5.0  # her cost units x5 = paper units in the tara column (INTEGRATION.md I15)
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
    a: float = 0.0  # 0: there is nobody to ask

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


class AlwaysAsk(costs.GiveUpController):
    """Test; submit on a visible pass; on a visible failure ask once, then repair as fixed_retry
    (repro/adapters/ask_policies.py's always_ask, with give-up where the column allows it)."""

    def __init__(self, priors, break_ties=False):
        super().__init__("fixed_retry", priors, True, break_ties)

    def choose(self, belief, remaining, tested, changed, rolled_back, asked, original_tested, feedback, history):
        if remaining and tested and not feedback["passed"] and not asked:
            return "ask"
        return super().choose(belief, remaining, tested, changed, rolled_back, asked, original_tested, feedback, history)


def clip(x: float) -> float:
    return min(max(x, 1e-6), 1 - 1e-6)


def ask_price(column: str, c_human: float) -> float:
    """Paper units: the human's time plus the agent's question call."""
    return c_human + COST_COLUMNS[column]["model_call"]


def planner_priors(world: World, column: str, c_human: float | None = None):
    """What a planner is told. With c_human (paper units) ASK is allowed, at the true rate a."""
    ask = {}
    if c_human is not None:
        if not world.a > 0:
            raise ValueError("an ask policy needs a world with a > 0")
        scale = TARA_SCALE if column == "tara" else 1.0
        ask = {"helpful_repair": clip(world.a), "misleading_repair": clip(world.a), "human_reliability": 0.5,
               "human_cost": ask_price(column, c_human) / scale}
    return priors_class(column)(initial_correct=world.c0, repair_success=clip(world.pooled()),
                                preserve_correct=world.s, false_pass=world.f, true_pass=1.0,
                                allow_human=c_human is not None, max_repairs=MAX_REPAIRS, **ask, **cost_priors(column))


def make_controller(policy: str, world: World, column: str, c_human: float | None = None):
    """`c_human` is needed by, and only used for, the ask policies (ASK_FIXED, ASK_PLANNERS)."""
    asks = policy in ASK_FIXED or policy in ASK_PLANNERS
    if asks and c_human is None:
        raise ValueError(policy + " needs c_human")
    p = planner_priors(world, column, c_human if asks else None)
    if policy == "submit_untested":
        return SubmitUntested(p)
    if policy == "test_only":
        return TestOnly(p)
    q, ties = clip(world.q), default_break_ties(column)
    if policy == "always_ask":
        return AlwaysAsk(p, ties)
    base = policy.removesuffix("_ask") if policy in ASK_PLANNERS else policy
    if base in BY_ATTEMPT:
        rates = tuple(clip(x) for x in world.by_round())
        return ar.make_controller(BY_ATTEMPT[base], p, rates, asks, q, None, ties)
    return costs.make_controller(base, p, asks, q, None, ties)


# ---------------------------------------------------------------- exact evaluation

def transition(dist: dict, action: str, world: World, asked: bool = False) -> dict:
    """Hidden (original, current) after a repair or a fresh solution; masses, not normalized.
    After an ask, a repair fixes either kind of wrong code with probability a."""
    out = {}

    def add(o, c, m):
        if m > PRUNE:
            out[(o, c)] = out.get((o, c), 0.0) + m

    for (o, c), m in dist.items():
        if action == "debug" and asked:
            nxt = {G: {G: world.s, F: 1 - world.s}, F: {G: world.a, F: 1 - world.a}, U: {G: world.a, U: 1 - world.a}}[c]
        elif action == "debug":
            nxt = {G: {G: world.s, F: 1 - world.s}, F: {G: world.r, F: 1 - world.r}, U: {U: 1.0}}[c]
        else:  # resample
            nxt = world.draw(world.q)
        for c2, p in nxt.items():
            add(o, c2, m * p)
    return out


def evaluate(controller, world: World, column: str, budget: int = BUDGET, c_human: float = 0.0) -> dict:
    """Expected utility, P(correct submission), P(give up), expected model calls (repairs and fresh
    solutions; the question call of an ask is in its price, not counted here), tests and asks."""
    price = COST_COLUMNS[column]
    prices = {"test": price["test"], "debug": price["model_call"], "resample": price["model_call"],
              "rollback": price["rollback"], "ask": ask_price(column, c_human)}
    priors = controller.priors
    first = world.draw(world.c0)
    dist0 = {(o, o): m for o, m in first.items()}
    totals = {"utility": 0.0, "correct": 0.0, "gave_up": 0.0, "calls": 0.0, "tests": 0.0, "asks": 0.0}

    def node(dist, step, belief, tested, feedback, original_tested, original_feedback,
             changed, rolled_back, history, spent, asked=False):
        mass = sum(dist.values())
        if mass <= PRUNE:
            return
        action = controller.choose(belief, budget - step, tested, changed, rolled_back, asked,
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
            totals["asks"] += mass * asked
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
                     changed, rolled_back, history2, spent2, asked)
        elif action == "debug":
            update = getattr(controller, "repair_update", None)
            b2 = update(belief, asked, history) if update else repair_belief(belief, priors, asked)
            node(transition(dist, "debug", world, asked), step + 1, b2, False, None, original_tested,
                 original_feedback, True, rolled_back, history2, spent2, asked)
        elif action == "resample":
            b2 = rs.resample_belief(belief, controller.resample_success)
            node(transition(dist, "resample", world), step + 1, b2, False, None, original_tested,
                 original_feedback, True, rolled_back, history2, spent2, asked)
        elif action == "ask":
            if asked or not world.a > 0:
                raise RuntimeError("illegal ask")
            node(dist, step + 1, belief, tested, feedback, original_tested, original_feedback,
                 changed, rolled_back, history2, spent2, True)
        elif action == "rollback":
            back = {}
            for (o, c), m in dist.items():
                back[(o, o)] = back.get((o, o), 0.0) + m
            node(back, step + 1, rollback_belief(belief), original_tested, original_feedback, original_tested,
                 original_feedback, False, True, history2, spent2, asked)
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


# ---------------------------------------------------------------- the ask map

ASK_GRID = {
    "c0": (0.3, 0.6),
    "f": (0.05, 0.3),
    "pi": (0.25, 1.0),               # 1: repair success is constant; 0.25: it decays
    "p1": (0.05, 0.1, 0.2),          # first-repair rate pi * r without asking
    "gain": (0.05, 0.1, 0.2, 0.4),   # a - p1
    "c_human": (0.0, 2.5, 6.5, 15.0, 25.0, 50.0),  # paper units, before the question call
}
ASK_PAIRS = {"pomdp_ask - pomdp": ("pomdp_ask", "pomdp"),
             "pomdp_ask - always_ask": ("pomdp_ask", "always_ask"),
             "pomdp_ask - one_step_voi_ask": ("pomdp_ask", "one_step_voi_ask"),
             "pomdp_by_attempt_ask - pomdp_ask": ("pomdp_by_attempt_ask", "pomdp_ask")}


def evaluate_ask_world(world: World, column: str, c_human: float, policies=ASK_MAP_POLICIES) -> dict:
    """Every policy's exact expectations in one world at one human cost, with each policy's gap
    to the best fixed rule (the best of FIXED_RULES in this world, so an oracle choice of rule)."""
    out = {p: evaluate(make_controller(p, world, column, c_human), world, column, c_human=c_human) for p in policies}
    rules = [p for p in FIXED_RULES if p in out]
    best = max(rules, key=lambda p: out[p]["utility"])
    top = max(v["utility"] for v in out.values())
    for p in out:
        out[p]["gap_to_best_fixed_rule"] = out[p]["utility"] - out[best]["utility"]
    return {"world": asdict(world), "column": column, "c_human": c_human, "ask_price": ask_price(column, c_human),
            "repair_by_round": list(world.by_round()), "best_fixed_rule": best,
            "best_policies": [p for p in out if out[p]["utility"] >= top - TOLERANCE], "policies": out}


def ask_cells(grid=ASK_GRID, columns=COLUMNS):
    for column, c0, f, pi, p1, gain, c in itertools.product(columns, grid["c0"], grid["f"], grid["pi"], grid["p1"],
                                                            grid["gain"], grid["c_human"]):
        yield World(c0=c0, f=f, pi=pi, r=p1 / pi, q=0.25 * c0, a=p1 + gain), column, c


def _one_ask(args):
    return evaluate_ask_world(*args)


def summarize_ask(results: list[dict]) -> dict:
    out = {}
    for column in sorted({r["column"] for r in results}):
        rows = [r for r in results if r["column"] == column]
        col = {"worlds": len(rows), "policies": {}, "pairs": {}}
        for p in rows[0]["policies"]:
            gaps = [r["policies"][p]["gap_to_best_fixed_rule"] for r in rows]
            col["policies"][p] = {
                "share_beats_best_fixed_rule": sum(g > TOLERANCE for g in gaps) / len(rows),
                "share_below_best_fixed_rule": sum(g < -TOLERANCE for g in gaps) / len(rows),
                "max_gap": max(gaps), "min_gap": min(gaps), "mean_gap": sum(gaps) / len(gaps),
                "best_in_share": sum(p in r["best_policies"] for r in rows) / len(rows),
                "share_asks": sum(r["policies"][p]["asks"] > TOLERANCE for r in rows) / len(rows)}
        for name, (a, b) in ASK_PAIRS.items():
            d = [r["policies"][a]["utility"] - r["policies"][b]["utility"] for r in rows]
            col["pairs"][name] = {"share_positive": sum(x > TOLERANCE for x in d) / len(d),
                                  "share_negative": sum(x < -TOLERANCE for x in d) / len(d),
                                  "max": max(d), "min": min(d)}
        col["best_fixed_rule"] = {p: sum(r["best_fixed_rule"] == p for r in rows) / len(rows) for p in FIXED_RULES}
        out[column] = col
    return out


def ask_text_report(summary: dict) -> str:
    lines = []
    for column, col in summary.items():
        lines.append(f"== ask map, column {column} ({col['worlds']} world-by-human-cost cells)")
        lines.append("  best fixed rule: " + ", ".join(f"{p} {100 * s:.1f}%" for p, s in col["best_fixed_rule"].items()))
        lines.append(f"  {'policy':24s} beats / below best fixed rule   best (ties count)   asks in   gap min / mean / max")
        for p, s in col["policies"].items():
            lines.append(f"  {p:24s} {100 * s['share_beats_best_fixed_rule']:5.1f}% / {100 * s['share_below_best_fixed_rule']:5.1f}%"
                         f"              {100 * s['best_in_share']:6.1f}%         {100 * s['share_asks']:5.1f}%"
                         f"   {s['min_gap']:7.2f} / {s['mean_gap']:6.2f} / {s['max_gap']:6.2f}")
        for name, s in col["pairs"].items():
            lines.append(f"  {name:36s} >0 in {100 * s['share_positive']:5.1f}%, <0 in "
                         f"{100 * s['share_negative']:5.1f}%, range [{s['min']:.2f}, {s['max']:.2f}]")
    return "\n".join(lines) + "\n"


def ask_threshold(world: World, column: str, policy: str, high: float = 100.0, tolerance: float = 0.05) -> float:
    """The largest C_human (paper units, before the question call) at which `policy` asks with
    positive probability in this world; 0.0 if it does not ask even for free. By bisection:
    a planner asks less as asking gets dearer."""
    def asks(c):
        return evaluate(make_controller(policy, world, column, c), world, column, c_human=c)["asks"] > TOLERANCE
    if not asks(0.0):
        return 0.0
    if asks(high):
        return high
    low = 0.0
    while high - low > tolerance:
        mid = (low + high) / 2
        low, high = (mid, high) if asks(mid) else (low, mid)
    return low


def one_repair_threshold(world: World, column: str) -> float:
    """Closed form with one repair after a visible failure: ask iff R (a - p_1) > C_human + C_gen."""
    c = COST_COLUMNS[column]
    return max(0.0, c["reward"] * (world.a - world.pi * world.r) - c["model_call"])


def threshold_curves(base: World, columns=("tara", "fast"), policies=("one_step_voi_ask", "pomdp_ask"),
                     a_values=None) -> dict:
    """For each column: a -> largest C_human at which each policy asks, in `base` with a varied."""
    p1 = base.pi * base.r
    a_values = a_values or [round(p1 + 0.02 * k, 4) for k in range(1, 26) if p1 + 0.02 * k < 0.99]
    out = {}
    for column in columns:
        rows = []
        for a in a_values:
            w = World(c0=base.c0, f=base.f, pi=base.pi, r=base.r, q=base.q, s=base.s, a=a)
            rows.append({"a": a, "one_repair_formula": one_repair_threshold(w, column),
                         **{p: ask_threshold(w, column, p) for p in policies}})
        out[column] = rows
    return out


def plot_thresholds(curves: dict, path: Path, title: str, marks: dict | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(curves), figsize=(5.2 * len(curves), 3.8), squeeze=False)
    for ax, (column, rows) in zip(axes[0], curves.items()):
        x = [r["a"] for r in rows]
        for key, style in (("one_repair_formula", "k:"), ("one_step_voi_ask", "C0-"), ("pomdp_ask", "C1-")):
            if key in rows[0]:
                ax.plot(x, [r[key] for r in rows], style, label=key.replace("_", " "))
        for label, value in (marks or {}).items():
            ax.axvline(value, color="gray", lw=0.8, ls="--")
            ax.text(value, ax.get_ylim()[1], " " + label, rotation=90, va="top", fontsize=7, color="gray")
        c = COST_COLUMNS[column]
        ax.set_title(f"{column} column (C_ver {c['verify']:g}, model call {c['model_call']:g})", fontsize=9)
        ax.set_xlabel("P(repair fixes wrong code after asking), a")
        ax.set_ylabel("largest human cost at which it asks (paper units)")
        ax.legend(fontsize=7)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main_ask(args) -> None:
    todo = list(ask_cells())
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(_one_ask, todo, chunksize=8))
    summary = summarize_ask(results)
    base = World(c0=args.threshold_world[0], f=args.threshold_world[1], pi=1.0, r=args.threshold_world[2], q=0.05)
    curves = threshold_curves(base)
    payload = {"budget": BUDGET, "max_repairs": MAX_REPAIRS, "grid": ASK_GRID, "columns": COLUMNS,
               "cost_columns": {c: COST_COLUMNS[c] for c in COLUMNS}, "ask_price": "C_human + one model call",
               "summary": summary, "threshold_world": asdict(base), "threshold_curves": curves, "worlds": results}
    (args.out / "ask_map.json").write_text(json.dumps(payload, indent=1) + "\n")
    report = ask_text_report(summary)
    report += f"\nlargest C_human at which a controller asks, world c0 {base.c0:g}, f {base.f:g}, constant repair rate {base.r:g}:\n"
    for column, rows in curves.items():
        report += f"  column {column}:  a   one-repair formula   one_step_voi_ask   pomdp_ask\n"
        for r in rows:
            report += (f"    {r['a']:.2f}   {r['one_repair_formula']:8.2f}   {r['one_step_voi_ask']:8.2f}   "
                       f"{r['pomdp_ask']:8.2f}\n")
    (args.out / "ask_map.txt").write_text(report)
    plot_thresholds(curves, args.out / "ask_threshold.png",
                    f"When the controller asks (first-try correct {base.c0:g}, false pass {base.f:g}, "
                    f"plain repair {base.r:g}, up to {MAX_REPAIRS} repairs)", args.marks)
    print(report)


def mark(text: str) -> tuple[str, float]:
    label, _, value = text.rpartition("=")
    return label, float(value)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ask", action="store_true", help="the ask map and the ask-threshold curves instead of the main map")
    ap.add_argument("--threshold-world", type=float, nargs=3, default=(0.5, 0.2, 0.2), metavar=("C0", "F", "P1"),
                    help="world for the ask-threshold curves: first-try correct, false pass, constant repair rate")
    ap.add_argument("--mark", type=mark, action="append", default=[], metavar="LABEL=A",
                    help="vertical line on the threshold figure at a measured rate a (repeatable)")
    args = ap.parse_args()
    args.marks = dict(args.mark)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.ask:
        return main_ask(args)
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

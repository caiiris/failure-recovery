"""Fixed plans: the policies that, in E1's model, contain an optimal stop-on-pass policy.

  .venv/bin/python -m repro.analysis.plan_family count
  .venv/bin/python -m repro.analysis.plan_family check --out <folder>/eval [--specs 300]
  .venv/bin/python -m repro.analysis.plan_family fitted --out <folder>/eval

In E1's model a correct version always passes its visible tests (`true_pass = 1`), so a failing
test says the version is wrong, and every episode that has seen only failures so far has the same
history and the same belief. A policy that submits at the first visible pass is therefore one
fixed word of actions (test, repair, fresh attempt, ask, rollback) followed by an ending (submit
or give up), run until a test passes. `plans()` lists every such word within E1's budget (7
actions, 3 model calls, one ask, one rollback), without the words that are dominated in every
instance of the model:
  - giving up right after anything but a test (the last action's cost buys nothing);
  - submitting right after a test (it submits either way) or right after an ask (the code is the
    same as before the ask).

`exact_value(spec, choose)` is a policy's expected utility in E1's model (`repro/rl/e1_env.py`),
by branching on every random outcome instead of sampling. `check` draws random rates and costs and
compares the POMDP, the best plan and the best of A27's 35 rules, all exact; `fitted` compares the
POMDP and the best plan at R5's fitted rates and the cost points of E2 and E5.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from repro.adapters.all_actions import round_counts
from repro.rl.e1_env import ACTIONS, E1Env, E1Spec, controller_chooser

CALLS = ("debug", "resample")
LETTER = {"test": "T", "debug": "D", "resample": "F", "ask": "A", "rollback": "R"}


@dataclass(frozen=True)
class Plan:
    word: tuple[str, ...]
    end: str  # "submit" or "give_up", when the word is used up (or the budget is)

    @property
    def name(self) -> str:
        return "p_" + "".join(LETTER[a] for a in self.word) + ("_S" if self.end == "submit" else "_G")

    def position(self, history) -> int:
        """How far into the word the episode is: each action taken matches the word's next element
        of that kind; the elements in between were skipped."""
        i = 0
        for e in history:
            while i < len(self.word) and self.word[i] != e["action"]:
                i += 1
            i += 1
        return i

    def next_action(self, history, remaining: int, tested: bool, feedback, asked: bool, changed: bool,
                    rolled_back: bool, calls_left: int) -> str:
        if tested and feedback["passed"]:
            return "submit"
        pos = self.position(history)
        while remaining and pos < len(self.word):
            a = self.word[pos]
            pos += 1
            if a == "test" and tested or a == "ask" and asked:
                continue  # a repair came back unchanged (tape only), or no second ask
            if a == "debug" and not tested or a in CALLS and not calls_left:
                break
            if a == "rollback" and (not changed or rolled_back):
                continue
            return a
        return self.end


def plans(budget: int = 7, max_calls: int = 3, ask: bool = True, rollback: bool = True) -> list[Plan]:
    out = []

    def grow(word, cur_tested, orig_tested, on_orig, changed, rolled, asked, calls):
        last = word[-1] if word else None
        if last != "test" and last != "ask":
            out.append(Plan(tuple(word), "submit"))
        if last == "test" or not word:
            out.append(Plan(tuple(word), "give_up"))
        if len(word) == budget:
            return
        state = (cur_tested, orig_tested, on_orig, changed, rolled, asked, calls)
        if not cur_tested:
            grow(word + ["test"], True, orig_tested or on_orig, on_orig, changed, rolled, asked, calls)
        if cur_tested and calls < max_calls:
            grow(word + ["debug"], False, orig_tested, False, True, rolled, asked, calls + 1)
        if calls < max_calls:
            grow(word + ["resample"], False, orig_tested, False, True, rolled, asked, calls + 1)
        if ask and not asked:
            grow(word + ["ask"], *state[:5], True, calls)
        if rollback and changed and not rolled and not on_orig:
            grow(word + ["rollback"], orig_tested, orig_tested, True, changed, True, asked, calls)

    grow([], False, False, True, False, False, False, 0)
    return out


def plan_chooser(spec: E1Spec, plan: Plan):
    """choose(env) for a plan in E1's model."""
    def choose(env: E1Env) -> str:
        s = env.state()
        return plan.next_action(env.history, s["remaining"], s["tested"], s["feedback"], s["asked"], s["changed"],
                                s["rolled_back"], env.calls_left())
    return choose


# ---------------------------------------------------------------- exact values in E1's model

class _Forced:
    """Stands in for the environment's generator: the next draw lands below or above any rate."""

    def __init__(self, below: bool):
        self.below = below

    def random(self):
        return 0.0 if self.below else 1.0


def _chance(env: E1Env, action: str) -> float | None:
    """P(the action's random event happens), as `E1Env.step` draws it; None if it draws nothing."""
    t, p = env.tracker, env.tracker.priors
    cur = env.versions[env.current]
    if action == "test":
        return None if cur["correct"] else t.test_priors(env.current != 0, cur["kind"]).false_pass
    if action == "debug":
        since, ask_at = round_counts(env.history)
        fix = env.spec.rates["repair_after_pass"] if cur["passed"] else t.rate(since, ask_at, env.asked)
        return p.preserve_correct if cur["correct"] else fix
    if action == "resample":
        return t.resample_success
    return None


def _branch(env: E1Env, choose, weight: float, total: list) -> None:
    action = choose(env)
    q = _chance(env, action)
    outcomes = [(1.0, None)] if q is None else [(q, True), (1.0 - q, False)]
    for w, below in outcomes:
        if w <= 0.0:
            continue
        child = copy.copy(env)
        child.versions = [dict(v) for v in env.versions]
        child.history = list(env.history)
        if below is not None:
            child.rng = _Forced(below)
        _, _, done, _, info = child.step(ACTIONS.index(action))
        total[0] += weight * w * info["utility"]
        if not done:
            _branch(child, choose, weight * w, total)


def exact_value(spec: E1Spec, choose, has_user: bool = True) -> float:
    """Expected utility (paper units) of `choose` in E1's model, every task with (or without) a user."""
    total = [0.0]
    env = E1Env(spec)
    env.reset(seed=0)
    env.has_user = has_user
    p = env.tracker.priors
    for correct, w in ((True, p.initial_correct), (False, 1.0 - p.initial_correct)):
        start = copy.copy(env)
        start.versions = [{"correct": correct, "kind": False, "passed": None}]
        start.history = []
        start.belief = env.belief
        _branch(start, choose, w, total)
    return total[0]


# ---------------------------------------------------------------- random instances

@dataclass(frozen=True)
class CostSpec(E1Spec):
    """E1Spec at any cost point (E1Spec itself uses R5's costs)."""
    point: object = None

    def priors(self, has_user: bool):
        from repro.analysis import cost_replay as cr
        return cr.priors_at(self.rates, self.give_up_penalty, has_user, self.point)


def random_spec(rng: np.random.Generator, base: E1Spec, monotone: bool, repair_ask_only: bool = False
                ) -> tuple[CostSpec, dict]:
    """Random rates and costs. repair_ask_only: no useful fresh attempt (success 0) and no affordable
    rollback (cost 10,000), so only tests, repairs and the ask matter."""
    from repro.analysis import cost_replay as cr
    u = lambda lo, hi: float(rng.uniform(lo, hi))
    if monotone:
        p1 = u(0.02, 0.6)
        p2 = p1 * u(0.1, 1.0)
        plain = (p1, p2, p2 * u(0.1, 1.0))
        ask_first = u(0.0, 0.8)
        ask_later = ask_first * u(0.0, 1.0)
    else:
        plain = tuple(u(0.0, 0.6) for _ in range(3))
        ask_first, ask_later = u(0.0, 0.8), u(0.0, 0.8)
    rates = dict(base.rates, initial_correct=u(0.05, 0.9), plain=plain, ask_first=ask_first, ask_later=ask_later,
                 false_pass=u(0.0, 0.5), false_pass_repaired=u(0.0, 0.5), resample_success=u(0.0, 0.5),
                 repair_after_pass=u(0.0, 0.3), false_pass_after_pass=u(0.0, 0.8), preserve_correct=u(0.5, 1.0))
    point = cr.Point(c_ver=u(5, 90), c_gen=u(1, 20), c_test=u(0.5, 5), c_rollback=u(0.5, 5), c_human=u(0, 30))
    g = u(0, 60)
    if repair_ask_only:
        rates["resample_success"] = 0.0
        point = replace(point, c_rollback=10_000.0)
    spec = CostSpec(rates, g, 1.0, point=point)
    return spec, {"rates": {k: rates[k] for k in ("initial_correct", "plain", "ask_first", "ask_later", "false_pass",
                                                   "false_pass_repaired", "resample_success", "preserve_correct")},
                  "costs": {"c_ver": point.c_ver, "c_gen": point.c_gen, "c_test": point.c_test,
                            "c_rollback": point.c_rollback, "c_human": point.c_human, "give_up": g}}


def _check_job(job) -> dict:
    from repro.analysis.review_checks import FamilyController, extended_family
    i, seed, monotone, base_path, repair_ask_only = job
    rng = np.random.default_rng(seed)
    base = E1Spec.from_fit(Path(base_path), 0.0, 1.0)
    spec, described = random_spec(rng, base, monotone, repair_ask_only)
    planner = controller_chooser(spec, "pomdp")
    pomdp = exact_value(spec, planner)

    def submit_on_pass(env):
        s = env.state()
        return "submit" if s["tested"] and s["feedback"]["passed"] else planner(env)
    pomdp_stop = exact_value(spec, submit_on_pass)
    values = {p.name: exact_value(spec, plan_chooser(spec, p)) for p in PLANS}
    best_plan = max(values, key=values.get)
    restricted = {p.name: values[p.name] for p in PLANS if "resample" not in p.word and "rollback" not in p.word}
    best_restricted = max(restricted, key=restricted.get)

    def rule_chooser(rule):
        c = FamilyController(rule, spec.priors(True), True, spec.rates)

        def choose(env):
            c.taken = []
            env.prepare(c)
            return c.choose(**env.state())
        return choose
    rules = {r.name: exact_value(spec, rule_chooser(r)) for r in extended_family()}
    rules["give_up_now"] = -spec.give_up_penalty
    best_rule = max(rules, key=rules.get)
    return {"i": i, "monotone": monotone, "repair_ask_only": repair_ask_only, **described, "pomdp": pomdp,
            "pomdp_submit_on_pass": pomdp_stop, "best_plan": best_plan,
            "best_plan_without_fresh_or_rollback": best_restricted,
            "best_plan_without_fresh_or_rollback_value": restricted[best_restricted],
            "best_plan_value": values[best_plan], "best_rule": best_rule, "best_rule_value": rules[best_rule]}


PLANS = plans()


def _summary(rows) -> dict:
    gap = np.array([r["pomdp"] - r["best_plan_value"] for r in rows])
    stop = np.array([r["pomdp_submit_on_pass"] - r["best_plan_value"] for r in rows])
    rule = np.array([r["best_plan_value"] - r["best_rule_value"] for r in rows])
    restricted = np.array([r["best_plan_without_fresh_or_rollback_value"] - r["best_rule_value"] for r in rows])
    return {"n": len(rows),
            "pomdp_minus_best_plan": {"max": float(gap.max()), "min": float(gap.min()),
                                      "share_within_0.01": float(np.mean(np.abs(gap) < 0.01)),
                                      "share_above_0.01": float(np.mean(gap > 0.01))},
            "pomdp_submitting_on_pass_minus_best_plan": {"max": float(stop.max()), "min": float(stop.min()),
                                                         "share_above_1e-9": float(np.mean(stop > 1e-9))},
            "best_plan_minus_best_rule": {"max": float(rule.max()), "mean": float(rule.mean()),
                                          "share_within_0.01": float(np.mean(rule < 0.01)),
                                          "share_above_1": float(np.mean(rule > 1.0))},
            "best_plan_without_fresh_or_rollback_minus_best_rule": {
                "max": float(restricted.max()), "min": float(restricted.min()),
                "share_within_1e-9": float(np.mean(np.abs(restricted) < 1e-9))}}


def check(out: Path, specs: int, workers=None) -> tuple[dict, str]:
    root = Path(__file__).resolve().parents[2]
    base = root / "repro/experiments/2026-12-05_R5_e1_full_32b/fit_hec/fold_0.json"
    jobs = [(i, 238_000 + i, i % 2 == 0, str(base), False) for i in range(specs)]
    jobs += [(specs + i, 239_000 + i, i % 2 == 0, str(base), True) for i in range(specs)]
    with ProcessPoolExecutor(max_workers=workers or os.cpu_count()) as pool:
        rows = list(pool.map(_check_job, jobs))
    groups = {"all actions, falling repair and ask rates": [r for r in rows if r["monotone"] and not r["repair_ask_only"]],
              "all actions, any rates": [r for r in rows if not r["monotone"] and not r["repair_ask_only"]],
              "no useful fresh attempt or rollback, falling rates": [r for r in rows if r["repair_ask_only"] and r["monotone"]],
              "no useful fresh attempt or rollback, any rates": [r for r in rows if r["repair_ask_only"] and not r["monotone"]]}
    lines = [f"Random instances of E1's model. Exact values, paper units. Plans: {len(PLANS)} "
             f"({sum('resample' not in p.word and 'rollback' not in p.word for p in PLANS)} without fresh attempts "
             "or rollback); rules: A27's 35 and give up at once.", ""]
    summary = {}
    for label, sub in groups.items():
        s = summary[label] = _summary(sub)
        a, b, c = s["pomdp_minus_best_plan"], s["pomdp_submitting_on_pass_minus_best_plan"], s["best_plan_minus_best_rule"]
        d = s["best_plan_without_fresh_or_rollback_minus_best_rule"]
        lines += [f"== {label} (n = {s['n']})",
                  f"  POMDP minus best plan: max {a['max']:+.3f}, min {a['min']:+.3f}; within 0.01 in "
                  f"{a['share_within_0.01']:.0%}, above in {a['share_above_0.01']:.0%}",
                  f"  POMDP made to submit at every pass, minus best plan: max {b['max']:+.2e}, min {b['min']:+.3f}; "
                  f"above 0 in {b['share_above_1e-9']:.0%}",
                  f"  best plan minus best of the 35 rules: max {c['max']:+.3f}, mean {c['mean']:+.3f}; "
                  f"within 0.01 in {c['share_within_0.01']:.0%}, above 1 in {c['share_above_1']:.0%}",
                  f"  best plan without fresh attempts or rollback, minus best of the 35 rules: max {d['max']:+.2e}, "
                  f"min {d['min']:+.2e}; equal in {d['share_within_1e-9']:.0%}", ""]
    return {"summary": summary, "instances": rows}, "\n".join(lines) + "\n"


def _fitted_job(job) -> dict:
    short, fold, point, g = job
    root = Path(__file__).resolve().parents[2]
    base = E1Spec.from_fit(root / f"repro/experiments/2026-12-05_R5_e1_full_32b/fit_{short}/fold_{fold}.json", g, 1.0)
    spec = CostSpec(base.rates, g, 1.0, point=point)
    planner = controller_chooser(spec, "pomdp")

    def submit_on_pass(env):
        s = env.state()
        return "submit" if s["tested"] and s["feedback"]["passed"] else planner(env)
    values = {p.name: exact_value(spec, plan_chooser(spec, p)) for p in PLANS}
    best = max(values, key=values.get)
    return {"set": short, "fold": fold, "point": point.name, "give_up": g,
            "pomdp": exact_value(spec, planner), "pomdp_submit_on_pass": exact_value(spec, submit_on_pass),
            "best_plan": best, "best_plan_value": values[best]}


def fitted(workers=None) -> tuple[dict, str]:
    """The POMDP against the best plan in its own model, at every fold's fitted rates and every cost
    point of E2 and E5 (every task with a user, as in E1)."""
    from repro.analysis import cost_replay as cr
    points = cr.GRIDS["e2"] + cr.GRIDS["e5"]
    jobs = [(s, f, p, g) for s in ("hec", "lcb_user") for f in range(5) for p in points for g in cr.GIVE_UP]
    with ProcessPoolExecutor(max_workers=workers or os.cpu_count()) as pool:
        rows = list(pool.map(_fitted_job, jobs, chunksize=4))
    lines = ["POMDP minus the best plan, exact, in E1's model with each fold's fitted rates "
             f"({len(points)} cost points x 3 G x 5 folds per set)."]
    summary = {}
    for short in ("hec", "lcb_user"):
        sub = [r for r in rows if r["set"] == short]
        gap = np.array([r["pomdp"] - r["best_plan_value"] for r in sub])
        stop = np.array([r["pomdp_submit_on_pass"] - r["pomdp"] for r in sub])
        summary[short] = {"n": len(sub), "max": float(gap.max()), "min": float(gap.min()),
                          "share_within_0.01": float(np.mean(np.abs(gap) < 0.01)),
                          "pomdp_acts_after_a_pass_share": float(np.mean(np.abs(stop) > 1e-9))}
        s = summary[short]
        lines.append(f"  {short}: n = {s['n']}; POMDP minus best plan max {s['max']:+.3f}, min {s['min']:+.3f}; "
                     f"within 0.01 in {s['share_within_0.01']:.0%}; the POMDP does something other than submit "
                     f"after a pass in {s['pomdp_acts_after_a_pass_share']:.0%}")
        for r in sorted(sub, key=lambda r: abs(r["pomdp"] - r["best_plan_value"]))[-3:]:
            lines.append(f"    fold {r['fold']} {r['point']} G={r['give_up']:g}: POMDP {r['pomdp']:.3f}, "
                         f"best plan {r['best_plan_value']:.3f} ({r['best_plan']})")
    return {"summary": summary, "rows": rows}, "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("count", "check", "fitted"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--specs", type=int, default=300)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    if args.what == "count":
        for kw in ({}, {"rollback": False}, {"ask": False}, {"ask": False, "rollback": False}):
            print(kw or "all", len(plans(**kw)))
        return
    result, text = check(args.out, args.specs, args.workers) if args.what == "check" else fitted(args.workers)
    name = "plan_check" if args.what == "check" else "plan_fitted"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{name}.json").write_text(json.dumps(result, indent=1))
    (args.out / f"{name}.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

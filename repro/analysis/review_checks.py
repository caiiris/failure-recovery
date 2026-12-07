"""Checks a reviewer asked for on E1, from R5's episodes and tape (no model calls).

  .venv/bin/python -m repro.analysis.review_checks policy --out <folder>/eval
  .venv/bin/python -m repro.analysis.review_checks replay --dataset hec --out <folder>/eval [--limit n]
  .venv/bin/python -m repro.analysis.review_checks tables --out <folder>/eval
  .venv/bin/python -m repro.analysis.review_checks multiplicity --e5 <A23>/eval --out <folder>/eval

policy        R5's POMDP as a tree over what it observed (actions and test results), per task set
              and G, and how often its whole episode equals each rule's (the ask rules also gated:
              giving up instead of submitting code the budget left untested).
agreement     the same against every member of the rule family below, walked through the tape.
grid          E5's regime map (A23) with the family's cross-fitted best member as the comparator.
replay        rescores and replans from the tape (repro.analysis.cost_replay):
  family      a parametric rule family: up to n model calls on failing code (repairs, or fresh
              attempts), the ask after j failed repairs or never, and code the budget leaves
              untested submitted or given up. It holds R5's six rules. Rules do not read costs, so
              each is walked once and rescored at every cost point.
  rates       the POMDP with other rates than its own fold's: pooled with the other task set
              (counts added, the other set's same fold), the other set's alone (fit on one set,
              deploy on the other), and deliberately wrong ones (repair and ask rates x0.5 / x1.5,
              first-attempt correctness -/+0.1, false-pass rates x0.5 / x1.5).
  human       C_human in {0, 2, 6.5, 15, 30, 60} at R5's other costs, for the planners and rules.
              Calls off the tape are bounded, not scored, as in cost_replay.
tables        the "best rule" comparisons for the replays, cross-fitted over folds as in R5.
multiplicity  simultaneous 95% intervals (max-t over a bootstrap over problems) for the E5 map and
              for the description-type table.

Same conventions as e1_summary: unit = problem, 95% percentile bootstrap over problems (B = 10,000),
paired on the same (task, repeat). All of this was defined after R5's results were seen.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from repro.adapters.all_actions import MODEL_CALLS, RULES, AllActionsController
from repro.analysis import cost_replay as cr
from repro.analysis.plan_family import Plan, plans
from repro.analysis import cost_tables as ct
from repro.analysis.e1_baseline_checks import gate

R5 = cr.R5
SEED, BOOT = 238, 10000
TARA = cr.COLUMNS["tara"]
OTHER = {"hec": "lcb_user", "lcb_user": "hec"}


# ---------------------------------------------------------------- the rule family

@dataclass(frozen=True)
class Rule:
    calls: int = 0                  # model calls on failing code, at most
    ask_after: int | None = None    # ask once after this many failed repairs; None: never
    fresh: bool = False             # fresh attempts instead of repairs
    unverified: str = "submit"      # code the budget leaves untested: "submit" or "give_up"
    untested: bool = False          # submit the first attempt without a test
    blind: bool = False             # submit after the last call without testing it
    on_unchanged: str | None = None # after a repair came back unchanged: "give_up", "resample", or repair again

    @property
    def name(self) -> str:
        if self.untested:
            return "f_submit_untested"
        if not self.calls:
            return "f_test_once"
        ask = "" if self.ask_after is None else f"_ask{self.ask_after}"
        end = "blind" if self.blind else self.unverified
        unchanged = f"_u{self.on_unchanged.replace('_', '')}" if self.on_unchanged else ""
        return f"f_{'fresh' if self.fresh else 'repair'}{self.calls}{ask}_{end}{unchanged}"


def family() -> list[Rule]:
    out = [Rule(untested=True), Rule()]
    for n in (1, 2, 3):
        for end in ("submit", "give_up"):
            out.append(Rule(n, None, True, end))
            for j in (None, *range(n)):
                out.append(Rule(n, j, False, end))
    seen, unique = set(), []
    for r in out:                   # without an ask the budget never leaves code untested: one ending
        key = (r.calls, r.ask_after, r.fresh, r.untested, r.unverified if r.ask_after is not None or r.fresh else "")
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique


def extended_family() -> list[Rule]:
    """The family plus, for every rule that makes model calls, a twin that submits its last
    attempt untested (added after A27's grid, so not pre-specified)."""
    base = family()
    twins = {Rule(r.calls, r.ask_after, r.fresh, "submit", blind=True).name:
             Rule(r.calls, r.ask_after, r.fresh, "submit", blind=True) for r in base if r.calls}
    return base + list(twins.values())


def unchanged_family() -> list[Rule]:
    """The extended family plus, for every repair rule, twins that do not repair code whose repair
    came back unchanged (the signal the planners use): they give up, or make a fresh attempt."""
    base = extended_family()
    return base + [replace(r, on_unchanged=u) for u in ("give_up", "resample")
                   for r in base if r.calls and not r.fresh]


# R5's rules in the family's terms (checked against R5's episodes by `replay`).
AS_R5 = {"submit_untested": Rule(untested=True), "test_only": Rule(), "fixed_retry": Rule(3),
         "always_ask": Rule(3, 0), "fixed_escalation": Rule(3, 1), "fixed_resample": Rule(3, None, True)}


class FamilyController(AllActionsController):
    def __init__(self, spec: Rule, priors, has_hints, rates):
        super().__init__("fixed_retry", priors, has_hints, rates)
        self.spec, self.taken = spec, []

    def rule(self, remaining, tested, feedback, asked, history, calls_left):
        r = self.spec
        if isinstance(r, Plan):
            return r.next_action(history, remaining, tested, feedback, asked, self._changed, self._rolled_back,
                                 calls_left)
        if r.untested:
            return "submit"
        if not tested:
            used = sum(e["action"] in MODEL_CALLS for e in history)
            if r.blind and used >= r.calls:
                return "submit"
            return "test" if remaining else r.unverified
        if feedback["passed"]:
            return "submit"
        used = sum(e["action"] in MODEL_CALLS for e in history)
        if not remaining or not calls_left or used >= r.calls:
            return "give_up"
        repairs = sum(e["action"] == "debug" for e in history)
        if r.ask_after is not None and self.has_hints and not asked and repairs >= r.ask_after:
            return "ask"
        if not r.fresh and r.on_unchanged and self.repair_blocked:
            return r.on_unchanged
        return "resample" if r.fresh else "debug"

    def choose(self, belief, remaining, tested, changed, rolled_back, *args, **kwargs):
        self._changed, self._rolled_back = changed, rolled_back
        action = super().choose(belief, remaining, tested, changed, rolled_back, *args, **kwargs)
        self.taken.append(action)
        return action


# ---------------------------------------------------------------- rates

def rates_from_counts(counts: dict) -> dict:
    def s(name):
        k, n = counts[name]
        return (k + 1) / (n + 2)
    plain = tuple(s(f"plain_{i}") for i in (1, 2, 3))
    pk = sum(counts[f"plain_{i}"][0] for i in (1, 2, 3))
    pn = sum(counts[f"plain_{i}"][1] for i in (1, 2, 3))
    ak = counts["ask_first"][0] + counts["ask_later"][0]
    an = counts["ask_first"][1] + counts["ask_later"][1]
    return {"initial_correct": s("initial_correct"), "false_pass": s("false_pass"),
            "preserve_correct": s("preserve_correct"), "false_pass_repaired": s("false_pass_repaired"),
            "resample_success": s("resample_success"), "repair_after_pass": s("repair_after_pass"),
            "false_pass_after_pass": s("false_pass_after_pass"), "plain": plain,
            "constant_repair": (pk + 1) / (pn + 2), "ask_first": s("ask_first"), "ask_later": s("ask_later"),
            "constant_ask": (ak + 1) / (an + 2)}


def load_counts(short: str) -> dict:
    return {json.loads(p.read_text())["fold"]: json.loads(p.read_text())["counts"]
            for p in sorted((R5 / f"fit_{short}").glob("fold_*.json"))}


def capped(x: float) -> float:
    return min(max(x, 0.001), 0.95)


def scaled(rates: dict, fields, factor: float) -> dict:
    out = dict(rates)
    for f in fields:
        out[f] = tuple(capped(v * factor) for v in out[f]) if f == "plain" else capped(out[f] * factor)
    return out


SUCCESS = ("plain", "ask_first", "ask_later", "constant_repair", "constant_ask", "repair_after_pass", "resample_success")
FALSE_PASS = ("false_pass", "false_pass_repaired", "false_pass_after_pass")


def rate_variants(short: str) -> dict:
    """label -> {fold: rates}."""
    own, other = load_counts(short), load_counts(OTHER[short])
    base = {f: rates_from_counts(c) for f, c in own.items()}
    pooled = {f: rates_from_counts({k: [c[k][0] + other[f][k][0], c[k][1] + other[f][k][1]] for k in c})
              for f, c in own.items()}
    out = {"own": base, "pooled": pooled, "other_set": {f: rates_from_counts(other[f]) for f in own}}
    for factor in (0.5, 1.5):
        out[f"success_x{factor:g}"] = {f: scaled(r, SUCCESS, factor) for f, r in base.items()}
        out[f"false_pass_x{factor:g}"] = {f: scaled(r, FALSE_PASS, factor) for f, r in base.items()}
    for shift in (-0.1, 0.1):
        out[f"initial_correct_{shift:+g}"] = {f: {**r, "initial_correct": capped(r["initial_correct"] + shift)}
                                              for f, r in base.items()}
    return out


# ---------------------------------------------------------------- human-price points

@dataclass(frozen=True)
class HumanPoint(cr.Point):
    @property
    def name(self) -> str:
        return f"{super().name}_human{self.c_human:g}"


HUMAN_PRICES = (0.0, 2.0, 6.5, 15.0, 30.0, 60.0)
HUMAN_POINTS = [HumanPoint(TARA.c_ver, TARA.c_gen, c_human=h) for h in HUMAN_PRICES]


# ---------------------------------------------------------------- workers

_W = {}


def _init(short):
    _W.update(tasks=cr.load_tasks(short), tape=cr.tape_of(short))


def _finish(task_id, ep, taken, tape):
    if ep is None:
        return {"off": True, "actions": taken}
    final = ep["versions"][ep["final_version"]]["digest"]
    return {"off": False, "actions": [e["action"] for e in ep["events"]], "gave_up": ep["gave_up"],
            "correct": bool(tape.grade(task_id, final)["passed"])}


def _walk(task, rep, controller, tape):
    try:
        return cr.run_episode(task, rep, controller, tape, None, None, cr.TAPE_USER, cr.BUDGET)
    except cr.OffTape:
        return None


def _job(job):
    task_id, folds, rules, planner_specs = job
    task, tape = _W["tasks"][task_id], _W["tape"]
    hints = bool(task.get("human_hint"))
    out = []
    for spec in rules:
        rates = planner_specs["rates_by_fold"]["own"][folds[0]]
        for rep in range(cr.REPEATS):
            c = FamilyController(spec, cr.priors_at(rates, 0.0, hints, TARA), hints, rates)
            out.append({"kind": "rule", "label": spec.name, "repeat": rep,
                        **_finish(task_id, _walk(task, rep, c, tape), c.taken, tape)})
    for label, policy, point, g in planner_specs["runs"]:
        rates = planner_specs["rates_by_fold"][label.split("@")[0]][folds[0]]
        controller = cr.Recording(policy, cr.priors_at(rates, g, hints, point), hints, rates)
        for rep in range(cr.REPEATS):
            controller.taken = []
            out.append({"kind": "plan", "label": label, "policy": policy, "point": point.name, "g": g, "repeat": rep,
                        **_finish(task_id, _walk(task, rep, controller, tape), controller.taken, tape)})
    return task_id, out


def score_walk(w: dict, p: cr.Point, g: float) -> dict:
    counts = cr.action_counts(w["actions"])
    if w["off"]:
        paid = cr.spent(counts, p)
        left = cr.BUDGET - len(w["actions"])
        dearest = max(p.c_test, p.c_gen, p.c_rollback, p.c_human + p.c_gen)
        return {"off": True, "u_lo": -paid - left * dearest - max(p.c_ver, g), "u_hi": p.reward - p.c_ver - paid,
                "counts": counts}
    end = "give_up" if w["gave_up"] else "submit"
    u = cr.score(counts, end, w["correct"], p, g)
    return {"off": False, "utility": u, "u_lo": u, "u_hi": u, "counts": counts,
            "correct_submitted": w["correct"] and not w["gave_up"], "submitted": not w["gave_up"]}


def replay(short: str, out_dir: Path, limit: int = 0, workers=None) -> dict:
    rows = cr.load_rows(short)
    meta = cr.episode_meta(rows)
    tasks = sorted({t for t, _ in meta})[:limit or None]
    variants = rate_variants(short)
    own_check = {f: r for f, r in variants["own"].items()}
    stored = cr.load_fits(short)
    for f in stored:  # the counts give back R5's fitted rates
        for k, v in stored[f].items():
            if not np.allclose(v, own_check[f][k]):
                raise SystemExit(f"rates from counts differ from R5's fit: fold {f} {k}")
    runs = [(label, "pomdp", TARA, g) for label in variants for g in cr.GIVE_UP]
    runs += [(f"own@human{p.c_human:g}", policy, p, g) for p in HUMAN_POINTS if p.c_human != TARA.c_human
             for policy in cr.PLANNER_POLICIES for g in cr.GIVE_UP]
    specs = {"rates_by_fold": variants, "runs": runs}
    jobs = [(t, [meta[(t, r)]["fold"] for r in range(cr.REPEATS)], family(), specs) for t in tasks]
    walks = {}
    with ProcessPoolExecutor(max_workers=workers or os.cpu_count(), initializer=_init, initargs=(short,)) as pool:
        for task_id, result in pool.map(_job, jobs, chunksize=2):
            walks[task_id] = result

    # R5 checks: the family's copies of R5's rules and the "own" POMDP reproduce R5's episodes.
    recorded = {(r["task_id"], r["repeat"], r["policy"], r["give_up_penalty"]): r for r in rows}
    names = {spec.name: rule for rule, spec in AS_R5.items()}
    checked, mismatched = 0, []
    for t, ws in walks.items():
        for w in ws:
            if w["kind"] == "rule" and w["label"] in names:
                r, g = recorded[(t, w["repeat"], names[w["label"]], 0.0)], 0.0
            elif w["kind"] == "plan" and w["label"] == "own" and w["point"] == TARA.name:
                r, g = recorded.get((t, w["repeat"], "pomdp", w["g"])), w["g"]
            else:
                continue
            checked += 1
            if w["off"] or w["actions"] != r["actions"] or bool(w["correct"]) != bool(r["correct"]):
                mismatched.append((t, w["repeat"], w["label"], g))

    # Episodes in cost_replay's per-problem cell format.
    episodes = []
    points = list(cr.COLUMNS.values()) + HUMAN_POINTS
    for t, ws in walks.items():
        for w in ws:
            m = meta[(t, w["repeat"])]
            if w["kind"] == "rule":
                for p in points:
                    for g in cr.GIVE_UP:
                        episodes.append({**m, **score_walk(w, p, g), "policy": w["label"], "point": p.name,
                                         "give_up_penalty": g})
            else:
                p = next(x for x in [TARA] + HUMAN_POINTS if x.name == w["point"])
                policy = w["policy"] if w["label"].startswith("own") else f"pomdp[{w['label']}]"
                episodes.append({**m, **score_walk(w, p, w["g"]), "policy": policy, "point": p.name,
                                 "give_up_penalty": w["g"]})
    for p in points:
        for g in cr.GIVE_UP:
            episodes += [{**m, "policy": cr.GIVE_UP_NOW, "point": p.name, "give_up_penalty": g, "off": False,
                          "utility": -g, "correct_submitted": False, "submitted": False, "counts": {}}
                         for k, m in meta.items() if k[0] in walks]
    # At the human-price points the 6.5 planner episodes are R5's own (TARA's name differs): copy them.
    base_human = next(p for p in HUMAN_POINTS if p.c_human == TARA.c_human)
    for t, ws in walks.items():
        for w in ws:
            if w["kind"] == "plan" and w["label"] == "own":
                m = meta[(t, w["repeat"])]
                episodes.append({**m, **score_walk(w, base_human, w["g"]), "policy": "pomdp",
                                 "point": base_human.name, "give_up_penalty": w["g"]})
    # one-step VoI at 6.5: R5's episodes, rescored (it does not read the human price beyond R5's).
    for r in rows:
        if r["kind"] == "plan" and r["policy"] == "one_step_voi" and r["task_id"] in walks:
            w = {"off": False, "actions": r["actions"], "gave_up": not r["submitted"], "correct": r["correct"]}
            episodes.append({**meta[(r["task_id"], r["repeat"])], **score_walk(w, base_human, r["give_up_penalty"]),
                             "policy": "one_step_voi", "point": base_human.name,
                             "give_up_penalty": r["give_up_penalty"]})
    asks = defaultdict(list)
    for e in episodes:
        if not e["off"]:
            asks[f"{e['policy']}|{e['point']}|{e['give_up_penalty']:g}"].append(
                {a: e["counts"].get(a, 0) for a in ("test", "debug", "resample", "rollback", "ask")})
    actions = {k: {a: round(float(np.mean([c[a] for c in v])), 4) for a in v[0]} for k, v in asks.items()}
    off = Counter(f"{e['policy']}|{e['point']}" for e in episodes if e["off"])
    data = {"dataset": short, "points": {p.name: p.__dict__ for p in points}, "give_up": cr.GIVE_UP,
            "family": [r.name for r in family()], "rate_variants": sorted(variants),
            "rates_by_variant": {k: {str(f): {a: v for a, v in r.items()} for f, r in d.items()} for k, d in variants.items()},
            "r5_check": {"checked": checked, "mismatched": len(mismatched), "examples": mismatched[:10]},
            "fold_of_problem": {m["problem_id"]: m["fold"] for m in meta.values()},
            "stratum_of_problem": {m["problem_id"]: m["stratum"] for m in meta.values()},
            "actions_per_episode": actions, "off_tape_episodes": dict(off), "cells": cr.aggregate(episodes)}
    out_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_dir / f"review_{short}.json.gz", "wt") as handle:
        json.dump(data, handle)
    return data["r5_check"]


def family_grid(short: str, e5_dir: Path, workers=None, extended=False, grid="e5") -> tuple[dict, str]:
    """E5's regime map with the family: POMDP (A23's replay) minus the cross-fitted best family
    member (or give up at once), per cell and G, with per-cell and simultaneous 95% intervals."""
    rules = {"base": family, "extended": extended_family, "unchanged": unchanged_family,
             "plans": lambda: plans(rollback=False)}[extended or "base"]()
    rows = cr.load_rows(short)
    meta = cr.episode_meta(rows)
    tasks = sorted({t for t, _ in meta})
    specs = {"rates_by_fold": {"own": {f: r for f, r in cr.load_fits(short).items()}}, "runs": []}
    jobs = [(t, [meta[(t, r)]["fold"] for r in range(cr.REPEATS)], rules, specs) for t in tasks]
    points = cr.GRIDS[grid]
    cells = defaultdict(lambda: defaultdict(lambda: [0, 0, 0.0, 0.0, 0, 0]))
    with ProcessPoolExecutor(max_workers=workers or os.cpu_count(), initializer=_init, initargs=(short,)) as pool:
        for task_id, walks in pool.map(_job, jobs, chunksize=2):
            for w in walks:
                problem = meta[(task_id, w["repeat"])]["problem_id"]
                for p in points:
                    for g in cr.GIVE_UP:
                        e = score_walk(w, p, g)
                        s = cells[f"{w['label']}|{p.name}|{g:g}"][problem]
                        s[0] += 1
                        s[1] += e["off"]
                        s[2] += e["u_lo"]
                        s[3] += e["u_hi"]
                        if not e["off"]:
                            s[4] += bool(e["correct_submitted"])
                            s[5] += bool(e["submitted"])
    e5 = ct.load(e5_dir / f"replay_{short}_e5.json.gz" if grid == "e5" else _e2_path(short))
    data = {**e5, "cells": {**e5["cells"], **{k: dict(v) for k, v in cells.items()}}}
    members = [r.name for r in rules] + [cr.GIVE_UP_NOW]
    result, diffs = {}, {}
    for g in cr.GIVE_UP:
        for p in points:
            key = f"G{g:g}|{p.c_ver:g}|{p.c_gen:g}" if grid == "e5" else f"G{g:g}|{p.name}"
            main = ct.means(data, "pomdp", p.name, g)
            best, chosen = best_of(data, members, p.name, g)
            d = ct.difference(main, best, np.random.default_rng(SEED))
            result[key] = {"pomdp_minus_best_member": d, "chosen_by_fold": chosen,
                           "pomdp_minus_best_fixed_A23": ct.difference(main, ct.best_fixed(e5, p.name, g)[0],
                                                                      np.random.default_rng(SEED))}
            if "mean" in d:
                diffs[key] = {q: main[q][0] - best[q][0] for q in main}
    simul = {f"G{g:g}": simultaneous({k: v for k, v in diffs.items() if k.startswith(f"G{g:g}|")},
                                     np.random.default_rng(SEED)) for g in cr.GIVE_UP}
    lines = [f"== {ct.LABEL[short]}: {'E5 grid' if grid == 'e5' else 'paper cost columns'}, POMDP minus the cross-fitted best {extended + ' ' if extended else ''}family member "
             "(per-cell 95%; * = simultaneous 95% per G excludes 0); [A23: minus R5's best fixed rule]"]
    for g in cr.GIVE_UP:
        s = simul[f"G{g:g}"]
        above = sum(1 for k, x in result.items() if k.startswith(f"G{g:g}|") and "lo" in x["pomdp_minus_best_member"]
                    and x["pomdp_minus_best_member"]["lo"] > 0)
        below = sum(1 for k, x in result.items() if k.startswith(f"G{g:g}|") and "hi" in x["pomdp_minus_best_member"]
                    and x["pomdp_minus_best_member"]["hi"] < 0)
        sa = sum(1 for x in s["cells"].values() if x["lo"] > 0)
        sb = sum(1 for x in s["cells"].values() if x["hi"] < 0)
        lines.append(f"  G={g:g}: per-cell {above} above, {below} below; simultaneous {sa} above, {sb} below")
        if grid != "e5":
            for p in points:
                x = result[f"G{g:g}|{p.name}"]
                lines.append(f"    {p.name:32s} {ct.fmt(x['pomdp_minus_best_member']):24s} "
                             f"[A23/A22 best fixed rule: {ct.fmt(x['pomdp_minus_best_fixed_A23'])}] "
                             f"chosen {sorted(set(x['chosen_by_fold'].values()))}")
            continue
        lines.append("  C_ver \\ C_gen " + "".join(f"{c:>34g}" for c in cr.E5_GEN))
        for v in cr.E5_VER:
            cellstr = []
            for c in cr.E5_GEN:
                key = f"G{g:g}|{v:g}|{c:g}"
                x = result[key]
                mark = ""
                if key in s["cells"]:
                    sc = s["cells"][key]
                    mark = "*" if sc["lo"] > 0 or sc["hi"] < 0 else ""
                cellstr.append(f"{ct.fmt(x['pomdp_minus_best_member']):>22s}{mark:1s} [{ct.fmt(x['pomdp_minus_best_fixed_A23']).split(' ')[0]:>6s}]")
            lines.append(f"  {v:>12g} " + "  ".join(cellstr))
        lines.append("")
    return {"family": members, "cells": result, "simultaneous": simul}, "\n".join(lines) + "\n"


DESCRIPTIONS = {"1a": "ambiguous", "1c": "inconsistent", "1p": "incomplete", "2ac": "ambiguous + inconsistent",
                "2ap": "ambiguous + incomplete", "2cp": "inconsistent + incomplete", "3acp": "all three",
                "original": "original"}


def repair_by_description() -> tuple[dict, str]:
    """HumanEvalComm, from R5's episodes: after a first attempt that is wrong and fails its visible
    tests, how often the first repair (fixed_retry; it sees the failing test) and the first fresh
    attempt (fixed_resample; it does not) are correct, per description type, G = 0. 95% intervals
    by bootstrap over problems."""
    rows = cr.load_rows("hec")
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        v = r["versions"]
        if r["give_up_penalty"] != 0.0 or r["policy"] not in ("fixed_retry", "fixed_resample") or len(v) < 2:
            continue
        if v[0]["visible_passed"] or v[0]["correct"]:
            continue
        kind = "repair" if r["policy"] == "fixed_retry" else "fresh"
        groups[DESCRIPTIONS[r["task_id"].split("#")[-1]]][kind][r["problem_id"]].append(
            (bool(v[1]["correct"]), bool(v[1]["visible_passed"])))

    def rate(by_problem, field=0, only_wrong=False):
        problems = sorted(by_problem)
        k, n = [], []
        for p in problems:
            xs = [x for x in by_problem[p] if not (only_wrong and x[0])]
            k.append(sum(x[field] for x in xs))
            n.append(len(xs))
        k, n = np.array(k), np.array(n)
        if n.sum() == 0:
            return {"n": 0}
        idx = np.random.default_rng(SEED).integers(0, len(problems), (10_000, len(problems)))
        boot = k[idx].sum(1) / np.maximum(n[idx].sum(1), 1)
        return {"n": int(n.sum()), "problems": len(problems), "mean": round(float(k.sum() / n.sum()), 3),
                "lo": round(float(np.percentile(boot, 2.5)), 3), "hi": round(float(np.percentile(boot, 97.5)), 3)}

    result = {}
    lines = ["== HumanEvalComm, R5, G = 0: wrong first attempts that fail their visible tests; next attempt correct",
             f"  {'description':26s} {'n':>4s}  {'repair (sees the failing test)':32s} {'fresh attempt':24s} "
             "wrong repairs passing visible tests"]
    for d in DESCRIPTIONS.values():
        if d not in groups:
            continue
        g = groups[d]
        x = {"repair": rate(g["repair"]), "fresh": rate(g["fresh"]),
             "wrong_repair_passes_visible": rate(g["repair"], field=1, only_wrong=True)}
        result[d] = x
        f = lambda e: f"{e['mean']:.2f} [{e['lo']:.2f}, {e['hi']:.2f}]" if e.get("n") else "-"
        lines.append(f"  {d:26s} {x['repair']['n']:4d}  {f(x['repair']):32s} {f(x['fresh']):24s} "
                     f"{f(x['wrong_repair_passes_visible'])} of {x['wrong_repair_passes_visible']['n']}")
    return result, "\n".join(lines) + "\n"


def _paths_job(job):
    task_id, folds, point, g = job
    task, tape, fits = _W["tasks"][task_id], _W["tape"], _W["fits"]
    hints = bool(task.get("human_hint"))
    out = []
    for rep in range(cr.REPEATS):
        rates = fits[folds[rep]]
        c = cr.Recording("pomdp", cr.priors_at(rates, g, hints, point), hints, rates)
        c.taken = []
        ep = _walk(task, rep, c, tape)
        out.append(None if ep is None else [token(e["action"], e.get("passed")) for e in ep["events"]])
    return out


def planner_paths(short: str, c_ver: float, c_gen: float, g: float, workers=None) -> tuple[dict, str]:
    """The POMDP's decision tree at another cost point, replanned through the tape."""
    rows = cr.load_rows(short)
    meta = cr.episode_meta(rows)
    tasks = sorted({t for t, _ in meta})
    point = cr.Point(c_ver, c_gen)
    jobs = [(t, [meta[(t, r)]["fold"] for r in range(cr.REPEATS)], point, g) for t in tasks]
    paths = []
    with ProcessPoolExecutor(max_workers=workers or os.cpu_count(), initializer=_init_agree,
                             initargs=(short,)) as pool:
        for result in pool.map(_paths_job, jobs, chunksize=2):
            paths += result
    scored = [p for p in paths if p is not None]
    common = Counter(" > ".join(p) for p in scored).most_common(12)
    lines = [f"== {ct.LABEL[short]}, {point.name}, G = {g:g}: POMDP ({len(scored)} episodes scored, "
             f"{len(paths) - len(scored)} off the tape)"] + ["  " + s for s in tree_lines(scored)]
    lines += ["  most common paths:"] + [f"    {k / len(scored):6.1%}  {s}" for s, k in common]
    return {"point": point.name, "give_up": g, "n": len(paths), "off": len(paths) - len(scored),
            "tree": tree_lines(scored), "common_paths": common}, "\n".join(lines) + "\n"


# ---------------------------------------------------------------- tables

def best_of(data: dict, members, point: str, g: float, problems=None) -> tuple[dict, dict]:
    """Cross-fitted best member: per fold, the member (scored everywhere, no episode off the tape)
    with the highest mean utility on the other folds."""
    fold_of = data["fold_of_problem"]
    m = {r: ct.means(data, r, point, g, problems) for r in members}
    m = {r: x for r, x in m.items() if x and all(v[4] == 0 for v in x.values())}
    out, chosen = {}, {}
    for fold in sorted(set(fold_of.values())):
        rule = max(sorted(m), key=lambda r: np.mean([x[0] for p, x in m[r].items() if fold_of[p] != fold]))
        chosen[str(fold)] = rule
        out.update({p: x for p, x in m[rule].items() if fold_of[p] == fold})
    return out, chosen


def tables(eval_dir: Path) -> tuple[dict, str]:
    result, lines = {}, []
    for short in ("hec", "lcb_user"):
        path = eval_dir / f"review_{short}.json.gz"
        if not path.exists():
            continue
        data = ct.load(path)
        e2 = ct.load(_e2_path(short))
        fam = data["family"]
        res = {"family": {}, "rates": {}, "human": {}}
        lines.append(f"==== {ct.LABEL[short]}  (R5 check: {data['r5_check']})")
        # 1. the family
        lines.append("-- POMDP minus the cross-fitted best member of the rule family (and minus R5's six rules + give_up_now)")
        for col, point in cr.COLUMNS.items():
            for g in cr.GIVE_UP:
                rng = np.random.default_rng(SEED)
                main = ct.means(data if col == "tara" else e2, "pomdp", point.name, g)
                best, chosen = best_of(data, fam + [cr.GIVE_UP_NOW], point.name, g)
                six, _ = best_of(data, [AS_R5[r].name for r in RULES] + [cr.GIVE_UP_NOW], point.name, g)
                off = sorted(r for r in fam if any(v[4] for v in (ct.means(data, r, point.name, g) or {}).values()))
                utilities = {r: round(float(np.mean([v[0] for v in ct.means(data, r, point.name, g).values()])), 2)
                             for r in fam if r not in off}
                top = sorted(utilities, key=lambda r: -utilities[r])[:3]
                res["family"][f"{col}_G{g:g}"] = {
                    "pomdp_minus_best_member": ct.difference(main, best, rng), "chosen_by_fold": chosen,
                    "pomdp_minus_best_r5_rule": ct.difference(main, six, rng),
                    "best_member_minus_best_r5_rule": ct.difference(best, six, rng),
                    "top3_in_sample": {r: utilities[r] for r in top}, "members_off_tape": off}
                x = res["family"][f"{col}_G{g:g}"]
                lines.append(f"  {col:10s} G={g:<3g} pomdp-best member {ct.fmt(x['pomdp_minus_best_member']):22s} "
                             f"pomdp-best R5 rule {ct.fmt(x['pomdp_minus_best_r5_rule']):22s} "
                             f"chosen {sorted(set(chosen.values()))}; top in sample {top}")
        # 2. rates
        lines.append("-- POMDP with other rates, at R5's point: minus the POMDP with its own rates; minus the best family member")
        for label in data["rate_variants"]:
            for g in cr.GIVE_UP:
                rng = np.random.default_rng(SEED)
                own = ct.means(data, "pomdp", TARA.name, g)
                v = ct.means(data, "pomdp" if label == "own" else f"pomdp[{label}]", TARA.name, g)
                best, _ = best_of(data, fam + [cr.GIVE_UP_NOW], TARA.name, g)
                acts = data["actions_per_episode"].get(f"{'pomdp' if label == 'own' else f'pomdp[{label}]'}|{TARA.name}|{g:g}", {})
                res["rates"][f"{label}_G{g:g}"] = {"minus_own": ct.difference(v, own, rng),
                                                  "minus_best_member": ct.difference(v, best, rng),
                                                  "summary": ct.summary(v, rng), "actions_per_episode": acts}
                x = res["rates"][f"{label}_G{g:g}"]
                lines.append(f"  {label:22s} G={g:<3g} minus own {ct.fmt(x['minus_own']):22s} "
                             f"minus best member {ct.fmt(x['minus_best_member']):22s} asks {acts.get('ask', float('nan')):.2f} "
                             f"repairs {acts.get('debug', float('nan')):.2f}")
        # 3. human price
        lines.append("-- Human price: POMDP minus the best family member, and asks per episode")
        for p in HUMAN_POINTS:
            for g in cr.GIVE_UP:
                rng = np.random.default_rng(SEED)
                row = {}
                best, chosen = best_of(data, fam + [cr.GIVE_UP_NOW], p.name, g)
                for policy in cr.PLANNER_POLICIES:
                    m = ct.means(data, policy, p.name, g)
                    row[policy] = {"minus_best_member": ct.difference(m, best, rng), "summary": ct.summary(m, rng),
                                   "asks": data["actions_per_episode"].get(f"{policy}|{p.name}|{g:g}", {}).get("ask")}
                row["chosen_by_fold"] = chosen
                res["human"][f"human{p.c_human:g}_G{g:g}"] = row
                lines.append(f"  C_human={p.c_human:<5g} G={g:<3g} pomdp-best {ct.fmt(row['pomdp']['minus_best_member']):22s} "
                             f"asks {row['pomdp']['asks'] if row['pomdp']['asks'] is not None else float('nan'):.2f}  "
                             f"voi-best {ct.fmt(row['one_step_voi']['minus_best_member']):22s} chosen {sorted(set(chosen.values()))}")
        result[short] = res
        lines.append("")
    return result, "\n".join(lines) + "\n"


def _e2_path(short: str) -> Path:
    return cr.ROOT / f"repro/experiments/2026-12-06_A22_e2_joint_table/eval/replay_{short}_e2.json.gz"


# ---------------------------------------------------------------- the policy

def token(action: str, passed) -> str:
    return f"{action}{'+' if passed else '-'}" if action == "test" else action


def path_of(row: dict) -> list[str]:
    out, tests = [], iter(row["tests_passed"])
    for a in row["actions"]:
        out.append(token(a, next(tests)) if a == "test" else a)
    return out


def tree_lines(paths: list[list[str]], min_share: float = 0.01) -> list[str]:
    n = len(paths)
    lines = []

    def walk(prefix, members, depth):
        if not members or len(members) / n < min_share:
            return
        here = Counter(p[len(prefix)].rstrip("+-") for p in members if len(p) > len(prefix))
        total = sum(here.values())
        choice = ", ".join(f"{a} {c / total:.0%}" for a, c in here.most_common())
        lines.append(f"{'  ' * depth}{' > '.join(prefix) or 'start'} [{len(members)}, {len(members) / n:.1%}]: {choice}")
        nexts = Counter(p[len(prefix)] for p in members if len(p) > len(prefix))
        for t, _ in nexts.most_common():
            if t in ("submit", "give_up"):
                continue
            walk(prefix + [t], [p for p in members if len(p) > len(prefix) and p[len(prefix)] == t], depth + 1)

    walk([], paths, 0)
    return lines


def policy(out_dir: Path) -> tuple[dict, str]:
    result, lines = {}, []
    for short in ("hec", "lcb_user"):
        rows = cr.load_rows(short)
        result[short] = {}
        for g in cr.GIVE_UP:
            at = [r for r in rows if r["give_up_penalty"] == g]
            by = defaultdict(dict)
            for r in at:
                by[r["policy"]][(r["task_id"], r["repeat"])] = r
                if r["policy"] in ("always_ask", "fixed_escalation"):
                    x = gate(r)
                    by[x["policy"]][(r["task_id"], r["repeat"])] = x
            main = by["pomdp"]
            agree = {}
            for other in sorted(by):
                if other == "pomdp" or other.startswith("probe"):
                    continue
                same = [k for k in main if k in by[other] and main[k]["actions"] == by[other][k]["actions"]]
                agree[other] = round(len(same) / len(main), 4)
            paths = [path_of(r) for r in main.values()]
            common = Counter(" > ".join(p) for p in paths).most_common(12)
            result[short][f"G{g:g}"] = {"agreement_with_pomdp": agree, "common_paths": common,
                                       "tree": tree_lines(paths)}
            lines.append(f"== {ct.LABEL[short]}, G = {g:g}: R5's POMDP ({len(main)} episodes)")
            lines.append("  whole episode identical to: " + ", ".join(
                f"{k} {v:.0%}" for k, v in sorted(agree.items(), key=lambda kv: -kv[1])))
            lines.append("  decision tree (nodes with >= 1% of episodes; test+ / test- = visible tests passed / failed):")
            lines += ["    " + s for s in result[short][f"G{g:g}"]["tree"]]
            lines.append("")
    return result, "\n".join(lines) + "\n"


def _agree_job(job):
    task_id, folds = job
    task, tape = _W["tasks"][task_id], _W["tape"]
    hints = bool(task.get("human_hint"))
    out = {}
    for spec in family():
        for rep in range(cr.REPEATS):
            c = FamilyController(spec, cr.priors_at(_W["fits"][folds[rep]], 0.0, hints, TARA), hints,
                                 _W["fits"][folds[rep]])
            ep = _walk(task, rep, c, tape)
            out[(spec.name, rep)] = None if ep is None else [e["action"] for e in ep["events"]]
    return task_id, out


def _init_agree(short):
    _init(short)
    _W["fits"] = cr.load_fits(short)


def agreement(short: str, workers=None) -> tuple[dict, str]:
    """Share of R5's POMDP episodes whose whole action sequence equals each family member's."""
    rows = cr.load_rows(short)
    meta = cr.episode_meta(rows)
    tasks = sorted({t for t, _ in meta})
    jobs = [(t, [meta[(t, r)]["fold"] for r in range(cr.REPEATS)]) for t in tasks]
    walks = {}
    with ProcessPoolExecutor(max_workers=workers or os.cpu_count(), initializer=_init_agree,
                             initargs=(short,)) as pool:
        for task_id, result in pool.map(_agree_job, jobs, chunksize=2):
            walks[task_id] = result
    result, lines = {}, [f"== {ct.LABEL[short]}: share of R5's POMDP episodes identical to each family member"]
    for g in cr.GIVE_UP:
        main = [r for r in rows if r["policy"] == "pomdp" and r["give_up_penalty"] == g]
        failed = [r for r in main if r["tests_passed"] and not r["tests_passed"][0]]
        share = {}
        for spec in family():
            same = [r for r in main if walks[r["task_id"]][(spec.name, r["repeat"])] == r["actions"]]
            same_failed = [r for r in failed if walks[r["task_id"]][(spec.name, r["repeat"])] == r["actions"]]
            share[spec.name] = {"all": round(len(same) / len(main), 4),
                                "first_attempt_failed": round(len(same_failed) / len(failed), 4) if failed else None}
        top = sorted(share, key=lambda k: -share[k]["all"])[:3]
        result[f"G{g:g}"] = {"n": len(main), "n_first_attempt_failed": len(failed), "share": share, "top": top}
        lines.append(f"  G={g:g} ({len(main)} episodes, {len(failed)} with a failed first test): " + "; ".join(
            f"{k} {share[k]['all']:.1%} (failed first test: {share[k]['first_attempt_failed'] or 0:.1%})" for k in top))
    return result, "\n".join(lines) + "\n"


# ---------------------------------------------------------------- multiplicity

def simultaneous(diffs: dict, rng) -> dict:
    """diffs: cell -> {problem: difference}, same problems in every cell. Max-t over cells."""
    cells = sorted(c for c, d in diffs.items())
    problems = sorted(set.intersection(*[set(diffs[c]) for c in cells]))
    x = np.array([[diffs[c][p] for p in problems] for c in cells])      # cells x problems
    est = x.mean(axis=1)
    idx = rng.integers(0, len(problems), size=(BOOT, len(problems)))
    draws = np.stack([x[:, i].mean(axis=1) for i in idx])               # BOOT x cells
    sd = draws.std(axis=0)
    live = sd > 1e-12
    t = np.abs(draws[:, live] - est[live]) / sd[live]
    crit = float(np.percentile(t.max(axis=1), 95)) if live.any() else 0.0
    out = {}
    for i, c in enumerate(cells):
        lo, hi = est[i] - crit * sd[i], est[i] + crit * sd[i]
        out[c] = {"mean": round(float(est[i]), 3), "lo": round(float(lo), 3), "hi": round(float(hi), 3)}
    return {"critical_value": round(crit, 3), "n_cells": len(cells), "n_live": int(live.sum()), "cells": out}


def multiplicity(e5_dir: Path) -> tuple[dict, str]:
    result, lines = {}, []
    for short in ("hec", "lcb_user"):
        data = ct.load(e5_dir / f"replay_{short}_e5.json.gz")
        diffs = {}
        for g in data["give_up"]:
            for v in cr.E5_VER:
                for c in cr.E5_GEN:
                    point = cr.Point(v, c).name
                    main = ct.means(data, "pomdp", point, g)
                    best, _ = ct.best_fixed(data, point, g)
                    if all(main[p][4] == 0 for p in main):
                        diffs[f"G{g:g}|{v:g}|{c:g}"] = {p: main[p][0] - best[p][0] for p in main}
        rng = np.random.default_rng(SEED)
        whole = simultaneous(diffs, rng)
        per_g = {}
        for g in data["give_up"]:
            sub = {k: d for k, d in diffs.items() if k.startswith(f"G{g:g}|")}
            per_g[f"G{g:g}"] = simultaneous(sub, np.random.default_rng(SEED))
        result[short] = {"all_cells": whole, "per_G": per_g}
        lines.append(f"== E5, {ct.LABEL[short]}: cells clearly above / below 0 with simultaneous 95% intervals")
        for g in data["give_up"]:
            s = per_g[f"G{g:g}"]
            above = [k for k, x in s["cells"].items() if x["lo"] > 0]
            below = [k for k, x in s["cells"].items() if x["hi"] < 0]
            above_all = [k for k, x in whole["cells"].items() if k.startswith(f"G{g:g}|") and x["lo"] > 0]
            lines.append(f"  G={g:g}: family of {s['n_cells']} cells (critical {s['critical_value']}): "
                         f"{len(above)} above, {len(below)} below; family of all {whole['n_cells']} "
                         f"(critical {whole['critical_value']}): {len(above_all)} above")
            lines.append("     above (per-G family): " + ", ".join(
                f"C_ver {k.split('|')[1]} C_gen {k.split('|')[2]} {s['cells'][k]['mean']:+.1f} "
                f"[{s['cells'][k]['lo']:.1f}, {s['cells'][k]['hi']:.1f}]" for k in above))
        lines.append("")
    # The description-type table (HumanEvalComm, every G), against R5's cross-fitted best rule.
    from repro.analysis.e1_summary import best_rule_crossfit
    rows = [r for r in cr.load_rows("hec") if r["policy"] in RULES + ("pomdp",)]
    result["hec_categories"] = {}
    for g in cr.GIVE_UP:
        by = defaultdict(list)
        for r in rows:
            if r["give_up_penalty"] == g:
                by[r["policy"]].append(r)
        comparator, _ = best_rule_crossfit(by, list(RULES))
        index = {(r["task_id"], r["repeat"]): r for r in comparator}
        groups = defaultdict(lambda: defaultdict(list))
        for r in by["pomdp"]:
            cat = r["task_id"].split("#", 1)[1] if "#" in r["task_id"] else "original"
            groups[cat][r["problem_id"]].append(r["utility"] - index[(r["task_id"], r["repeat"])]["utility"])
        diffs = {cat: {p: float(np.mean(v)) for p, v in d.items()} for cat, d in groups.items()}
        s = _simultaneous_unbalanced(diffs, np.random.default_rng(SEED))
        result["hec_categories"][f"G{g:g}"] = s
        lines.append(f"== HumanEvalComm by description type, G = {g:g}, POMDP minus best rule, "
                     f"simultaneous 95% (critical {s['critical_value']})")
        for cat, x in sorted(s["cells"].items()):
            lines.append(f"  {cat:10s} {x['n_problems']:4d} problems  {x['mean']:+.1f} [{x['lo']:.1f}, {x['hi']:.1f}]"
                         f"{'  *' if x['lo'] > 0 or x['hi'] < 0 else ''}")
        lines.append("")
    return result, "\n".join(lines) + "\n"


def _simultaneous_unbalanced(diffs: dict, rng) -> dict:
    """As simultaneous, but strata hold different problems: resample the base problems once and
    average each stratum over the drawn problems it contains."""
    problems = sorted(set().union(*[set(d) for d in diffs.values()]))
    pos = {p: i for i, p in enumerate(problems)}
    cats = sorted(diffs)
    idx = rng.integers(0, len(problems), size=(BOOT, len(problems)))
    weights = np.zeros((BOOT, len(problems)))
    for b in range(BOOT):
        weights[b] = np.bincount(idx[b], minlength=len(problems))
    est, draws = [], []
    for cat in cats:
        cols = np.array([pos[p] for p in diffs[cat]])
        vals = np.array([diffs[cat][p] for p in diffs[cat]])
        est.append(vals.mean())
        w = weights[:, cols]
        draws.append((w * vals).sum(axis=1) / np.maximum(w.sum(axis=1), 1))
    est, draws = np.array(est), np.stack(draws, axis=1)
    sd = draws.std(axis=0)
    t = np.abs(draws - est) / np.where(sd > 1e-12, sd, np.inf)
    crit = float(np.percentile(t.max(axis=1), 95))
    return {"critical_value": round(crit, 3), "cells": {
        c: {"mean": round(float(est[i]), 3), "lo": round(float(est[i] - crit * sd[i]), 3),
            "hi": round(float(est[i] + crit * sd[i]), 3), "n_problems": len(diffs[c])} for i, c in enumerate(cats)}}


# ---------------------------------------------------------------- CLI

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("check", choices=("policy", "agreement", "replay", "tables", "multiplicity", "grid", "paths",
                                          "repair_by_description"))
    parser.add_argument("--point", default="5,4.5", help="paths: C_ver,C_gen")
    parser.add_argument("--give-up", type=float, default=50.0, help="paths: G")
    parser.add_argument("--family", choices=("base", "extended", "unchanged", "plans"), default="base",
                        help="grid: 23 rules; plus blind-submit twins (35); plus twins that use unchanged repairs (83); "
                             "every fixed plan without rollback (405, repro/analysis/plan_family.py)")
    parser.add_argument("--grid", choices=("e5", "e2"), default="e5", help="grid: E5's map or the three paper columns")
    parser.add_argument("--dataset", choices=sorted(cr.SETS))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--e5", type=Path, default=cr.ROOT / "repro/experiments/2026-12-06_A23_e5_regime_map/eval")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.check == "replay":
        print(json.dumps(replay(args.dataset, args.out, args.limit, args.workers)))
        return
    if args.check == "paths":
        v, c = (float(x) for x in args.point.split(","))
        result, text = planner_paths(args.dataset, v, c, args.give_up, args.workers)
        name = f"paths_{args.dataset}_ver{v:g}_gen{c:g}_G{args.give_up:g}"
        (args.out / f"{name}.json").write_text(json.dumps(result, indent=1))
        (args.out / f"{name}.txt").write_text(text)
        print(text)
        return
    if args.check in ("agreement", "grid"):
        result, text = agreement(args.dataset, args.workers) if args.check == "agreement" else \
            family_grid(args.dataset, args.e5, args.workers, None if args.family == "base" else args.family, args.grid)
        name = f"{args.check}{'_' + args.grid if args.grid != 'e5' else ''}{'_' + args.family if args.family != 'base' else ''}_{args.dataset}"
        (args.out / f"{name}.json").write_text(json.dumps(result, indent=1))
        (args.out / f"{name}.txt").write_text(text)
        print(text)
        return
    result, text = {"policy": lambda: policy(args.out), "tables": lambda: tables(args.out),
                    "repair_by_description": repair_by_description,
                    "multiplicity": lambda: multiplicity(args.e5)}[args.check]()
    (args.out / f"{args.check}.json").write_text(json.dumps(result, indent=1))
    (args.out / f"{args.check}.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

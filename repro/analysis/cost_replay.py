"""Score E1's policies, the paper's heuristics and its Bayesian controllers at any cost point, from
R5's recorded episodes and tape, without model calls. Shared by E2 (joint table) and E5 (regime map).

  .venv/bin/python -m repro.analysis.cost_replay --dataset hec --grid e5 --out <folder>/eval

Inputs: R5's run folder (episodes, fold fits), the task files R5 ran on (repro/data/e1/<set>, checked
against R5's folds) and R5's tape (repro/data/e1/r5_tape/<set>/tape, from the fr-results volume).

A cost point is the reward and every price in paper units (R 100). The agent's question for an ask
is one model call, so an ask costs the human's price plus C_gen, as in R5.

  E1 rules     their actions do not depend on costs, so R5's episodes are rescored exactly. Added:
               give_up_now (give up before any action, -G), so that "do nothing" is a fixed rule.
  planners     her POMDP and one-step VoI, replanned with the point's costs and the fold's rates and
               walked through the tape. A call the tape does not hold ends the episode as "off the
               tape": it is not scored, only bounded (best case: correct code submitted after what it
               had spent; worst: every remaining step at the dearest action, then max(C_ver, G)).
               At R5's own point the walk must reproduce R5's planner episodes (checked).
  paper        heuristics and Bayesian controllers of Papamarkou et al. (repro/baselines/heuristics.py,
               repro/analysis/bayes_controllers.py) on each task's three first attempts (R5's three
               repeats, independent draws of the same prompt), rotated so the candidate the episode
               starts from is its own first attempt; "generate" takes the next one at C_gen, so they
               have no repair, rollback or ask. Critics: syntax (the code parses, C_syn) and the
               visible tests (C_test). The Bayesian controllers' prior and critic likelihoods are
               fitted on the other folds' first attempts (Beta(1,1)), like the planners' rates.
               always_verify_retry and best_of_3 verify more than once, which needs a verifier that
               reveals correctness and lets the agent go on; E1's submit is final. They are reported
               but kept out of the "best fixed rule" comparator (ORACLE).
  label        correct = visible and hidden tests (R5's grade) for every method; the paper used
               hidden tests only.
  give-up      worth -G for every method (the paper's G = 0). A method that ends without delivering
               code pays G; one that submits wrong code pays C_ver.
"""
from __future__ import annotations

import argparse
import ast
import gzip
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from repro.adapters import run as adapter
from repro.adapters.all_actions import RULES, SCALE, AllActionsController, make_priors, run_episode
from repro.adapters.lcb_tasks import sha256_file
from repro.adapters.tape import Tape
from repro.analysis import bayes_controllers as bayes
from repro.baselines import heuristics as paper

ROOT = Path(__file__).resolve().parents[2]
R5 = ROOT / "repro/experiments/2026-12-05_R5_e1_full_32b"
SETS = {"hec": ("repro/data/e1/hec", "folds_hec.json"), "lcb_user": ("repro/data/e1/lcb_user", "folds_lcb_user.json")}
BUDGET, HUMAN_COST = 7, 1.3          # R5: max actions; human cost in her units (6.5 in paper units)
REPEATS = 3
PLANNER_POLICIES = ("pomdp", "one_step_voi")
PAPER_HEURISTICS = ("gate_test", "gate_syn", "fixed_pipeline", "best_of_3_repo", "always_verify_retry", "best_of_3")
ORACLE = ("always_verify_retry", "best_of_3")
PAPER_BAYES = ("bayes_greedy", "bayes_dp_h3")
GIVE_UP = (0.0, 25.0, 50.0)
GIVE_UP_NOW = "give_up_now"


@dataclass(frozen=True)
class Point:
    c_ver: float
    c_gen: float
    c_test: float = 2.0
    c_rollback: float = 2.75
    c_human: float = 5 * HUMAN_COST
    c_syn: float = 1.0
    reward: float = 100.0

    @property
    def name(self) -> str:
        return f"ver{self.c_ver:g}_gen{self.c_gen:g}_test{self.c_test:g}_rb{self.c_rollback:g}"


# The three columns of INTEGRATION.md section 3 (paper fast and slow oracle; Tara's x 5 = R5's).
COLUMNS = {"tara": Point(50, 4.5), "paper_fast": Point(5, 10, c_test=1, c_rollback=0),
           "paper_slow": Point(90, 10, c_test=2, c_rollback=0)}
E5_VER, E5_GEN = (5, 10, 20, 35, 50, 70, 90), (1, 4.5, 10, 20)
GRIDS = {"e2": list(COLUMNS.values()), "e5": [Point(v, g) for v in E5_VER for g in E5_GEN],
         "r5": [COLUMNS["tara"]]}


class OffTape(Exception):
    pass


TAPE_USER = object()  # the runner needs a user to allow an ask; the answer itself comes from the tape


class ReplayTape(Tape):
    """R5's tape, read only: a call or visible-test result it does not hold raises OffTape."""

    def call(self, task_id, repeat, kind, context, nth, make, meta=None):
        def refuse(seed):
            raise OffTape(kind)
        return super().call(task_id, repeat, kind, context, nth, refuse, meta)

    def visible(self, task_id, code, run):
        def refuse():
            raise OffTape("visible")
        return super().visible(task_id, code, refuse)

    def _write(self, path, data):  # never reached: refuse raises first
        raise OffTape("write")


def spent(counts: dict, p: Point) -> float:
    return (p.c_test * counts.get("test", 0) + p.c_gen * (counts.get("debug", 0) + counts.get("resample", 0))
            + p.c_rollback * counts.get("rollback", 0) + (p.c_human + p.c_gen) * counts.get("ask", 0)
            + p.c_syn * counts.get("syntax", 0) + p.c_ver * counts.get("verify", 0))


def score(counts: dict, end: str, correct: bool, p: Point, give_up: float) -> float:
    """end: "submit" (pays C_ver; R if correct), "give_up" (pays G), or "found" (an oracle method
    that verified correct code: its verifications are in counts, R is earned)."""
    paid = spent(counts, p)
    if end == "submit":
        return p.reward * correct - p.c_ver - paid
    if end == "found":
        return p.reward - paid
    return -give_up - paid


def action_counts(actions) -> dict:
    out = defaultdict(int)
    for a in actions:
        if a not in ("submit", "give_up"):
            out[a] += 1
    return dict(out)


# ---------------------------------------------------------------- inputs

def load_rows(short: str) -> list[dict]:
    with gzip.open(R5 / "eval" / f"episodes_{short}.jsonl.gz", "rt") as handle:
        return [json.loads(line) for line in handle]


def load_fits(short: str) -> dict:
    fits = {}
    for path in sorted((R5 / f"fit_{short}").glob("fold_*.json")):
        fit = json.loads(path.read_text())
        fit["rates"]["plain"] = tuple(fit["rates"]["plain"])
        fits[fit["fold"]] = fit["rates"]
    return fits


def load_tasks(short: str):
    tasks_dir, folds_name = SETS[short]
    tasks_dir = ROOT / tasks_dir
    if sha256_file(tasks_dir / "folds.json") != sha256_file(R5 / "tasks" / folds_name):
        raise SystemExit(f"{tasks_dir} is not the task set R5 ran on")
    _, tasks, *_ = adapter.load_task_files(tasks_dir)
    return {t["task_id"]: t for t in tasks}


def tape_of(short: str) -> ReplayTape:
    root = ROOT / "repro/data/e1/r5_tape" / short / "tape"
    if not root.exists():
        raise SystemExit(f"{root} is missing: modal volume get fr-results e1_full_{short}/e1/tape/ "
                         f"repro/data/e1/r5_tape/{short}")
    return ReplayTape(root, "replay")


def parses(code: str) -> bool:
    if not code.strip():
        return False
    try:
        ast.parse(code)
        return True
    except (SyntaxError, ValueError):
        return False


def candidates(rows: list[dict], tape: ReplayTape) -> dict:
    """task -> [candidate per repeat] with Y (R5's grade), L2 (visible tests) and L0 (parses)."""
    first = {}
    for r in rows:
        if r["policy"] == "test_only" and r["give_up_penalty"] == 0:
            entry = tape.call(r["task_id"], r["repeat"], "generate", (), 0, None)
            first[(r["task_id"], r["repeat"])] = {
                "Y": int(r["versions"][0]["correct"]), "L2_public_tests": bool(r["tests_passed"][0]),
                "L0_syntax": parses(entry["call"]["code"]), "patch_id": r["repeat"]}
    pools = defaultdict(list)
    for (task, rep), c in sorted(first.items()):
        pools[task].append(c)
    if any(len(v) != REPEATS for v in pools.values()):
        raise SystemExit("a task without three first attempts")
    return dict(pools)


# ---------------------------------------------------------------- paper methods

def paper_episodes(pools: dict, meta: dict, fold_of: dict, points, give_ups) -> list[dict]:
    """The paper's heuristics and Bayesian controllers on rotated pools, at every point and G."""
    out = []
    train = {f: {t: pool for t, pool in pools.items() if fold_of[t] != f} for f in set(fold_of.values())}
    stats = {f: paper.calibration_stats(pool) for f, pool in train.items()}
    for p in points:
        costs = paper.Costs(c_gen=p.c_gen, c_syn=p.c_syn, c_test=p.c_test, c_ver=p.c_ver, reward=p.reward)
        for g in give_ups:
            controllers = {}
            for f, s in stats.items():
                likes = bayes.likes_from_stats(s)
                controllers[f] = {
                    "bayes_greedy": bayes.Greedy(s["prior"], likes, costs, give_up=-g),
                    "bayes_dp_h3": bayes.DP(s["prior"], likes, costs, p_fix=s["prior"], p_break=1 - s["prior"],
                                            horizon=3, give_up=-g)}
            for task, pool in pools.items():
                for rep in range(REPEATS):
                    rotated = pool[rep:] + pool[:rep]
                    for name in PAPER_HEURISTICS + PAPER_BAYES:
                        o = (paper.POLICIES[name](rotated, costs) if name in PAPER_HEURISTICS
                             else bayes.replay(rotated, controllers[fold_of[task]][name], costs))
                        counts = {"verify": o.actions.count("verify"), "test": o.actions.count("L2_public_tests")
                                  + o.actions.count("public_tests"), "syntax": o.actions.count("L0_syntax")
                                  + o.actions.count("syntax"), "resample": o.actions.count("generate")}
                        correct = o.reward > 0
                        if name in ORACLE:  # every verification is paid; the last one found correct code or none did
                            end, scored = ("found" if correct else "give_up"), counts
                        else:  # one final verification = E1's submit
                            end, scored = ("submit" if counts["verify"] else "give_up"), {**counts, "verify": 0}
                        out.append({**meta[(task, rep)], "policy": name, "point": p.name, "give_up_penalty": g,
                                    "utility": score(scored, end, correct, p, g), "correct_submitted": correct,
                                    "submitted": end != "give_up", "off": False, "counts": counts})
    return out


# ---------------------------------------------------------------- E1 rules and planners

def rule_episodes(rows: list[dict], meta: dict, points, give_ups) -> list[dict]:
    """R5's rules rescored, plus GIVE_UP_NOW, which is not in R5: when submitting costs nearly the whole
    reward (paper slow, C_ver 90), doing nothing beats every other fixed rule."""
    out = [{**m, "policy": GIVE_UP_NOW, "point": p.name, "give_up_penalty": g, "utility": -g,
            "correct_submitted": False, "submitted": False, "off": False, "counts": {}}
           for m in meta.values() for p in points for g in give_ups]
    for r in rows:
        if r["kind"] != "rules" or r["policy"] not in RULES or r["give_up_penalty"] != 0:
            continue
        counts = action_counts(r["actions"])
        end = "submit" if r["submitted"] else "give_up"
        for p in points:
            for g in give_ups:
                out.append({**meta[(r["task_id"], r["repeat"])], "policy": r["policy"], "point": p.name,
                            "give_up_penalty": g, "utility": score(counts, end, r["correct"], p, g),
                            "correct_submitted": bool(r["correct"] and r["submitted"]), "submitted": r["submitted"],
                            "off": False, "counts": counts})
    return out


def priors_at(rates, give_up, hints, p: Point):
    base = make_priors(rates, give_up, HUMAN_COST, hints, 3, True)
    return replace(base, reward=p.reward / SCALE, verify_cost=p.c_ver / SCALE, test_cost=p.c_test / SCALE,
                   debug_cost=p.c_gen / SCALE, rollback_cost=p.c_rollback / SCALE,
                   human_cost=(p.c_human + p.c_gen) / SCALE)


class Recording(AllActionsController):
    def choose(self, *args, **kwargs):
        action = super().choose(*args, **kwargs)
        self.taken.append(action)
        return action


_WORKER = {}


def _init(short):
    _WORKER.update(short=short, tasks=load_tasks(short), tape=tape_of(short), fits=load_fits(short))


def _planner_task(job):
    task_id, meta_by_rep, points, give_ups, policies = job
    tasks, tape, fits = _WORKER["tasks"], _WORKER["tape"], _WORKER["fits"]
    task = tasks[task_id]
    hints = bool(task.get("human_hint"))
    out = []
    for p in points:
        dearest = max(p.c_test, p.c_gen, p.c_rollback, p.c_human + p.c_gen)
        for g in give_ups:
            for policy in policies:
                meta0 = meta_by_rep[0]
                controller = Recording(policy, priors_at(fits[meta0["fold"]], g, hints, p), hints, fits[meta0["fold"]])
                for rep in range(REPEATS):
                    controller.taken = []
                    row = {**meta_by_rep[rep], "policy": policy, "point": p.name, "give_up_penalty": g}
                    try:
                        ep = run_episode(task, rep, controller, tape, None, None, TAPE_USER, BUDGET)
                    except OffTape:
                        counts = action_counts(controller.taken)
                        paid = spent(counts, p)
                        left = BUDGET - len(controller.taken)
                        row.update(off=True, utility=None, u_hi=p.reward - p.c_ver - paid,
                                   u_lo=-paid - left * dearest - max(p.c_ver, g), counts=counts,
                                   correct_submitted=None, submitted=None, actions=controller.taken)
                        out.append(row)
                        continue
                    actions = [e["action"] for e in ep["events"]]
                    final = ep["versions"][ep["final_version"]]["digest"]
                    correct = bool(tape.grade(task_id, final)["passed"])
                    counts = action_counts(actions)
                    end = "give_up" if ep["gave_up"] else "submit"
                    u = score(counts, end, correct, p, g)
                    row.update(off=False, utility=u, u_lo=u, u_hi=u, counts=counts, actions=actions,
                               correct_submitted=correct and not ep["gave_up"], submitted=not ep["gave_up"])
                    out.append(row)
    return out


def planner_episodes(short: str, meta: dict, points, give_ups, policies=PLANNER_POLICIES, workers=None) -> list[dict]:
    by_task = defaultdict(dict)
    for (task, rep), m in meta.items():
        by_task[task][rep] = m
    jobs = [(task, reps, list(points), list(give_ups), list(policies)) for task, reps in sorted(by_task.items())]
    out = []
    with ProcessPoolExecutor(max_workers=workers or os.cpu_count(), initializer=_init, initargs=(short,)) as pool:
        for rows in pool.map(_planner_task, jobs, chunksize=4):
            out.extend(rows)
    return out


# ---------------------------------------------------------------- driver

def episode_meta(rows: list[dict]) -> dict:
    return {(r["task_id"], r["repeat"]): {"task_id": r["task_id"], "problem_id": r["problem_id"], "fold": r["fold"],
                                          "stratum": r["stratum"], "repeat": r["repeat"]}
            for r in rows if r["policy"] == "submit_untested"}


def check_against_r5(rows: list[dict], replayed: list[dict]) -> dict:
    """At R5's point, every replayed planner episode must equal R5's: actions and correctness."""
    p = COLUMNS["tara"].name
    recorded = {(r["task_id"], r["repeat"], r["policy"], r["give_up_penalty"]): r for r in rows if r["kind"] == "plan"}
    checked, mismatched = 0, []
    for e in replayed:
        if e["point"] != p:
            continue
        r = recorded.get((e["task_id"], e["repeat"], e["policy"], e["give_up_penalty"]))
        if r is None:
            continue
        checked += 1
        if e["off"] or e["actions"] != r["actions"] or abs(e["utility"] - r["utility"]) > 1e-9:
            mismatched.append((e["task_id"], e["repeat"], e["policy"], e["give_up_penalty"]))
    return {"checked": checked, "mismatched": len(mismatched), "examples": mismatched[:10]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(SETS), required=True)
    parser.add_argument("--grid", choices=sorted(GRIDS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--limit", type=int, default=0, help="first n tasks only (smoke)")
    args = parser.parse_args()
    points = GRIDS[args.grid]
    if args.grid != "r5" and COLUMNS["tara"] not in points:
        points = points + [COLUMNS["tara"]]
    rows = load_rows(args.dataset)
    meta = episode_meta(rows)
    if args.limit:
        keep = sorted({t for t, _ in meta})[:args.limit]
        meta = {k: v for k, v in meta.items() if k[0] in keep}
        rows = [r for r in rows if r["task_id"] in keep]
    tape = tape_of(args.dataset)
    pools = {t: pool for t, pool in candidates(rows, tape).items() if t in {k[0] for k in meta}}
    fold_of = {t: meta[(t, 0)]["fold"] for t in pools}
    episodes = rule_episodes(rows, meta, points, GIVE_UP)
    episodes += paper_episodes(pools, meta, fold_of, points, GIVE_UP)
    planners = planner_episodes(args.dataset, meta, points, GIVE_UP, workers=args.workers)
    check = check_against_r5(rows, planners)
    episodes += planners
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"replay_{args.dataset}_{args.grid}"
    data = {"dataset": args.dataset, "grid": args.grid, "points": {p.name: asdict(p) for p in points},
            "columns": {k: p.name for k, p in COLUMNS.items()}, "give_up": GIVE_UP, "n_episodes": len(episodes),
            "n_episodes_per_cell": len(meta), "r5_check": check,
            "fold_of_problem": {m["problem_id"]: m["fold"] for m in meta.values()},
            "stratum_of_problem": {m["problem_id"]: m["stratum"] for m in meta.values()},
            "cells": aggregate(episodes)}
    with gzip.open(args.out / f"{name}.json.gz", "wt") as handle:
        json.dump(data, handle)
    print(json.dumps({"r5_check": check, "n_episodes": len(episodes)}))


FIELDS = ("n", "n_off", "u_lo", "u_hi", "correct_submitted", "submitted")


def aggregate(episodes: list[dict]) -> dict:
    """"policy|point|G" -> problem -> sums over its episodes of FIELDS. A scored episode adds its
    utility to both u_lo and u_hi; one off the tape adds its bounds (and nothing to the rates)."""
    cells = defaultdict(lambda: defaultdict(lambda: [0, 0, 0.0, 0.0, 0, 0]))
    for e in episodes:
        s = cells[f"{e['policy']}|{e['point']}|{e['give_up_penalty']:g}"][e["problem_id"]]
        s[0] += 1
        if e["off"]:
            s[1] += 1
            s[2] += e["u_lo"]
            s[3] += e["u_hi"]
        else:
            s[2] += e["utility"]
            s[3] += e["utility"]
            s[4] += bool(e["correct_submitted"])
            s[5] += bool(e["submitted"])
    return {k: dict(v) for k, v in cells.items()}


if __name__ == "__main__":
    main()

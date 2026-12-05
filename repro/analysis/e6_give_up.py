"""E6 with a give-up action, offline from Q12's and Q13's live episodes (no model calls).

Both live runs used her cost column, which has no give-up: every submission pays C_ver (50 paper
units) and a wrong one earns nothing. The paper columns allow give-up (value 0, no submission;
INTEGRATION.md section 3). Here each policy is given give-up in her column (her units: submit
20 * P(correct) - 10, give up 0) and walked along its recorded episodes:

  - the same controller without give-up must reproduce every recorded action (checks the state);
  - the give-up controller is asked at the same state. While it agrees, the episode follows the
    recording. If it gives up, the episode ends there, scored exactly: minus the paper price of
    the actions taken so far. If it chooses any other action, the episode leaves the recording
    and is counted as `off_recording` with the action and state; it is not scored.

Fixed policies with give-up keep their rule and give up instead of submitting code without a
visible pass (repro/adapters/costs.GiveUpController), so they never leave the recording.

  .venv/bin/python -m repro.analysis.e6_give_up --out repro/experiments/<run>/eval
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from repro.adapters import SRC  # noqa: F401
from repro.adapters.ask_policies import AlwaysAskController
from repro.adapters.ask_rates import AskRateController, load_ask_rates
from repro.adapters.costs import GiveUpController, PaperPriors
from repro.analysis import e6_live as live

from real_policies import Priors, initial_belief, repair_belief, rollback_belief, test_belief  # noqa: E402

RUNS = {"Q12": Path("repro/experiments/2026-12-04_Q12_e6_hec_eval_32b/eval"),
        "Q13": Path("repro/experiments/2026-12-05_Q13_e6_hec_eval_rounds_32b/eval")}
RATES = Path("repro/experiments/2026-12-05_A14_q12_decisions/eval/ask_rates_train.json")
BUDGET = 7
PRICE = {"test": 2.0, "debug": 4.5, "rollback": 2.75}  # her column, paper units (repro/adapters/run.py)


class AlwaysAskGiveUp(GiveUpController):
    """always_ask (repro/adapters/ask_policies.py) on GiveUpController: ask once at the first
    visible failure, then fixed_retry's rule with its give-up gate."""

    def __init__(self, priors, has_hints=False):
        super().__init__("fixed_retry", priors, has_hints)

    def choose(self, belief, remaining, tested, changed, rolled_back, asked, original_tested, feedback, history):
        if remaining and tested and not feedback["passed"] and self.has_hints and not asked:
            return "ask"
        return super().choose(belief, remaining, tested, changed, rolled_back, asked, original_tested, feedback, history)


def controllers(policy: str, priors: dict, rates: dict, penalty: float = 0.0) -> tuple:
    """(as run, with give-up). As run is her controller in her column, exactly as the runner made it.
    `penalty` (paper units) is what leaving the task unsolved costs: give-up is worth -penalty."""
    hers = Priors(**priors)
    paper = PaperPriors(**priors, reward=20.0, verify_cost=10.0, allow_give_up=True,
                        give_up_value=-penalty / live.TARA_SCALE)
    if policy == "always_ask":
        return AlwaysAskController(hers, True), AlwaysAskGiveUp(paper, True)
    if policy.endswith("_rounds"):
        kw = dict(plain=rates["plain"], ask_first=rates["ask_first"], ask_later=rates["ask_later"],
                  false_pass_repaired=rates["false_pass_repaired"])
        kind = policy.removesuffix("_rounds")
        return AskRateController(kind, hers, True, **kw), AskRateController(kind, paper, True, **kw)
    from real_policies import Controller
    return Controller(policy, hers, True), GiveUpController(policy, paper, True)


def walk(ep: dict, as_run, with_give_up, priors: Priors, penalty: float = 0.0) -> dict:
    """Follow the recorded episode; see the module docstring."""
    codes = [v["code"] for v in ep["versions"]]
    original = code = codes[0]
    cache, history, last_belief, seen = {}, [], {}, {original}
    b_run = b_new = initial_belief(priors)
    rolled_back = asked = False
    next_version, spent = 1, 0.0
    price = {**PRICE, "ask": ep["ask_price"]}

    def test_update(c, b, passed, changed):
        return c.test_update(b, passed, changed) if hasattr(c, "test_update") else test_belief(b, passed, priors)

    def repair_update(c, b, history):
        return c.repair_update(b, asked, history) if hasattr(c, "repair_update") else repair_belief(b, priors, asked)

    if ep["events"][-1]["action"] != "submit":
        raise ValueError("episode does not end in a submit")
    for step, e in enumerate(ep["events"]):
        tested = code in cache
        feedback = cache.get(code)
        state = (BUDGET - step, tested, code != original, rolled_back, asked, original in cache, feedback, history)
        last_belief[code] = (b_run, b_new)
        recorded = e["action"]
        mine = as_run.choose(b_run, *state)
        if mine != recorded:
            return {"status": "mismatch", "step": step, "recorded": recorded, "as_run": mine}
        alt = with_give_up.choose(b_new, *state)
        if alt == "give_up":
            return {"status": "gave_up", "step": step, "utility": -spent - penalty, "correct": False,
                    "p_correct": b_new[1] + b_new[3], "current_passed": feedback["passed"] if feedback else None}
        if alt != recorded:
            return {"status": "off_recording", "step": step, "recorded": recorded, "new": alt, "asked": asked,
                    "current_passed": feedback["passed"] if feedback else None,
                    "repairs_before": sum(h["action"] == "debug" for h in history)}
        if recorded == "submit":
            return {"status": "same", "utility": ep["utility"], "correct": ep["correct"]}
        spent += price[recorded]
        if recorded == "test":
            passed = bool(e["passed"])
            cache[code] = {"passed": passed}
            b_run = test_update(as_run, b_run, passed, code != original)
            b_new = test_update(with_give_up, b_new, passed, code != original)
        elif recorded == "debug":
            new = codes[next_version]
            next_version += 1
            if new == original and new != code:
                b_run, b_new = rollback_belief(b_run), rollback_belief(b_new)
            elif new != code and new in seen:
                b_run, b_new = last_belief[new]
            elif new != code:
                b_run, b_new = repair_update(as_run, b_run, history), repair_update(with_give_up, b_new, history)
            code = new
            seen.add(code)
        elif recorded == "ask":
            asked = True
        elif recorded == "rollback":
            code, rolled_back = original, True
            b_run, b_new = rollback_belief(b_run), rollback_belief(b_new)
        history.append({"action": recorded})
    raise AssertionError("unreachable")


def run_one(name: str, path: Path, rates: dict, penalty: float = 0.0) -> dict:
    episodes = live.read_episodes(path / "episodes.jsonl.gz")
    priors_by_cost = {r["human_cost"]: r["priors"] for r in json.loads((path / "runs.json").read_text())}
    kept = live.complete_tasks(episodes)
    rows = []
    for e in episodes:
        if e["task_id"] not in kept or e["category"] == "original":
            continue
        pr = priors_by_cost[e["human_cost"]]
        as_run, with_give_up = controllers(e["policy"], pr, rates, penalty)
        r = walk(e, as_run, with_give_up, Priors(**pr), penalty)
        rows.append({**{k: e[k] for k in ("human_cost", "policy", "task_id", "problem_id", "repeat")},
                     "utility_as_run": e["utility"], "test_and_quit": test_and_quit(e, penalty), **r})
    return {**summarize(name, rows), "penalty": penalty}


def test_and_quit(e: dict, penalty: float) -> float | None:
    """The fixed rule "test once, submit on a pass, give up on a failure" on this episode's first
    attempt, exactly (her column, paper units). None if the episode did not start with a test."""
    first = e["events"][0]
    if first["action"] != "test":
        return None
    if not first["passed"]:
        return -PRICE["test"] - penalty
    return 100.0 * e["initial_correct"] - 50.0 - PRICE["test"]


def summarize(name: str, rows: list[dict]) -> dict:
    out = {"run": name, "cells": {}}
    for cost in sorted({r["human_cost"] for r in rows}):
        here = [r for r in rows if r["human_cost"] == cost]
        by_policy = defaultdict(list)
        for r in here:
            by_policy[r["policy"]].append(r)
        cell = {}
        for policy, rs in by_policy.items():
            status = Counter(r["status"] for r in rs)
            scored = [r for r in rs if r["status"] in ("same", "gave_up")]
            entry = {"episodes": len(rs), "status": dict(status),
                     "off_recording": dict(Counter(f"{r['recorded']} -> {r['new']}, "
                                                   f"{'pass' if r['current_passed'] else 'fail' if r['current_passed'] is False else 'untested'}, "
                                                   f"{'asked' if r['asked'] else 'not asked'}, {r['repairs_before']} repairs"
                                                   for r in rs if r["status"] == "off_recording")),
                     "utility_as_run": live.estimate(live.by_problem(rs, lambda r: r["utility_as_run"]))}
            if status["off_recording"] == 0 and status["mismatch"] == 0:
                entry["utility_give_up"] = live.estimate(live.by_problem(scored, lambda r: r["utility"]))
                if policy in FIXED_RULES and all(r["test_and_quit"] is not None for r in rs):
                    entry["minus_test_and_quit"] = live.estimate(live.by_problem(
                        rs, lambda r: r["utility"] - r["test_and_quit"]))
            if policy == "fixed_retry" and all(r["test_and_quit"] is not None for r in rs):
                cell["test_and_quit"] = {"utility_give_up": live.estimate(live.by_problem(rs, lambda r: r["test_and_quit"])),
                                         "episodes": len(rs), "status": {}, "off_recording": {},
                                         "utility_as_run": live.estimate(live.by_problem(rs, lambda r: r["test_and_quit"]))}
            cell[policy] = entry
        scoreable = [p for p, v in cell.items() if "utility_give_up" in v and p != "test_and_quit"]
        diffs = {}
        for a in scoreable:
            for b in scoreable:
                if a < b:
                    diffs[f"{a} - {b}"] = live.paired(by_policy[a], by_policy[b], lambda r: r["utility"])
        out["cells"][f"{cost:g}"] = {"policies": cell, "paired_give_up": diffs}
    return out


def text(summary: dict) -> str:
    lines = [f"== {summary['run']}: give-up added to her column, worth -{summary.get('penalty', 0):g} (paper units; "
             "complete tasks, damaged descriptions; 95% bootstrap over problems)"]
    for cost, cell in summary["cells"].items():
        lines.append(f"\n-- human cost {cost}")
        for p, v in sorted(cell["policies"].items()):
            g = v.get("utility_give_up")
            a = v["utility_as_run"]
            gs = f"{g['est']:7.2f} [{g['lo']:6.2f}, {g['hi']:6.2f}]" if g else "   not scoreable (leaves the recording)"
            lines.append(f"  {p:20s} as run {a['est']:7.2f}   with give-up {gs}   {v['status']}")
            for k, n in sorted(v["off_recording"].items(), key=lambda x: -x[1]):
                lines.append(f"      off recording {n:4d}: {k}")
        for k, d in sorted(cell["paired_give_up"].items()):
            lines.append(f"    {k:42s} {d['est']:+6.2f} [{d['lo']:+6.2f}, {d['hi']:+6.2f}]")
    return "\n".join(lines)


def sweep_text(results: list[dict]) -> str:
    """Per human cost: each policy's utility by penalty, and the best scoreable planner minus each
    fixed rule."""
    name = results[0]["run"]
    lines = [f"== {name}: utility with give-up worth -G (paper units), by G; '-' = not scoreable"]
    for cost in results[0]["cells"]:
        lines.append(f"\n-- human cost {cost}")
        policies = sorted(results[0]["cells"][cost]["policies"])
        lines.append("  " + f"{'policy':20s}" + "".join(f"{'G=' + format(r['penalty'], 'g'):>9s}" for r in results))
        for p in policies:
            row = []
            for r in results:
                g = r["cells"][cost]["policies"][p].get("utility_give_up")
                row.append(f"{g['est']:9.2f}" if g else f"{'-':>9s}")
            lines.append(f"  {p:20s}" + "".join(row))
        lines.append("  planner (one_step_voi) minus rule, by G:")
        for rule in FIXED_RULES:
            row = []
            for r in results:
                d = r["cells"][cost]["paired_give_up"].get(f"{rule} - one_step_voi")
                row.append(f"{-d['est']:+.2f} [{-d['hi']:+.2f}, {-d['lo']:+.2f}]" if d else "-")
            lines.append(f"    - {rule:18s} " + "   ".join(f"G={r['penalty']:g}: {x}" for r, x in zip(results, row)))
        lines.append("  each rule minus 'test once, give up on a failure' (same episodes, exact), by G:")
        for rule in FIXED_RULES:
            row = []
            for r in results:
                d = r["cells"][cost]["policies"][rule].get("minus_test_and_quit")
                row.append(f"{d['est']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]" if d else "-")
            lines.append(f"    {rule:20s} " + "   ".join(f"G={r['penalty']:g}: {x}" for r, x in zip(results, row)))
        lines.append("  planner actions, gave up / followed recording / left it:")
        for p in ("one_step_voi", "pomdp", "one_step_voi_rounds", "pomdp_rounds"):
            if p in results[0]["cells"][cost]["policies"]:
                lines.append(f"    {p:20s} " + "  ".join(
                    f"G={r['penalty']:g}: " + "/".join(str(r["cells"][cost]["policies"][p]["status"].get(k, 0))
                                                       for k in ("gave_up", "same", "off_recording")) for r in results))
    return "\n".join(lines)


FIXED_RULES = ("always_ask", "fixed_escalation", "fixed_retry")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=list(RUNS))
    ap.add_argument("--rates", type=Path, default=RATES)
    ap.add_argument("--penalties", type=float, nargs="+", default=[0.0],
                    help="what leaving a task unsolved costs, paper units; give-up is worth -penalty. "
                         "50 (= C_ver) makes give-up no better than submitting failing code, i.e. no give-up")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rates = load_ask_rates(args.rates)
    args.out.mkdir(parents=True, exist_ok=True)
    sweep = len(args.penalties) > 1 or args.penalties != [0.0]
    for name in args.runs:
        results = []
        for penalty in args.penalties:
            s = run_one(name, RUNS[name], rates, penalty)
            stem = f"give_up_{name}" + (f"_G{penalty:g}" if sweep else "")
            (args.out / f"{stem}.json").write_text(json.dumps(s, indent=1))
            (args.out / f"{stem}.txt").write_text(text(s) + "\n")
            results.append(s)
        if sweep:
            (args.out / f"sweep_{name}.txt").write_text(sweep_text(results) + "\n")
            print(sweep_text(results))


if __name__ == "__main__":
    main()

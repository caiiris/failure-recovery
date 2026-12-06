"""Offline check on Q12's live E6 episodes: where would the planner decide differently with repair
rates by round and by repairs since the ask (repro/adapters/ask_rates.py, rates from Q9 + Q10
train) instead of her constant rates?

Each planner episode (one_step_voi, pomdp) is walked event by event. At every decision the state
her runner had is rebuilt (belief, actions left, tested, changed, asked, feedback, history). Her
controller with Q12's priors must reproduce the recorded action (the check that the state is
right). The round-indexed controller (rates by round, and a false-pass rate for code a repair
changed) is asked at the same state with its own belief. The first
decision where it differs is recorded; after it the recording no longer follows that policy, so
the walk stops. No model calls.

  .venv/bin/python -m repro.analysis.q12_decisions --out repro/experiments/<run>/eval
"""
from __future__ import annotations

import argparse
import ast
import gzip
import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from repro.adapters import SRC  # noqa: F401
from repro.adapters.ask_rates import AskRateController
from repro.analysis import replay_hec_rounds as rr

from real_policies import Controller, Priors, initial_belief, repair_belief, rollback_belief, test_belief  # noqa: E402

Q12 = Path("repro/experiments/2026-12-04_Q12_e6_hec_eval_32b/eval")
BUDGET = 7
PLANNERS = ("one_step_voi", "pomdp")


def train_rates() -> dict:
    rec = rr.load_recording()
    return rr.fit_rates(rec, sorted(rec), "ask_q")


def make_ours(policy: str, priors: Priors, rates: dict) -> AskRateController:
    return AskRateController(policy, priors, True, plain=rates["plain"], ask_first=rates["ask_first"],
                             ask_later=rates["ask_later"], false_pass_repaired=rates["false_pass_repaired"])


def walk(ep: dict, theirs: Controller, ours: AskRateController, priors: Priors) -> dict:
    versions = ast.literal_eval(ep["versions"]) if isinstance(ep["versions"], str) else ep["versions"]
    codes = [v["code"] for v in versions]
    original = codes[0]
    b_theirs = b_ours = initial_belief(priors)
    code, cache, history = original, {}, []
    rolled_back = asked = False
    next_version = 1
    for step, e in enumerate(ep["events"]):
        tested = code in cache
        feedback = cache.get(code)
        state = (BUDGET - step, tested, code != original, rolled_back, asked, original in cache, feedback, history)
        recorded = e["action"]
        mine = theirs.choose(b_theirs, *state)
        if mine != recorded:
            return {"status": "her_controller_mismatch", "step": step, "recorded": recorded, "hers": mine}
        alt = ours.choose(b_ours, *state)
        if alt != recorded:
            passed = feedback["passed"] if feedback else None
            repairs = sum(h["action"] == "debug" for h in history)
            return {"status": "differs", "step": step, "recorded": recorded, "ours": alt, "asked": asked,
                    "repairs_before": repairs, "current_passed": passed, "prefix": [h["action"] for h in history],
                    "p_correct_hers": b_theirs[1] + b_theirs[3], "p_correct_ours": b_ours[1] + b_ours[3]}
        if recorded == "submit":
            return {"status": "same"}
        if recorded == "test":
            passed = bool(e["passed"])
            cache[code] = {"passed": passed}
            b_theirs = test_belief(b_theirs, passed, priors)
            b_ours = ours.test_update(b_ours, passed, code != original)
        elif recorded == "debug":
            new = codes[next_version]
            next_version += 1
            if new == original and new != code:
                b_theirs, b_ours = rollback_belief(b_theirs), rollback_belief(b_ours)
            elif new != code:
                b_theirs = repair_belief(b_theirs, priors, asked)
                b_ours = ours.repair_update(b_ours, asked, history)
            code = new
        elif recorded == "ask":
            asked = True
        elif recorded == "rollback":
            code, rolled_back = original, True
            b_theirs, b_ours = rollback_belief(b_theirs), rollback_belief(b_ours)
        history.append({"action": recorded})
    return {"status": "same"}


def at_passing_repairs(ep: dict, ours: AskRateController, priors: Priors) -> list[str]:
    """Along the recorded path, the round-indexed controller's choice at every state where the
    recorded planner repaired code that had passed its visible tests (its own belief, same events)."""
    codes = [v["code"] for v in ep["versions"]]
    original = code = codes[0]
    cache, history, choices = {}, [], []
    asked, next_version, b = False, 1, initial_belief(priors)
    for step, e in enumerate(ep["events"]):
        a, fb = e["action"], cache.get(code)
        choice = ours.choose(b, BUDGET - step, fb is not None, code != original, False, asked, original in cache, fb, history)
        if a == "debug" and fb and fb["passed"]:
            choices.append(choice)
        if a == "submit":
            break
        if a == "test":
            cache[code] = {"passed": bool(e["passed"])}
            b = ours.test_update(b, bool(e["passed"]), code != original)
        elif a == "debug":
            new = codes[next_version]
            next_version += 1
            if new != code:
                b = ours.repair_update(b, asked, history)
            code = new
        elif a == "ask":
            asked = True
        history.append({"action": a})
    return choices


def at_visible_passes(ep: dict, ours: AskRateController, priors: Priors) -> list[tuple[str, str]]:
    """Along any recorded path, the round-indexed controller's choice at every state where the
    current code has passed its visible tests, with the kind of state."""
    codes = [v["code"] for v in ep["versions"]]
    original = code = codes[0]
    cache, history, choices = {}, [], []
    asked = rolled_back = False
    next_version, b = 1, initial_belief(priors)
    for step, e in enumerate(ep["events"]):
        a, fb = e["action"], cache.get(code)
        choice = ours.choose(b, BUDGET - step, fb is not None, code != original, rolled_back, asked,
                             original in cache, fb, history)
        if fb and fb["passed"]:
            where = ("repaired code" if code != original else "first attempt") + (", asked" if asked else "")
            choices.append((where, choice))
        if a == "submit":
            break
        if a == "test":
            cache[code] = {"passed": bool(e["passed"])}
            b = ours.test_update(b, bool(e["passed"]), code != original)
        elif a == "debug":
            new = codes[next_version]
            next_version += 1
            if new == original and new != code:
                b = rollback_belief(b)
            elif new != code:
                b = ours.repair_update(b, asked, history)
            code = new
        elif a == "ask":
            asked = True
        elif a == "rollback":
            code, rolled_back = original, True
            b = rollback_belief(b)
        history.append({"action": a})
    return choices


def kind(d: dict) -> str:
    if d["status"] != "differs":
        return d["status"]
    where = "after a visible pass" if d["current_passed"] else ("after a visible failure" if d["current_passed"] is False else "untested")
    return f"{d['recorded']} -> {d['ours']}, {where}, {'asked' if d['asked'] else 'not asked'}, {d['repairs_before']} repairs before"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--q12", type=Path, default=Q12)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rates = train_rates()
    runs = {r["human_cost"]: r["priors"] for r in json.loads((args.q12 / "runs.json").read_text())}
    episodes = [json.loads(l) for l in gzip.open(args.q12 / "episodes.jsonl.gz", "rt")]
    keys = ("plain", "ask_first", "ask_later", "false_pass_repaired", "round_counts")
    out = {"rates": {k: rates[k] for k in keys}, "by_cost": {}}
    lines = [f"rates (Q9 + Q10 train, realistic user): plain {rates['plain']}, first after ask {rates['ask_first']:.3f}, "
             f"later after ask {rates['ask_later']:.3f}, false pass of repaired code {rates['false_pass_repaired']:.3f}"]
    for cost, pr in sorted(runs.items()):
        priors = Priors(**pr)
        for policy in PLANNERS:
            theirs = Controller(policy, priors, True)
            ours = make_ours(policy, priors, rates)
            eps = [e for e in episodes if e["policy"] == policy and e["human_cost"] == cost]
            results = [walk(e, theirs, ours, priors) for e in eps]
            kinds = Counter(kind(d) for d in results)
            failed_first = sum(not e["events"][0].get("passed", True) for e in eps if e["events"][0]["action"] == "test")
            passing = Counter(c for e in eps for c in at_passing_repairs(
                e, make_ours(policy, priors, rates), priors))
            out["by_cost"][f"{cost:g}/{policy}"] = {"episodes": len(eps), "first_test_failed": failed_first,
                                                    "kinds": dict(kinds), "at_passing_repairs": dict(passing)}
            lines.append(f"\n== human cost {cost:g}, {policy}: {len(eps)} episodes, first test failed in {failed_first}")
            for k, c in kinds.most_common():
                lines.append(f"  {c:5d}  {k}")
            lines.append(f"  where it repaired code that passed ({sum(passing.values())} states), the round-indexed "
                         f"controller would: {dict(passing)}")
        everyone = [e for e in episodes if e["human_cost"] == cost]
        at_pass = defaultdict(Counter)
        for policy in PLANNERS:
            for e in everyone:
                for where, choice in at_visible_passes(e, make_ours(policy, priors, rates), priors):
                    at_pass[f"{policy}, {where}"][choice] += 1
        out["by_cost"][f"{cost:g}/at_visible_passes"] = {k: dict(v) for k, v in sorted(at_pass.items())}
        lines.append(f"\n== human cost {cost:g}: the round-indexed controller at every visible pass in all "
                     f"{len(everyone)} episodes (all policies' paths)")
        for k, v in sorted(at_pass.items()):
            lines.append(f"  {k}: {dict(v)}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ask_rates_train.json").write_text(json.dumps({
        "plain": list(rates["plain"]), "ask_first": rates["ask_first"], "ask_later": rates["ask_later"],
        "false_pass_repaired": rates["false_pass_repaired"], "counts": rates["round_counts"], "smoothing": "Beta(1,1)", "user": "realistic (ask_q)",
        "source": "Q9 + Q10 train, damaged descriptions, all 118 problems (repro.analysis.replay_hec_rounds.fit_rates)"}, indent=1))
    (args.out / "q12_decisions.json").write_text(json.dumps(out, indent=1))
    (args.out / "q12_decisions.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

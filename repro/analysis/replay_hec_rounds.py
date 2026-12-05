"""Offline replay on HumanEvalComm with up to 3 model calls and one ask (Q9 first attempts and round 1,
Q10's later rounds): every policy walks the same recorded outputs.

A8 replayed one call after a visible failure. Q10 continued each failed attempt along every
one-ask path with up to 3 repairs (repro/ask/hec_rounds.py), so here a policy can repair, ask
after one or two failed repairs, and repair again. The recorded node a request reaches:

  repair, no ask yet            F -> N1 -> N2 -> N3
  repair after an ask at F      Q1 -> Q2 -> Q3       (C1 -> C2 -> C3 with the ceiling user)
  ask after one repair          NQ2 -> NQ3           (NC2 -> NC3)
  ask after two repairs         NNQ3                 (NNC3)

The answer is kept for every later repair, as in her runner. A request the recording cannot answer
(repairing code that passed its visible tests, after a rollback, a 4th repair, a repair that would
revisit an earlier version, a fresh draw) returns the current code unchanged at full cost and is
counted as off-chain. `utility_upper` bounds what an episode could have scored had the recording
answered: from its first off-chain call on it is scored as submitted and correct with no further
cost (and never below its replayed utility). Differences against another policy's upper bound are
conservative for that policy.

Policies (budget 8 actions, 3 model calls):
  fixed_retry          test, repair on a failure, up to 3 repairs
  always_ask           test, ask on the first failure, then fixed_retry
  fixed_escalation     her policy: test, repair, ask after the first failed repair, repair
  pomdp, pomdp_ask     her planner with her constant rates, fitted as in A8: repair_success from
                       N1, the ask rate from Q1 (C1), the same for every repair after the ask
  pomdp_rounds, pomdp_ask_rounds   her planner with rates by round and by repairs since the ask
                       (repro/adapters/ask_rates.py): plain N1 / N2 / N3, first repair after the ask
                       pooled over Q1, NQ2, NNQ3, later repairs after it pooled over Q2, Q3, NQ3
  submit_untested, test_only       baselines
Rates are fitted on 4 of 5 folds over problems (A8's folds, Beta(1,1) smoothing), each over the
attempts whose parent failed its visible tests. Ask price C_human plus one model call, swept.

  .venv/bin/python -m repro.analysis.replay_hec_rounds --out repro/experiments/<run>/eval
"""
from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from repro.adapters import costs
from repro.adapters.ask_rates import AskRateController
from repro.adapters.run import COST_COLUMNS, default_break_ties, paper_utility
from repro.analysis import replay_hec as rh
from repro.analysis.replay import BOOT, FOLDS, SEED, ReplaySandbox, boot_mean, no_trace_files, smoothed
from repro.ask.hec_rounds import TREE

Q10 = Path("repro/experiments/2026-12-04_Q10_hec_rounds_32b/eval/rounds.jsonl")
BUDGET, MAX_CALLS = 8, 3
PREFIX = {"ask_q": "Q", "ask": "C"}
ASK_AT = {"F": "", "N1": "N", "N2": "NN"}
NO_ASK = ("fixed_retry", "pomdp", "pomdp_rounds")
ASK = ("always_ask", "fixed_escalation", "pomdp_ask", "pomdp_ask_rounds")
BASELINES = ("submit_untested", "test_only")
METRICS = ("utility", "utility_upper", "correct", "gave_up", "tests", "repairs", "asks", "off_chain")


# ---------------------------------------------------------------- recording

def load_recording(q9: Path = rh.Q9, q10: Path = Q10, dataset: str = "damaged") -> dict:
    """A8's recording, with each failed attempt's recorded nodes by name (N1, Q1, C1 from Q9)."""
    recording = rh.load_recording(q9, dataset)
    later = {}
    for line in q10.open():
        r = json.loads(line)
        if r.get("status") == "ok":
            later[f"{r['task_id']}#s{r['sample']}"] = r["nodes"]
    for p in recording.values():
        for a in p["attempts"]:
            a["nodes"] = {}
            if a["repairs"]:
                a["nodes"] = {"N1": a["repairs"]["none"], "Q1": a["repairs"]["ask_q"], "C1": a["repairs"]["ask"]}
                a["nodes"].update({n: rh.version(v) for n, v in later[a["key"]].items()})
    return recording


def node_depth(name: str) -> int:
    return 0 if name == "F" else int(name[-1])


def child(current: str, ask_at: str | None, user: str) -> str:
    d = node_depth(current) + 1
    return f"N{d}" if ask_at is None else f"{ASK_AT[ask_at]}{PREFIX[user]}{d}"


def recording_checks(recording: dict) -> dict:
    attempts = [a for p in recording.values() for a in p["attempts"]]
    failed = [a for a in attempts if not a["first"]["public"]]
    gaps = sum(parent in a["nodes"] and not a["nodes"][parent]["public"] and node not in a["nodes"]
               for a in failed for node, (parent, _) in TREE.items())
    return {"problems": len(recording), "first_attempts": len(attempts), "visible_failures": len(failed),
            "visible_failures_with_nodes": sum(bool(a["nodes"]) for a in failed),
            "nodes": dict(sorted(Counter(n for a in failed for n in a["nodes"]).items())),
            "missing_children_of_visible_failures": gaps}


def fit_rates(recording: dict, problems: list[str], user: str) -> dict:
    """A8's rates (her constant model) plus the rates by round and by repairs since the ask."""
    base = rh.fit_rates(recording, problems, user)
    failed = [a for q in problems for a in recording[q]["attempts"] if not a["first"]["public"] and a["nodes"]]
    x = PREFIX[user]

    def rate(pairs):
        n = s = 0
        for a in failed:
            for parent, node in pairs:
                up = a["first"] if parent == "F" else a["nodes"].get(parent)
                if up is not None and not up["public"] and node in a["nodes"]:
                    n += 1
                    s += a["nodes"][node]["correct"]
        return smoothed(s, n), n

    plain = [rate([("F", "N1")]), rate([("N1", "N2")]), rate([("N2", "N3")])]
    first = rate([("F", f"{x}1"), ("N1", f"N{x}2"), ("N2", f"NN{x}3")])
    later = rate([(f"{x}1", f"{x}2"), (f"{x}2", f"{x}3"), (f"N{x}2", f"N{x}3")])
    other = "C" if x == "Q" else "Q"
    wrong = [v for a in failed for n, v in a["nodes"].items() if other not in n and not v["correct"]]
    false_pass = smoothed(sum(v["public"] for v in wrong), len(wrong))
    return {**base, "plain": [r for r, _ in plain], "ask_first": first[0], "ask_later": later[0],
            "false_pass_repaired": false_pass,
            "round_counts": {"plain": [n for _, n in plain], "ask_first": first[1], "ask_later": later[1],
                             "false_pass_repaired": len(wrong)}}


# ---------------------------------------------------------------- replay

class RoundsAgent:
    """Answers repair calls from one attempt's recorded tree."""

    def __init__(self, attempt: dict, user: str):
        self.attempt, self.user = attempt, user
        self.nodes = {"F": attempt["first"], **attempt["nodes"]}
        self.at, self.ask_at = "F", None
        self.seen = {attempt["first"]["code"]}
        self.off_chain: list[str] = []
        self.calls, self.first_off_chain_call = 0, None
        self.registry = {}
        for v in [attempt["first"], *attempt["nodes"].values(), *attempt["others"]]:
            self.registry.setdefault(v["code"], v)

    def lookup(self, code: str) -> dict:
        current = self.nodes[self.at]
        return current if current["code"] == code else self.registry[code]

    def off(self, reason: str) -> None:
        self.off_chain.append(reason)
        if self.first_off_chain_call is None:
            self.first_off_chain_call = self.calls

    def generate_solution(self, problem, seed=None):
        self.calls += 1
        self.off("no_recorded_fresh_draw")
        return {"code": self.nodes[self.at]["code"]}

    def repair_solution(self, problem, code, visible_feedback, seed=None):
        self.calls += 1
        current = self.nodes[self.at]
        hinted = bool(visible_feedback.get("simulated_human_hint"))
        if code != current["code"]:
            reason = "repair_after_rollback"
        elif current["public"]:
            reason = "repair_of_passing_code"
        else:
            if hinted and self.ask_at is None:
                self.ask_at = self.at
            name = child(self.at, self.ask_at, self.user) if self.ask_at in (None, *ASK_AT) else None
            if name not in self.nodes:
                reason = "no_recorded_repair"
            elif self.nodes[name]["code"] in self.seen and self.nodes[name]["code"] not in (code, self.attempt["first"]["code"]):
                reason = "repair_revisits_earlier_version"
            else:
                self.at = name
                self.seen.add(self.nodes[name]["code"])
                return {"code": self.nodes[name]["code"]}
        self.off(reason)
        return {"code": code}


class AlwaysAsk(costs.GiveUpController):
    """Test; submit on a visible pass; on the first failure ask, then repair as fixed_retry."""

    def __init__(self, priors, break_ties=False):
        super().__init__("fixed_retry", priors, True, break_ties)

    def choose(self, belief, remaining, tested, changed, rolled_back, asked, original_tested, feedback, history):
        if remaining and tested and not feedback["passed"] and not asked:
            return "ask"
        return super().choose(belief, remaining, tested, changed, rolled_back, asked, original_tested, feedback, history)


def make_controller(policy: str, rates: dict, column: str, c_human: float | None):
    ties = default_break_ties(column)
    priors = replace(rh.priors_for(rates, column, c_human or 0.0, allow_human=c_human is not None), max_repairs=MAX_CALLS)
    hints = c_human is not None
    if policy == "always_ask":
        return AlwaysAsk(priors, ties), priors
    if policy.endswith("_rounds"):
        kind = policy.removesuffix("_rounds").removesuffix("_ask")
        return AskRateController(kind, priors, hints, ties, plain=rates["plain"], ask_first=rates["ask_first"],
                                 ask_later=rates["ask_later"]), priors
    return costs.GiveUpController(policy.removesuffix("_ask"), priors, hints, ties), priors


def replay_episode(attempt, user, controller, priors, column, c_human, workdir: Path, counter=[0]) -> dict:
    agent = RoundsAgent(attempt, user)
    task = {"task_id": attempt["key"], "split": "train", "prompt": "", "visible_tests": [],
            "human_hint": "recorded user answer"}
    counter[0] += 1
    trace = costs.run_trajectory(task, agent, ReplaySandbox(agent), controller.kind, priors, BUDGET, 0,
                                 workdir / str(counter[0]), initial_generation={"code": attempt["first"]["code"]},
                                 controller=controller)
    final = trace["versions"][trace["final_version"]]["code"]
    correct = agent.lookup(final)["correct"]
    price = rh.ask_price(column, c_human)
    u = paper_utility(trace, correct, column, ask_price=price)
    completed = [e for e in trace["events"] if e.get("status") == "completed"]
    done = [e["action"] for e in completed]
    ask_after = done[:done.index("ask")].count("debug") if "ask" in done else None
    upper = u["utility"]
    if agent.first_off_chain_call is not None:
        calls = [i for i, a in enumerate(done) if a in ("debug", "resample")]
        prefix = completed[:calls[agent.first_off_chain_call - 1] + 1]
        upper = max(upper, paper_utility({"events": prefix}, True, column, ask_price=price)["utility"])
    return {"utility": u["utility"], "utility_upper": upper, "correct": correct and u["submitted"], "gave_up": not u["submitted"],
            "tests": done.count("test"), "repairs": done.count("debug"), "asks": done.count("ask"),
            "off_chain": len(agent.off_chain), "off_chain_reasons": agent.off_chain, "ask_after": ask_after,
            "first_public": attempt["first"]["public"]}


def baseline(attempt, policy, column) -> dict:
    e = rh.baseline(attempt, policy, column)
    return {**e, "utility_upper": e["utility"], "ask_after": None, "first_public": attempt["first"]["public"]}


def replay(recording: dict, user: str, columns=rh.COLUMNS, c_humans=rh.C_HUMAN, folds=FOLDS, seed=SEED) -> dict:
    """(column, label) -> problem -> episodes; ask policies are labelled `policy@C_human`. Folds as A8."""
    ids = sorted(recording)
    order = np.random.default_rng(seed).permutation(len(ids))
    fold_of = {ids[i]: k % folds for k, i in enumerate(order)}
    episodes = defaultdict(lambda: defaultdict(list))
    fits = []
    with tempfile.TemporaryDirectory() as tmp, no_trace_files():
        for fold in range(folds):
            test = [q for q in ids if fold_of[q] == fold]
            rates = fit_rates(recording, [q for q in ids if fold_of[q] != fold], user)
            fits.append({"fold": fold, "n_eval_problems": len(test), **rates})
            for column in columns:
                runs = [(p, None) for p in NO_ASK] + [(p, c) for c in c_humans for p in ASK]
                for policy, c_human in runs:
                    label = policy if c_human is None else f"{policy}@{c_human:g}"
                    for q in test:
                        for a in recording[q]["attempts"]:
                            controller, priors = make_controller(policy, rates, column, c_human)
                            episodes[(column, label)][q].append(replay_episode(
                                a, user, controller, priors, column, c_human or 0.0, Path(tmp)))
                for policy in BASELINES:
                    for q in test:
                        for a in recording[q]["attempts"]:
                            episodes[(column, policy)][q].append(baseline(a, policy, column))
    return {"fold_of": fold_of, "fits": fits, "episodes": episodes}


# ---------------------------------------------------------------- summaries

def pairs(labels: list[str], c_humans=rh.C_HUMAN) -> list[tuple[str, str]]:
    out = [("pomdp_rounds", "pomdp"), ("pomdp_rounds", "fixed_retry"), ("pomdp_rounds", "test_only")]
    for c in c_humans:
        at = lambda p: f"{p}@{c:g}"
        out += [(at("pomdp_ask_rounds"), at("pomdp_ask")), (at("pomdp_ask_rounds"), "pomdp_rounds"),
                (at("pomdp_ask"), "pomdp"), (at("always_ask"), at("fixed_escalation")),
                (at("pomdp_ask_rounds"), at("fixed_escalation")), (at("pomdp_ask_rounds"), at("always_ask"))]
    return [(a, b) for a, b in out if a in labels and b in labels]


def ask_timing(eps: list[dict]) -> dict:
    """Among episodes whose first attempt failed its visible tests: share that asked after 0, 1, 2
    failed repairs, or never."""
    failed = [e for e in eps if not e["first_public"]]
    n = max(len(failed), 1)
    c = Counter("never" if e["ask_after"] is None else str(e["ask_after"]) for e in failed)
    return {k: c.get(k, 0) / n for k in ("0", "1", "2", "never")}


def summarize(result: dict, failed_first: bool = False) -> dict:
    """Per-problem means with 95% CIs over problems. failed_first: only the attempts that failed their
    visible tests (problems without one drop out), where the policies differ by what they do after
    a failure and none repairs code that passed."""
    episodes = result["episodes"]
    if failed_first:
        episodes = {k: {q: [e for e in es if not e["first_public"]] for q, es in v.items()} for k, v in episodes.items()}
        episodes = {k: {q: es for q, es in v.items() if es} for k, v in episodes.items()}
    ids = sorted({q for v in episodes.values() for q in v})
    table = {k: {q: {m: float(np.mean([(e[m] > 0) if m == "off_chain" else e[m] for e in es])) for m in METRICS}
                 for q, es in v.items()} for k, v in episodes.items()}
    out = {}
    for column in sorted({c for c, _ in table}):
        labels = [p for c, p in table if c == column]
        col = {}
        for p in labels:
            col[p] = {m: boot_mean({q: table[(column, p)][q][m] for q in ids}, ids) for m in METRICS}
            eps = [e for q in ids for e in episodes[(column, p)][q]]
            col[p]["ask_timing"] = ask_timing(eps)
            col[p]["off_chain_requests"] = dict(Counter(r for e in eps for r in e["off_chain_reasons"]))
        diff = lambda a, b, mb: boot_mean({q: table[(column, a)][q]["utility"] - table[(column, b)][q][mb] for q in ids}, ids)
        col["utility_differences"] = {f"{a} - {b}": diff(a, b, "utility") for a, b in pairs(labels)}
        col["conservative_differences"] = {f"{a} - upper({b})": diff(a, b, "utility_upper") for a, b in pairs(labels)}
        out[column] = col
    return {"n_problems": len(ids), "columns": out}


def text_report(summaries: dict, fits: list, checks: dict, user: str) -> str:
    lines = [f"recording: {json.dumps(checks)}", f"user: {user}", "fitted rates per fold (train folds):"]
    for f in fits:
        lines.append(f"  fold {f['fold']}: initial {f['initial_correct']:.3f}, false_pass {f['false_pass']:.3f}, "
                     f"her repair {f['repair_success']:.3f}, her ask {f['ask_success']:.3f}; by round: plain "
                     + " / ".join(f"{r:.3f}" for r in f["plain"])
                     + f", first after ask {f['ask_first']:.3f}, later after ask {f['ask_later']:.3f}")
    for group, summary in summaries.items():
        lines += section(group, summary)
    return "\n".join(lines) + "\n"


def section(group: str, summary: dict) -> list[str]:
    lines = []
    fmt = lambda s: f"{s['est']:7.2f} [{s['lo']:7.2f}, {s['hi']:7.2f}]"
    for column, col in summary["columns"].items():
        lines.append(f"\n== {group}, column {column} ({summary['n_problems']} problems)")
        lines.append(f"  {'policy':26s} {'utility [95% CI]':28s} upper    correct  gave_up  tests  repairs  asks  off_chain  "
                     "ask after 0/1/2 failed repairs (of failed first attempts)")
        for p, s in col.items():
            if p.endswith("_differences"):
                continue
            t = s["ask_timing"]
            lines.append(f"  {p:26s} {fmt(s['utility'])}  {s['utility_upper']['est']:7.2f}  {100 * s['correct']['est']:5.1f}%  "
                         f"{100 * s['gave_up']['est']:5.1f}%  {s['tests']['est']:5.2f}  {s['repairs']['est']:5.2f}  {s['asks']['est']:5.2f}   "
                         f"{100 * s['off_chain']['est']:5.1f}%    {100 * t['0']:4.1f} / {100 * t['1']:4.1f} / {100 * t['2']:4.1f}%")
        lines.append("  paired utility differences:")
        for k, s in col["utility_differences"].items():
            lines.append(f"    {k:52s} {fmt(s)}")
        lines.append("  conservative: utility minus the other policy's upper bound (off-chain episodes counted as correct):")
        for k, s in col["conservative_differences"].items():
            lines.append(f"    {k:52s} {fmt(s)}")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--datasets", nargs="+", choices=rh.DATASETS, default=list(rh.DATASETS))
    ap.add_argument("--users", nargs="+", choices=rh.USERS, default=list(rh.USERS))
    ap.add_argument("--folds", type=int, default=FOLDS)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        recording = load_recording(dataset=name)
        checks = recording_checks(recording)
        for user in args.users:
            result = replay(recording, user, folds=args.folds)
            summaries = {"all attempts": summarize(result), "first attempt failed its visible tests": summarize(result, True)}
            stem = f"replay_rounds_{name}_{user}"
            (args.out / f"{stem}.json").write_text(json.dumps(
                {"dataset": name, "user": user, "checks": checks, "budget": BUDGET, "max_calls": MAX_CALLS,
                 "c_human": list(rh.C_HUMAN), "folds": args.folds, "seed": SEED, "bootstrap": BOOT,
                 "fits": result["fits"], "break_ties": {c: default_break_ties(c) for c in COST_COLUMNS},
                 "summary": summaries}, indent=1))
            report = text_report(summaries, result["fits"], checks, user)
            (args.out / f"{stem}.txt").write_text(report)
            print(report, flush=True)


if __name__ == "__main__":
    main()

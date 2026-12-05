"""Offline replay on HumanEvalComm (Q9 train split): every policy walks the same recorded outputs.

Q9 recorded, for each first attempt (damaged or original description, 3 samples per task), and
for each attempt that failed its visible tests, one call per condition on that same attempt:
  none    plain repair (failed code + visible-test feedback)
  ask_q   the agent's clarifying questions, a simulated user's answers, then a repair
  ask     the whole original description, then a repair (ceiling)
  fresh   a new attempt from the damaged description
So the recording answers exactly one model call after a visible failure. The replay therefore
uses max_repairs = 1: test, then repair, ask-and-repair or resample (or submit / give up), then
test and stop. A request the recording cannot answer (repairing code that passed its visible
tests, repairing after a rollback or after a fresh draw) returns the current code unchanged at
full cost and is counted as off-chain.

ASK. After an ask, the next repair returns the recorded `ask_q` repair (`--user ask_q`, the
realistic user) or the `ask` repair (`--user ask`, the ceiling). Her model scores a repair after
an ask with helpful_repair / misleading_repair; both are set to the fitted rate of the chosen
user, as `run.py --ask-success` does. An ask costs C_human plus one model call (the question
call; with the ceiling user no question is written, but it is priced the same so the two users
differ only in what the repair receives). C_human is swept.

Rates (5 folds over problems, Beta(1,1) smoothing, training folds only): initial_correct and
false_pass from first attempts, repair_success from `none`, the ask rate from `ask_q` or `ask`,
resample_success from `fresh`, all over first attempts that failed their visible tests.
true_pass is 1 by the strict label (visible and hidden tests).

  .venv/bin/python -m repro.analysis.replay_hec --out repro/experiments/<run>/eval
"""
from __future__ import annotations

import argparse
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from repro.adapters import costs
from repro.adapters import resample as rs
from repro.adapters.run import COST_COLUMNS, cost_priors, default_break_ties, paper_utility, priors_class
from repro.analysis.replay import BOOT, FOLDS, SEED, ReplaySandbox, baseline_episode, boot_mean, no_trace_files, smoothed

Q9 = Path("repro/experiments/2026-12-04_Q9_hec_ask_train_t07_32b/eval/trajectories.jsonl")
DATASETS = ("damaged", "original")
USERS = ("ask_q", "ask")
COLUMNS = ("tara", "fast", "slow")
TARA_SCALE = 5.0  # her costs x5 = the tara column in paper units (INTEGRATION.md I15)
C_HUMAN = (0.0, 6.5, 20.0, 50.0)  # paper units; 6.5 is her human_cost 1.3 x5
BUDGET, MAX_CALLS = 7, 1
NO_ASK = ("fixed_retry", "fixed_resample", "one_step_voi", "pomdp", "pomdp_resample")
ASK = ("always_ask", "one_step_voi_ask", "pomdp_ask", "pomdp_resample_ask")
BASELINES = ("submit_untested", "test_only")
METRICS = ("utility", "correct", "gave_up", "tests", "repairs", "asks", "resamples", "off_chain")


# ---------------------------------------------------------------- recording

def version(record: dict) -> dict:
    return {"code": record["code"], "public": bool(record["visible_passed"]), "correct": bool(record["correct"])}


def load_recording(path: Path = Q9, dataset: str = "damaged") -> dict:
    """problem_id -> {"attempts": [...]}; an attempt has its first version, the recorded calls on it
    (`repairs`: condition -> version) and its task's other first attempts (`others`)."""
    rows = [json.loads(line) for line in path.open()]
    rows = [r for r in rows if r.get("status") == "ok" and (r["category"] == "original") == (dataset == "original")]
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(r)
    recording = defaultdict(lambda: {"attempts": []})
    for task, group in sorted(by_task.items()):
        group.sort(key=lambda r: r["sample"])
        for r in group:
            recording[r["problem_id"]]["attempts"].append({
                "key": f"{task}#s{r['sample']}", "task_id": task, "category": r["category"],
                "first": version(r["first"]),
                "repairs": {c: version(v) for c, v in r["repairs"].items()},
                "others": [version(o["first"]) for o in group if o is not r]})
    return dict(recording)


def recording_checks(recording: dict) -> dict:
    attempts = [a for p in recording.values() for a in p["attempts"]]
    failed = [a for a in attempts if not a["first"]["public"]]
    versions = [v for a in attempts for v in [a["first"], *a["repairs"].values()]]
    return {"problems": len(recording), "first_attempts": len(attempts),
            "first_attempt_correct": sum(a["first"]["correct"] for a in attempts),
            "visible_failures": len(failed),
            "visible_failures_with_calls": sum(bool(a["repairs"]) for a in failed),
            "calls_on_visible_passes": sum(bool(a["repairs"]) for a in attempts if a["first"]["public"]),
            "conditions": sorted({c for a in attempts for c in a["repairs"]}),
            "correct_without_visible_pass": sum(v["correct"] and not v["public"] for v in versions)}


def reach(original: dict) -> dict:
    """problem -> True if the intact description is solved in at least half its samples (Q9's split)."""
    return {q: np.mean([a["first"]["correct"] for a in p["attempts"]]) >= 0.5 for q, p in original.items()}


def fit_rates(recording: dict, problems: list[str], user: str) -> dict:
    attempts = [a for q in problems for a in recording[q]["attempts"]]
    wrong = [a["first"] for a in attempts if not a["first"]["correct"]]
    failed = [a for a in attempts if not a["first"]["public"] and a["repairs"]]
    rate = lambda c: smoothed(sum(a["repairs"][c]["correct"] for a in failed), len(failed))
    return {"initial_correct": smoothed(sum(a["first"]["correct"] for a in attempts), len(attempts)),
            "false_pass": smoothed(sum(v["public"] for v in wrong), len(wrong)),
            "repair_success": rate("none"), "ask_success": rate(user), "resample_success": rate("fresh"),
            "counts": {"first_attempts": len(attempts), "wrong_first_attempts": len(wrong),
                       "visible_failures_with_calls": len(failed)}}


# ---------------------------------------------------------------- controllers

def ask_price(column: str, c_human: float) -> float:
    """Paper units: the human's time plus the question call."""
    return c_human + COST_COLUMNS[column]["model_call"]


def priors_for(rates: dict, column: str, c_human: float, allow_human: bool):
    scale = TARA_SCALE if column == "tara" else 1.0
    return priors_class(column)(
        initial_correct=rates["initial_correct"], false_pass=rates["false_pass"], true_pass=1.0,
        repair_success=rates["repair_success"], helpful_repair=rates["ask_success"],
        misleading_repair=rates["ask_success"], human_reliability=0.5, human_cost=ask_price(column, c_human) / scale,
        allow_human=allow_human, max_repairs=MAX_CALLS, **cost_priors(column))


class AlwaysAsk(costs.GiveUpController):
    """Test; submit on a visible pass; on a failure ask once, then repair as fixed_retry."""

    def __init__(self, priors, break_ties=False):
        super().__init__("fixed_retry", priors, True, break_ties)

    def choose(self, belief, remaining, tested, changed, rolled_back, asked, original_tested, feedback, history):
        if remaining and tested and not feedback["passed"] and not asked and not changed:
            return "ask"
        return super().choose(belief, remaining, tested, changed, rolled_back, asked, original_tested, feedback, history)


def make_controller(policy: str, priors, rates: dict, column: str):
    ties = default_break_ties(column)
    if policy == "always_ask":
        return AlwaysAsk(priors, ties)
    base = policy.removesuffix("_ask")
    hints = policy.endswith("_ask")
    if base in rs.RESAMPLE_POLICIES:
        return costs.PaperResampleController(base, priors, hints, rates["resample_success"], None, ties)
    return costs.GiveUpController(base, priors, hints, ties)


# ---------------------------------------------------------------- replay

class HecAgent:
    """Answers the one recorded call after a visible failure, and fresh draws."""

    def __init__(self, attempt: dict, user: str):
        self.attempt, self.user = attempt, user
        self.current = attempt["first"]
        fresh = [attempt["repairs"]["fresh"]] if "fresh" in attempt["repairs"] else []
        self.fresh = fresh + list(attempt["others"])
        self.called = False
        self.off_chain: list[str] = []
        self.registry = {}
        for v in [attempt["first"], *attempt["repairs"].values(), *attempt["others"]]:
            self.registry.setdefault(v["code"], v)

    def lookup(self, code: str) -> dict:
        return self.current if self.current["code"] == code else self.registry[code]

    def generate_solution(self, problem, seed=None):
        pool = self.fresh if not self.attempt["first"]["public"] else self.attempt["others"]
        if self.called or not pool:
            self.off_chain.append("no_recorded_fresh_draw")
            return {"code": self.current["code"]}
        self.called = True
        self.current = pool[0]
        return {"code": self.current["code"]}

    def repair_solution(self, problem, code, visible_feedback, seed=None):
        first = self.attempt["first"]
        if code != self.current["code"]:
            reason = "repair_after_rollback"
        elif self.current is not first:
            reason = "no_recorded_repair"
        elif first["public"]:
            reason = "repair_of_passing_code"
        elif self.called:
            reason = "no_recorded_repair"
        else:
            condition = self.user if visible_feedback.get("simulated_human_hint") else "none"
            self.called = True
            self.current = self.attempt["repairs"][condition]
            return {"code": self.current["code"]}
        self.off_chain.append(reason)
        return {"code": code}


def replay_episode(attempt, user, policy, controller, priors, column, c_human, workdir: Path, counter=[0]) -> dict:
    agent = HecAgent(attempt, user)
    task = {"task_id": attempt["key"], "split": "train", "prompt": "", "visible_tests": [],
            "human_hint": "recorded user answer"}
    counter[0] += 1
    trace = costs.run_trajectory(task, agent, ReplaySandbox(agent), policy, priors, BUDGET, 0,
                                 workdir / str(counter[0]), initial_generation={"code": attempt["first"]["code"]},
                                 controller=controller)
    final = trace["versions"][trace["final_version"]]["code"]
    correct = agent.lookup(final)["correct"]
    u = paper_utility(trace, correct, column, ask_price=ask_price(column, c_human))
    done = [e["action"] for e in trace["events"] if e.get("status") == "completed"]
    return {"utility": u["utility"], "correct": correct and u["submitted"], "gave_up": not u["submitted"],
            "tests": done.count("test"), "repairs": done.count("debug"), "asks": done.count("ask"),
            "resamples": done.count("resample"), "off_chain": len(agent.off_chain), "off_chain_reasons": agent.off_chain}


def baseline(attempt, policy, column) -> dict:
    e = baseline_episode({"attempts": [attempt]}, 0, policy, column)
    return {**{m: e.get(m, 0) for m in METRICS}, "off_chain_reasons": []}


def replay(recording: dict, user: str, columns=COLUMNS, c_humans=C_HUMAN, folds=FOLDS, seed=SEED) -> dict:
    """(column, policy label) -> problem -> episodes. Ask policies are labelled `policy@C_human`."""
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
                    priors = priors_for(rates, column, c_human or 0.0, allow_human=c_human is not None)
                    controller = make_controller(policy, priors, rates, column)
                    label = policy if c_human is None else f"{policy}@{c_human:g}"
                    for q in test:
                        for a in recording[q]["attempts"]:
                            episodes[(column, label)][q].append(replay_episode(
                                a, user, policy.removesuffix("_ask"), controller, priors, column,
                                c_human or 0.0, Path(tmp)))
                for policy in BASELINES:
                    for q in test:
                        for a in recording[q]["attempts"]:
                            episodes[(column, policy)][q].append(baseline(a, policy, column))
    return {"fold_of": fold_of, "fits": fits, "episodes": episodes}


# ---------------------------------------------------------------- summaries

def per_problem(eps: dict) -> dict:
    return {q: {m: float(np.mean([(e[m] > 0) if m == "off_chain" else e[m] for e in es])) for m in METRICS}
            for q, es in eps.items()}


def pairs(labels: list[str]) -> list[tuple[str, str]]:
    out = [(p, "test_only") for p in labels if p != "test_only"]
    out += [("pomdp", "one_step_voi"), ("pomdp_resample", "pomdp")]
    for p in labels:
        if "@" in p:
            policy = p.split("@")[0]
            out.append((p, "pomdp" if policy != "pomdp_resample_ask" else "pomdp_resample"))
    return [(a, b) for a, b in out if a in labels and b in labels]


def summarize(result: dict, groups: dict) -> dict:
    table = {k: per_problem(v) for k, v in result["episodes"].items()}
    out = {}
    for gname, ids in groups.items():
        g = {}
        for column in sorted({c for c, _ in table}):
            labels = [p for c, p in table if c == column]
            col = {}
            for p in labels:
                pp = table[(column, p)]
                col[p] = {m: boot_mean({q: pp[q][m] for q in ids}, ids) for m in METRICS}
                reasons = defaultdict(int)
                for q in ids:
                    for e in result["episodes"][(column, p)][q]:
                        for r in e["off_chain_reasons"]:
                            reasons[r] += 1
                col[p]["off_chain_requests"] = dict(reasons)
            col["utility_differences"] = {
                f"{a} - {b}": boot_mean({q: table[(column, a)][q]["utility"] - table[(column, b)][q]["utility"]
                                         for q in ids}, ids) for a, b in pairs(labels)}
            g[column] = col
        out[gname] = {"n_problems": len(ids), "columns": g}
    return out


def text_report(summary: dict, fits: list, checks: dict, user: str) -> str:
    lines = [f"recording: {json.dumps(checks)}", f"user: {user}", "fitted rates per fold (train folds):"]
    for f in fits:
        lines.append(f"  fold {f['fold']}: " + ", ".join(f"{k} {f[k]:.3f}" for k in
                     ("initial_correct", "false_pass", "repair_success", "ask_success", "resample_success")))
    fmt = lambda s: f"{s['est']:7.2f} [{s['lo']:7.2f}, {s['hi']:7.2f}]"
    for gname, g in summary.items():
        for column, col in g["columns"].items():
            lines.append(f"\n== {gname} ({g['n_problems']} problems), column {column}")
            lines.append(f"  {'policy':26s} {'utility [95% CI]':28s} correct  gave_up  tests  repairs  asks  "
                         f"resamples  off_chain")
            for p, s in col.items():
                if p == "utility_differences":
                    continue
                lines.append(f"  {p:26s} {fmt(s['utility'])}  {100 * s['correct']['est']:5.1f}%  "
                             f"{100 * s['gave_up']['est']:5.1f}%  {s['tests']['est']:5.2f}  {s['repairs']['est']:5.2f}  "
                             f"{s['asks']['est']:5.2f}  {s['resamples']['est']:5.2f}      {100 * s['off_chain']['est']:5.1f}%")
            lines.append("  paired utility differences:")
            for k, s in col["utility_differences"].items():
                lines.append(f"    {k:46s} {fmt(s)}")
    return "\n".join(lines) + "\n"


def plot(summary: dict, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = summary["all"]["columns"]
    fig, axes = plt.subplots(1, len(cols), figsize=(6 * len(cols), 7), sharey=True)
    for ax, (column, col) in zip(np.atleast_1d(axes), cols.items()):
        labels = [p for p in col if p != "utility_differences"]
        est = [col[p]["utility"]["est"] for p in labels]
        err = [[e - col[p]["utility"]["lo"] for p, e in zip(labels, est)],
               [col[p]["utility"]["hi"] - e for p, e in zip(labels, est)]]
        ax.errorbar(est, range(len(labels)), xerr=err, fmt="o", capsize=3)
        ax.axvline(col["test_only"]["utility"]["est"], ls=":", c="gray")
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
        c = COST_COLUMNS[column]
        ax.set_title(f"{column} column (R {c['reward']:g}, C_ver {c['verify']:g})")
        ax.set_xlabel("utility per problem (paper units), 95% CI")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    ap.add_argument("--users", nargs="+", choices=USERS, default=list(USERS))
    ap.add_argument("--folds", type=int, default=FOLDS)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    original = load_recording(Q9, "original")
    within = reach(original)
    for name in args.datasets:
        recording = original if name == "original" else load_recording(Q9, name)
        checks = recording_checks(recording)
        ids = sorted(recording)
        groups = {"all": ids, "within_reach": [q for q in ids if within.get(q)],
                  "beyond_reach": [q for q in ids if not within.get(q)]}
        for user in args.users:
            result = replay(recording, user, folds=args.folds)
            summary = summarize(result, groups)
            stem = f"replay_hec_{name}_{user}"
            (args.out / f"{stem}.json").write_text(json.dumps(
                {"dataset": name, "user": user, "checks": checks, "budget": BUDGET, "max_calls": MAX_CALLS,
                 "c_human": list(C_HUMAN), "folds": args.folds, "seed": SEED, "bootstrap": BOOT,
                 "fits": result["fits"], "break_ties": {c: default_break_ties(c) for c in COLUMNS},
                 "summary": summary}, indent=1))
            report = text_report(summary, result["fits"], checks, user)
            (args.out / f"{stem}.txt").write_text(report)
            plot(summary, args.out / f"{stem}.png", f"Offline replay, HumanEvalComm {name}, user {user}")
            print(report)


if __name__ == "__main__":
    main()

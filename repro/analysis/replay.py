"""Offline replay of the controllers over saved model outputs, with cross-fitted rates (no model calls).

Instead of each policy making live model calls, every policy walks through the same recording,
as Papamarkou et al. (2606.24453) evaluate their controllers. A recording holds, per problem:
  first attempts  each with code, public-test result and strict label (public AND hidden tests)
  repair chains   for each first attempt that failed its public tests, the `multi_none` repairs of
                  the hint pilots: each round is a fresh call on the latest code and its public
                  feedback (the adapter's repair_solution), stopping at a public pass, up to 3
  fresh draws     the problem's other first attempts (RESAMPLE)
Datasets:
  q7        LCB v2 (S*'s LeetCode part, 235 problems, 2023-24), 3 first attempts, 1 repair chain (Q7)
  lcb_post  F1's 45 post-release LCB medium problems, 3 first attempts, 2 repair chains (Q2 pool, Q5)
  lcb_pre   F1's pre-release LCB medium problems, 3 first attempts, 2 repair chains (Q6)

Episodes run through Tara's loop as wrapped in repro.adapters.costs (her controllers; give-up and
paper costs in the fast/slow columns), with a replay agent and test runner that read the
recording. Every first attempt is an episode start; with 2 chains each start is replayed twice.

Cross-fitting: problems are split into 5 folds; the controllers' rates are fitted on 4 folds
(counts as in src/fit_real_model.py: Beta(1, 1) smoothing, true_pass 1 by the strict label) and
the policies replayed on the 5th. preserve_correct is not measured (no chain repairs correct
code) and stays at her default. RESAMPLE's success q is P(another first attempt is correct |
this one failed its public tests) on the training folds (A2's method).

Attempt-indexed repair rates (E3c, repro/adapters/attempt_rates.py): the `*_by_attempt` policies
are the planners with p_k = P(k-th repair correct | earlier repairs failed), fitted per round on
the training folds, in place of the pooled repair_success. The `*_two_type` policies get their
p_k from a two-type fit on the same folds (a share of failed first attempts is fixable, each
repair fixes one with a fixed rate; maximum likelihood over each attempt's chains together),
which has 2 parameters instead of one per round.

best_baseline: in each fold, whichever of submit_untested and test_only has the higher utility on
the training folds, replayed on the held-out fold. Every policy is compared with it, so the
comparison does not pick the baseline on the data it is scored on.

Fresh draws: a problem has only its other first attempts (usually 2). Once they are used, a
RESAMPLE policy continues as the same policy without RESAMPLE (planners: her planner; restart
schedules: fixed_retry; fixed_resample: stop), with the model calls it has left. Its planner
still assumes RESAMPLE stays available when it looks ahead.

Off the recording: a request with no recorded outcome (repairing code that passed its public
tests, repairing after a rollback, a 4th repair, a repair that would revisit an earlier version)
returns the current code unchanged; the call is still charged. Every such request is counted per
policy.

  .venv/bin/python -m repro.analysis.replay --out repro/experiments/<run>/eval
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np

from repro.adapters import attempt_rates as ar
from repro.adapters import costs
from repro.adapters import resample as rs
from repro.adapters.run import COST_COLUMNS, cost_priors, default_break_ties, paper_utility, priors_class

EXP = Path("repro/experiments")
DATASETS = {
    "q7": {"gen": EXP / "2026-12-03_Q7_sstar_v2_selfdebug_32b/gen/qwen25_32b",
           "chains": [EXP / "2026-12-03_Q7_sstar_v2_selfdebug_32b/eval/trajectories.jsonl"], "difficulty": "all"},
    "lcb_post": {"gen": EXP / "2026-12-02_F1_lcb_medium_32b_modal/qwen25_32b",
                 "chains": [EXP / "2026-12-03_Q5_debug_reasoning_32b/eval/trajectories.jsonl"],
                 "difficulty": "medium", "release": "post"},
    "lcb_pre": {"gen": EXP / "2026-12-02_F1_lcb_medium_32b_modal/qwen25_32b",
                "chains": [EXP / "2026-12-03_Q6_repair_seen_32b/eval/trajectories.jsonl"],
                "difficulty": "medium", "release": "pre"},
}
CHAIN_CONDITION = "multi_none"
HER_POLICIES = ("fixed_retry", "fixed_rollback", "one_step_voi", "pomdp")
BY_ATTEMPT = {"one_step_voi_by_attempt": "one_step_voi", "pomdp_by_attempt": "pomdp",
              "pomdp_resample_by_attempt": "pomdp_resample"}
TWO_TYPE = {"one_step_voi_two_type": "one_step_voi", "pomdp_two_type": "pomdp"}
ATTEMPT_RATES = {**{p: "repair_by_round" for p in BY_ATTEMPT}, **{p: "repair_two_type" for p in TWO_TYPE}}
POLICIES = HER_POLICIES + rs.RESAMPLE_POLICIES + tuple(BY_ATTEMPT) + tuple(TWO_TYPE)
# What a RESAMPLE policy becomes once the problem's fresh draws are used up.
WITHOUT_RESAMPLE = {"pomdp_resample": "pomdp", "one_step_voi_resample": "one_step_voi",
                    "restart_cutoff1": "fixed_retry", "restart_cutoff2": "fixed_retry",
                    "restart_luby": "fixed_retry", "fixed_resample": "fixed_retry"}
BASELINES = ("submit_untested", "test_only")
COLUMNS = ("tara", "fast", "slow")
BUDGET, MAX_REPAIRS, FOLDS, SEED, BOOT = 7, 3, 5, 42, 1000
PAIRS = (("pomdp", "one_step_voi"), ("pomdp_resample", "pomdp"), ("pomdp", "test_only"),
         ("pomdp_by_attempt", "pomdp"), ("pomdp_by_attempt", "test_only"), ("pomdp_by_attempt", "submit_untested"),
         ("pomdp_by_attempt", "one_step_voi_by_attempt"), ("pomdp_resample_by_attempt", "pomdp_by_attempt"),
         ("pomdp_two_type", "pomdp_by_attempt"))


# ---------------------------------------------------------------- recordings

def strict(record: dict) -> bool:
    return bool(record["L2_public_tests"]) and record["Y"] == 1


def first_attempt_code(gen: Path, iid: str, pid: int) -> str:
    from repro.paper_code.lcb_harness import extract_code
    return extract_code((gen / "raw_responses" / f"{iid}_p{pid}.txt").read_text())


def problem_ids(spec: dict, ids: set[str]) -> tuple[set[str], dict]:
    from repro.adapters.lcb_tasks import QWEN25_CODER_32B_RELEASE, select_problems
    meta = {str(p["question_id"]): p for p in select_problems(spec["difficulty"], None) if str(p["question_id"]) in ids}
    if "release" in spec:
        post = {q for q, p in meta.items() if p["contest_date"][:10] > QWEN25_CODER_32B_RELEASE}
        keep = post if spec["release"] == "post" else set(meta) - post
        meta = {q: p for q, p in meta.items() if q in keep}
    return set(meta), meta


def regrade_private(jobs: dict, meta: dict, cache_path: Path, workers: int = 8) -> dict:
    """(iid, code) -> all private tests pass, cached by sha256 of iid and code."""
    from repro.adapters.lcb_tasks import LCBTests
    from repro.ask.hint_pilot import grade
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    key = lambda iid, code: hashlib.sha256(f"{iid}\0{code}".encode()).hexdigest()
    todo = {key(i, c): (i, c) for i, c in jobs if key(i, c) not in cache}
    if todo:
        cases = LCBTests([meta[i] for i in sorted({i for i, _ in todo.values()})]).problems
        ok = lambda item: all(grade(item[1], cases[item[0]]["private"], cases[item[0]]["starter_code"]))
        with ThreadPoolExecutor(workers) as pool:
            for k, v in zip(todo, pool.map(ok, todo.values())):
                cache[k] = bool(v)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache))
    return {(i, c): cache[key(i, c)] for i, c in jobs}


def build_recording(name: str, cache_dir: Path) -> dict:
    """problem id -> {"difficulty", "attempts": [{"key", "first": version, "chains": {sample: [version]}}]};
    version = {"code", "public", "correct"}."""
    spec = DATASETS[name]
    records = [json.loads(l) for l in (spec["gen"] / "critic_results.jsonl").read_text().splitlines() if l.strip()]
    ids, meta = problem_ids(spec, {r["instance_id"] for r in records})
    rows = [json.loads(l) for path in spec["chains"] for l in path.read_text().splitlines()]
    rows = [r for r in rows if r["condition"] == CHAIN_CONDITION and r["instance_id"] in ids]
    graded = regrade_private({(r["instance_id"], x["code"]) for r in rows for x in r["rounds"]}, meta,
                             cache_dir / f"strict_cache_{name}.json")
    chains = defaultdict(dict)
    for r in rows:
        chains[r["key"]][r.get("sample", 0)] = [
            {"code": x["code"], "public": all(x["public_ok"]),
             "correct": all(x["public_ok"]) and graded[(r["instance_id"], x["code"])]} for x in r["rounds"]]
    out = {}
    for rec in sorted(records, key=lambda r: (r["instance_id"], r["patch_id"])):
        q = rec["instance_id"]
        if q not in ids:
            continue
        key = f"{q}_p{rec['patch_id']}"
        problem = out.setdefault(q, {"difficulty": meta[q]["difficulty"], "attempts": []})
        problem["attempts"].append({"key": key, "chains": chains.get(key, {}),
                                    "first": {"code": first_attempt_code(spec["gen"], q, rec["patch_id"]),
                                              "public": bool(rec["L2_public_tests"]), "correct": strict(rec)}})
    return out


def recording_checks(recording: dict, name: str) -> dict:
    spec = DATASETS[name]
    pool = {}
    for path in spec["chains"]:
        pool_path = path.parent / "pool.jsonl"
        if pool_path.exists():
            pool.update({json.loads(l)["key"]: json.loads(l)["code"] for l in pool_path.read_text().splitlines()})
    attempts = [a for p in recording.values() for a in p["attempts"]]
    versions = [a["first"] for a in attempts] + [v for a in attempts for c in a["chains"].values() for v in c]
    failed = [a for a in attempts if not a["first"]["public"]]
    return {"problems": len(recording), "first_attempts": len(attempts),
            "first_attempt_correct": sum(a["first"]["correct"] for a in attempts),
            "public_failures": len(failed), "public_failures_with_chain": sum(bool(a["chains"]) for a in failed),
            "chains": sum(len(a["chains"]) for a in attempts),
            "chain_repairs": sum(len(c) for a in attempts for c in a["chains"].values()),
            "correct_without_public_pass": sum(v["correct"] and not v["public"] for v in versions),
            "pool_code_mismatch": sum(pool[a["key"]] != a["first"]["code"] for a in attempts if a["key"] in pool)}


# ---------------------------------------------------------------- fitting

def smoothed(successes: int, total: int) -> float:
    return (successes + 1) / (total + 2)


def fit_rates(recording: dict, problems: list[str]) -> dict:
    first = [a["first"] for q in problems for a in recording[q]["attempts"]]
    versions = {}
    repairs = [0, 0]
    by_round = [[0, 0] for _ in range(MAX_REPAIRS)]
    fresh = [0.0, 0]
    for q in problems:
        attempts = recording[q]["attempts"]
        for i, a in enumerate(attempts):
            versions[(q, a["first"]["code"])] = a["first"]
            for chain in a["chains"].values():
                parent = a["first"]
                for k, v in enumerate(chain):
                    versions[(q, v["code"])] = v
                    if not parent["correct"]:
                        repairs[0] += v["correct"]
                        repairs[1] += 1
                        if k < MAX_REPAIRS:
                            by_round[k][0] += v["correct"]
                            by_round[k][1] += 1
                    parent = v
            if not a["first"]["public"] and len(attempts) > 1:
                others = [b["first"]["correct"] for j, b in enumerate(attempts) if j != i]
                fresh[0] += sum(others) / len(others)
                fresh[1] += 1
    wrong = [v for v in versions.values() if not v["correct"]]
    share, fix = two_type_fit(recording, problems)
    return {"initial_correct": smoothed(sum(v["correct"] for v in first), len(first)),
            "false_pass": smoothed(sum(v["public"] for v in wrong), len(wrong)),
            "repair_success": smoothed(*repairs),
            "repair_by_round": [smoothed(*c) for c in by_round],
            "two_type": {"share_fixable": share, "fix_rate": fix},
            "repair_two_type": list(ar.two_type_rates(share, fix, MAX_REPAIRS)),
            "resample_success": (fresh[0] + 1) / (fresh[1] + 2),
            "counts": {"first_attempts": len(first), "wrong_versions": len(wrong), "repairs_of_wrong_code": repairs[1],
                       "repairs_by_round": [c[1] for c in by_round], "failed_attempts_for_resample": fresh[1]}}


GRID = np.linspace(0.005, 0.995, 199)


def two_type_fit(recording: dict, problems: list[str]) -> tuple[float, float]:
    """Grid maximum likelihood of (share fixable, fix rate per repair) from the repair chains of
    failed first attempts. A fixable attempt's repairs succeed independently with the fix rate;
    an unfixable one's never do. All chains of one attempt share its type."""
    trials = []
    for q in problems:
        for a in recording[q]["attempts"]:
            if a["first"]["correct"] or not a["chains"]:
                continue
            k = sum(v["correct"] for c in a["chains"].values() for v in c)
            n = sum(len(c) for c in a["chains"].values())
            trials.append((k, n))
    if not trials:
        return 0.5, 0.5
    k, n = np.array(trials, dtype=float).T
    pi, r = GRID[:, None, None], GRID[None, :, None]
    fixable = pi * r ** k * (1 - r) ** (n - k)
    ll = np.log(fixable + (1 - pi) * (k == 0)).sum(axis=2)
    i, j = np.unravel_index(np.argmax(ll), ll.shape)
    return float(GRID[i]), float(GRID[j])


def priors_for(rates: dict, column: str, max_repairs: int = MAX_REPAIRS):
    fields = {k: rates[k] for k in ("initial_correct", "false_pass", "repair_success")}
    return priors_class(column)(**fields, true_pass=1.0, allow_human=False, max_repairs=max_repairs,
                                **cost_priors(column))


def base_policy(policy: str) -> str:
    return {**BY_ATTEMPT, **TWO_TYPE}.get(policy, policy)


def make_controller(policy, priors, rates, column):
    base = base_policy(policy)
    args = (priors, False, rates["resample_success"], None, default_break_ties(column))
    if policy in ATTEMPT_RATES:
        return ar.make_controller(base, priors, rates[ATTEMPT_RATES[policy]], *args[1:])
    return costs.make_controller(base, *args)


class FreshDrawLimit:
    """A RESAMPLE controller until `limit` fresh draws are taken, then `after`: the same policy
    without RESAMPLE, built with max_repairs reduced by `limit`, so that its own count of repairs
    gives the model calls left in the shared budget."""

    def __init__(self, inner, after, limit):
        self.inner, self.after, self.limit = inner, after, limit

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def choose(self, belief, remaining, tested, changed, rolled_back, asked, original_tested, feedback, history):
        used = sum(e["action"] == "resample" for e in history)
        c = self.inner if used < self.limit else self.after
        return c.choose(belief, remaining, tested, changed, rolled_back, asked, original_tested, feedback, history)


def episode_controllers(policy, priors, rates, column):
    """limit -> controller for a problem with `limit` fresh draws (built on first use)."""
    inner = make_controller(policy, priors, rates, column)
    base = base_policy(policy)
    if base not in WITHOUT_RESAMPLE:
        return lambda limit: inner
    cache = {}

    def get(limit):
        if limit not in cache:
            left = 0 if base == "fixed_resample" else max(0, priors.max_repairs - limit)
            after_policy = WITHOUT_RESAMPLE[base]
            if policy in ATTEMPT_RATES:  # keep the same repair rates after the switch
                family = BY_ATTEMPT if policy in BY_ATTEMPT else TWO_TYPE
                after_policy = {v: k for k, v in family.items()}[after_policy]
            cache[limit] = FreshDrawLimit(inner, make_controller(after_policy, replace(priors, max_repairs=left),
                                                                 rates, column), limit)
        return cache[limit]
    return get


# ---------------------------------------------------------------- replay agent and runner

class ReplayAgent:
    """Answers generate (RESAMPLE) and repair calls from one problem's recording."""

    def __init__(self, problem: dict, start: int, sample: int):
        self.attempts, self.sample = problem["attempts"], sample
        self.node = (start, 0)
        self.fresh = [i for i in range(len(self.attempts)) if i != start]
        self.original = self.attempts[start]["first"]["code"]
        self.seen = {self.original}
        self.off_chain: list[str] = []
        self.registry = {}
        for a in self.attempts:
            for v in [a["first"]] + a["chains"].get(sample, []):
                self.registry.setdefault(v["code"], v)

    def chain(self, a: int) -> list[dict]:
        return self.attempts[a]["chains"].get(self.sample, [])

    def version(self, a: int, d: int) -> dict:
        return self.attempts[a]["first"] if d == 0 else self.chain(a)[d - 1]

    def lookup(self, code: str) -> dict:
        current = self.version(*self.node)
        return current if current["code"] == code else self.registry[code]

    def generate_solution(self, problem, seed=None):
        if not self.fresh:
            self.off_chain.append("no_fresh_draw_left")
            return {"code": self.version(*self.node)["code"]}
        a = self.fresh.pop(0)
        self.node = (a, 0)
        self.seen.add(self.version(a, 0)["code"])
        return {"code": self.version(a, 0)["code"]}

    def repair_solution(self, problem, code, visible_feedback, seed=None):
        a, d = self.node
        current = self.version(a, d)
        if code != current["code"]:
            reason = "repair_after_rollback"
        elif current["public"]:
            reason = "repair_of_passing_code"
        elif d >= len(self.chain(a)):
            reason = "no_recorded_repair"
        else:
            new = self.chain(a)[d]["code"]
            if new in self.seen and new not in (code, self.original):
                reason = "repair_revisits_earlier_version"
            else:
                self.node = (a, d + 1)
                self.seen.add(new)
                return {"code": new}
        self.off_chain.append(reason)
        return {"code": code}


class ReplaySandbox:
    def __init__(self, agent: ReplayAgent):
        self.agent = agent

    def run(self, code, tests):
        passed = self.agent.lookup(code)["public"]
        return {"passed": passed, "feedback": "" if passed else "recorded public-test failure"}


@contextmanager
def no_trace_files():
    saved = rs.save_json
    rs.save_json = lambda path, data: None
    try:
        yield
    finally:
        rs.save_json = saved


def replay_episode(problem, start, sample, policy, controller, priors, column, workdir: Path, counter=[0]) -> dict:
    agent = ReplayAgent(problem, start, sample)
    task = {"task_id": problem["attempts"][start]["key"], "split": "eval", "prompt": "", "visible_tests": []}
    counter[0] += 1
    trace = costs.run_trajectory(task, agent, ReplaySandbox(agent), policy, priors, BUDGET, 0,
                                 workdir / str(counter[0]), initial_generation={"code": agent.original},
                                 controller=controller)
    final = trace["versions"][trace["final_version"]]["code"]
    correct = agent.lookup(final)["correct"]
    u = paper_utility(trace, correct, column)
    done = [e["action"] for e in trace["events"] if e.get("status") == "completed"]
    return {"utility": u["utility"], "correct": correct and u["submitted"], "gave_up": not u["submitted"],
            "calls": sum(a in ("debug", "resample") for a in done), "tests": done.count("test"),
            "rollbacks": done.count("rollback"), "resamples": done.count("resample"),
            "off_chain": len(agent.off_chain), "off_chain_reasons": agent.off_chain}


def baseline_episode(problem, start, policy, column) -> dict:
    """submit_untested: submit the first attempt. test_only: test it, submit on a pass, otherwise
    give up (paper columns) or submit (her column, which has no give-up)."""
    c = COST_COLUMNS[column]
    first = problem["attempts"][start]["first"]
    tested = policy == "test_only"
    submitted = not (tested and not first["public"] and c["give_up"])
    utility = (c["reward"] * first["correct"] - c["verify"]) * submitted - c["test"] * tested
    return {"utility": utility, "correct": first["correct"] and submitted, "gave_up": not submitted, "calls": 0,
            "tests": int(tested), "rollbacks": 0, "resamples": 0, "off_chain": 0, "off_chain_reasons": []}


def samples(problem) -> list[int]:
    return sorted({s for a in problem["attempts"] for s in a["chains"]}) or [0]


def replay(recording: dict, columns=COLUMNS, policies=POLICIES, folds=FOLDS, seed=SEED) -> dict:
    ids = sorted(recording)
    order = np.random.default_rng(seed).permutation(len(ids))
    fold_of = {ids[i]: k % folds for k, i in enumerate(order)}
    episodes = defaultdict(lambda: defaultdict(list))  # (column, policy) -> problem -> episode dicts
    fits = []
    with tempfile.TemporaryDirectory() as tmp, no_trace_files():
        for fold in range(folds):
            test = [q for q in ids if fold_of[q] == fold]
            rates = fit_rates(recording, [q for q in ids if fold_of[q] != fold])
            fits.append({"fold": fold, "n_eval_problems": len(test), **rates})
            for column in columns:
                priors = priors_for(rates, column)
                for policy in policies:
                    controllers = episode_controllers(policy, priors, rates, column)
                    for q in test:
                        problem = recording[q]
                        controller = controllers(len(problem["attempts"]) - 1)
                        for start in range(len(problem["attempts"])):
                            for sample in samples(problem):
                                episodes[(column, policy)][q].append(replay_episode(
                                    problem, start, sample, policy, controller, priors, column, Path(tmp)))
                for policy in BASELINES:
                    for q in test:
                        for start in range(len(recording[q]["attempts"])):
                            episodes[(column, policy)][q].append(baseline_episode(recording[q], start, policy, column))
                best = best_baseline(recording, [q for q in ids if fold_of[q] != fold], column)
                fits[-1].setdefault("best_baseline", {})[column] = best
                for q in test:
                    episodes[(column, "best_baseline")][q] = list(episodes[(column, best)][q])
    return {"fold_of": fold_of, "fits": fits, "episodes": episodes}


def best_baseline(recording: dict, train: list[str], column: str) -> str:
    """The baseline with the higher mean per-problem utility on the training problems."""
    def utility(policy):
        return np.mean([np.mean([baseline_episode(recording[q], s, policy, column)["utility"]
                                 for s in range(len(recording[q]["attempts"]))]) for q in train])
    return max(BASELINES, key=lambda b: (utility(b), b == "test_only"))


# ---------------------------------------------------------------- summaries

METRICS = ("utility", "correct", "gave_up", "calls", "tests", "rollbacks", "resamples", "off_chain")


def per_problem(eps: dict) -> dict:
    """problem -> metric -> mean over its episodes (off_chain: share of episodes with any)."""
    return {q: {m: float(np.mean([(e[m] > 0) if m == "off_chain" else e[m] for e in es])) for m in METRICS}
            for q, es in eps.items()}


def boot_mean(values: dict, ids: list[str], rng_seed=SEED, b=BOOT) -> dict:
    x = np.array([values[q] for q in ids])
    rng = np.random.default_rng(rng_seed)
    draws = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(b)]
    return {"est": float(x.mean()), "lo": float(np.percentile(draws, 2.5)), "hi": float(np.percentile(draws, 97.5))}


def summarize(result: dict, recording: dict, groups: dict | None = None) -> dict:
    groups = groups or {"all": sorted(recording)}
    table = {(c, p): per_problem(eps) for (c, p), eps in result["episodes"].items()}
    out = {}
    for gname, ids in groups.items():
        g = {}
        for column in sorted({c for c, _ in table}):
            col = {}
            for (c, policy), pp in sorted(table.items()):
                if c != column:
                    continue
                col[policy] = {m: boot_mean({q: pp[q][m] for q in ids}, ids) for m in METRICS}
                reasons = defaultdict(int)
                for q in ids:
                    for e in result["episodes"][(c, policy)][q]:
                        for r in e["off_chain_reasons"]:
                            reasons[r] += 1
                col[policy]["off_chain_requests"] = dict(reasons)
            names = [p for (c, p) in table if c == column]
            pairs = ([(p, "fixed_retry") for p in names if p != "fixed_retry"]
                     + [(p, "best_baseline") for p in names if p not in BASELINES + ("best_baseline",)] + list(PAIRS))
            diffs = {}
            for a, base in pairs:
                if a in names and base in names:
                    d = {q: table[(column, a)][q]["utility"] - table[(column, base)][q]["utility"] for q in ids}
                    diffs[f"{a} - {base}"] = boot_mean(d, ids)
            col["utility_differences"] = diffs
            g[column] = col
        out[gname] = {"n_problems": len(ids), "columns": g}
    return out


def text_report(summary: dict, fits: list, checks: dict) -> str:
    lines = [f"recording: {json.dumps(checks)}", "fitted rates per fold (train folds):"]
    for f in fits:
        lines.append(f"  fold {f['fold']}: " + ", ".join(f"{k} {f[k]:.3f}" for k in
                     ("initial_correct", "false_pass", "repair_success", "resample_success"))
                     + ", repair_by_round " + " / ".join(f"{r:.3f}" for r in f["repair_by_round"])
                     + f", two_type share {f['two_type']['share_fixable']:.3f} fix {f['two_type']['fix_rate']:.3f}"
                     + (f", best_baseline {f['best_baseline']}" if "best_baseline" in f else ""))
    fmt = lambda s: f"{s['est']:7.2f} [{s['lo']:7.2f}, {s['hi']:7.2f}]"
    for gname, g in summary.items():
        for column, col in g["columns"].items():
            lines.append(f"\n== {gname} ({g['n_problems']} problems), column {column}")
            lines.append(f"  {'policy':26s} {'utility [95% CI]':28s} correct  gave_up  calls  tests  rollbacks  off_chain")
            for policy, s in col.items():
                if policy == "utility_differences":
                    continue
                lines.append(f"  {policy:26s} {fmt(s['utility'])}  {100 * s['correct']['est']:5.1f}%  "
                             f"{100 * s['gave_up']['est']:5.1f}%  {s['calls']['est']:5.2f}  {s['tests']['est']:5.2f}  "
                             f"{s['rollbacks']['est']:5.2f}      {100 * s['off_chain']['est']:5.1f}%")
            lines.append("  paired utility differences:")
            for k, s in col["utility_differences"].items():
                lines.append(f"    {k:52s} {fmt(s)}")
    return "\n".join(lines) + "\n"


def plot(summary: dict, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = summary["all"]["columns"]
    fig, axes = plt.subplots(1, len(g), figsize=(5 * len(g), 5.5), sharey=False)
    for ax, (column, col) in zip(np.atleast_1d(axes), g.items()):
        names = [p for p in col if p != "utility_differences"]
        est = [col[p]["utility"]["est"] for p in names]
        err = [[col[p]["utility"]["est"] - col[p]["utility"]["lo"] for p in names],
               [col[p]["utility"]["hi"] - col[p]["utility"]["est"] for p in names]]
        ax.errorbar(est, range(len(names)), xerr=err, fmt="o", capsize=3)
        ax.set_yticks(range(len(names)), names, fontsize=8)
        ax.set_title(f"{column} column (R 100, C_ver {COST_COLUMNS[column]['verify']:g})")
        ax.set_xlabel("utility per problem (paper units), 95% CI")
        ax.axvline(col["submit_untested"]["utility"]["est"], color="grey", ls=":", lw=1)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--datasets", nargs="+", choices=sorted(DATASETS), default=["q7", "lcb_post", "lcb_pre"])
    ap.add_argument("--folds", type=int, default=FOLDS)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        recording = build_recording(name, args.out)
        checks = recording_checks(recording, name)
        result = replay(recording, folds=args.folds)
        groups = {"all": sorted(recording)}
        if name == "q7":
            for d in ("easy", "medium", "hard"):
                groups[d] = sorted(q for q, p in recording.items() if p["difficulty"] == d)
        summary = summarize(result, recording, groups)
        payload = {"dataset": name, "checks": checks, "budget": BUDGET, "max_repairs": MAX_REPAIRS,
                   "folds": args.folds, "seed": SEED, "bootstrap": BOOT, "fits": result["fits"],
                   "break_ties": {c: default_break_ties(c) for c in COLUMNS}, "summary": summary}
        (args.out / f"replay_{name}.json").write_text(json.dumps(payload, indent=1) + "\n")
        report = text_report(summary, result["fits"], checks)
        (args.out / f"replay_{name}.txt").write_text(report)
        plot(summary, args.out / f"replay_{name}.png", f"Offline replay, {name}: utility by policy")
        print(report)


if __name__ == "__main__":
    main()

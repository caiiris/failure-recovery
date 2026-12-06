"""E1: every action, every policy, one protocol per dataset, cross-fitted (repro/E1_SPEC.md).

Steps, from the project root, all with the same --tasks-dir and --out:

  prepare   task files (humanevalcomm: every problem and category; lcb_user: the LeetCode v1-v6
            problems that have hidden tests beyond the graded 12, which the simulated user
            answers from; lcb_no_user: the rest, without ask; lcb_all: both, without ask) and
            folds.json: each problem in one of k folds, balanced within strata
  rules     phase A, model calls: the first attempt of every (task, repeat), then every rule
            and the repair-of-passing-code probe on it. Rules need no rates. Every call goes on
            the tape (repro/adapters/tape.py)
  grade     offline: visible and hidden tests of every code on the tape. `rules` and `plan` end
            with it; no controller reads a grade of the problem it runs on
  fit       for each fold, the rates the planners use, counted on the rule-phase calls of the
            other folds' problems
  plan      phase B, model calls: the planners on each fold's tasks with that fold's rates, for
            every give-up price and human cost, on the same tape, so a planner pays only for
            states no rule or earlier planner reached
  export    one row per episode and setting, without task text: actions, correctness, utility

A stopped `rules` or `plan` is resumed by running the same command again.

  .venv/bin/python -m repro.adapters.e1 prepare --dataset humanevalcomm --out <run>/tasks
  .venv/bin/python -m repro.adapters.e1 rules --tasks-dir <run>/tasks --out <run>/e1 --model <m> --base-url <url>
  .venv/bin/python -m repro.adapters.e1 fit --tasks-dir <run>/tasks --out <run>/e1
  .venv/bin/python -m repro.adapters.e1 plan --tasks-dir <run>/tasks --out <run>/e1 --model <m> --base-url <url> \\
      --give-up 0 25 50 --human-costs 1.3
  .venv/bin/python -m repro.adapters.e1 export --tasks-dir <run>/tasks --out <run>/e1 --give-up 0 25 50 --human-costs 1.3
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import platform
import random
import sys
from pathlib import Path

from repro.adapters import run as adapter
from repro.adapters.all_actions import (
    PLANNERS, PROBES, RULES, AllActionsController, make_priors, run_episode, utility,
)
from repro.adapters.humanevalcomm_tasks import BENCHMARK as HEC_BENCHMARK, problem_id as hec_problem_id
from repro.adapters.lcb_tasks import (
    HIDDEN_FILE, MANIFEST_FILE, PUBLIC_FILE, QWEN25_CODER_32B_RELEASE, select_problems, sha256_file,
)
from repro.paper_code.lcb_harness import MAX_PRIVATE_TESTS, decode_private_tests
from repro.adapters.tape import Tape, slug

from benchmark import grade_available_tests, load_hidden_tests  # noqa: E402

FOLDS_FILE = "folds.json"
ASK_RULES = ("fixed_escalation", "always_ask")
NO_ASK_PLANNERS = ("pomdp_no_ask",)
# Rules never read the rates; these only satisfy the controller's checks.
NO_RATES = {"initial_correct": 0.5, "false_pass": 0.5, "preserve_correct": 0.5, "plain": (0.5, 0.5, 0.5),
            "ask_first": 0.5, "ask_later": 0.5, "false_pass_repaired": 0.5, "resample_success": 0.5,
            "repair_after_pass": 0.5, "false_pass_after_pass": 0.5, "constant_repair": 0.5, "constant_ask": 0.5}
NEEDED = ("initial_correct", "false_pass", "preserve_correct", "plain_1", "plain_2", "plain_3",
          "false_pass_repaired", "resample_success", "repair_after_pass", "false_pass_after_pass")
NEEDED_ASK = ("ask_first", "ask_later")
INFO_ONLY = ("retry_unchanged",)


# ---------------------------------------------------------------- folds

def assign_folds(stratum_of: dict, k: int, seed: int) -> dict:
    """problem -> fold in 0..k-1. Within each stratum the problems are shuffled (seeded) and dealt
    round-robin; the deal continues across strata, so fold sizes differ by at most one overall and
    by at most one within a stratum."""
    fold_of, dealt = {}, 0
    for stratum in sorted(set(stratum_of.values())):
        members = sorted(p for p, s in stratum_of.items() if s == stratum)
        random.Random(f"{seed}:{stratum}").shuffle(members)
        for problem in members:
            fold_of[problem] = dealt % k
            dealt += 1
    return fold_of


def lcb_strata() -> dict:
    return {str(p["question_id"]): ("post" if p["contest_date"][:10] > QWEN25_CODER_32B_RELEASE else "pre")
            + "_" + str(p.get("difficulty")) for p in select_problems("all", None)}


USER_TESTS, USER_TEST_CHARS = 5, 600
USER_KNOWS = """\
{problem}

Additional examples:
{examples}"""
USER_EXAMPLE = "input:\n{input}\nexpected output: {expected}"
USER_TESTS_RULE = (
    f"hidden tests after the first {MAX_PRIVATE_TESTS} (which are the only graded ones), whose input is not the "
    f"input of a graded or public test and whose input plus output is at most {USER_TEST_CHARS} characters; the "
    f"{USER_TESTS} shortest, ties by position")


def user_tests(public: list, private: list) -> list[int]:
    """Indexes (into the problem's private tests) of the tests the simulated user knows: never
    graded, never shown as visible tests, short enough to state. [] if the problem has none."""
    known = {t["input"] for t in public} | {t["input"] for t in private[:MAX_PRIVATE_TESTS]}
    size = lambda i: len(private[i]["input"]) + len(private[i]["output"])
    free = [i for i in range(MAX_PRIVATE_TESTS, len(private))
            if private[i]["input"] not in known and size(i) <= USER_TEST_CHARS]
    return sorted(sorted(free, key=lambda i: (size(i), i))[:USER_TESTS])


def lcb_user_tests() -> dict:
    """{problem: (indexes, the text the user knows beyond the statement)} for every LCB problem."""
    result = {}
    for p in select_problems("all", None):
        private = decode_private_tests(p.get("private_test_cases", "") or "")
        indexes = user_tests(json.loads(p.get("public_test_cases") or "[]"), private)
        examples = "\n\n".join(USER_EXAMPLE.format(input=private[i]["input"], expected=private[i]["output"])
                               for i in indexes)
        result[str(p["question_id"])] = (indexes, examples)
    return result


def keep_lcb_subset(out: Path, with_user: bool) -> dict:
    """Cut the full LCB task files down to the problems with (or without) user tests; with them,
    each task gets `human_hint`: the statement plus the user's examples. Returns {problem: indexes}."""
    known = lcb_user_tests()
    keep = {qid for qid, (indexes, _) in known.items() if bool(indexes) == with_user}
    public = [json.loads(line) for line in (out / PUBLIC_FILE).read_text().splitlines() if line.strip()]
    hidden = [json.loads(line) for line in (out / HIDDEN_FILE).read_text().splitlines() if line.strip()]
    public = [t for t in public if t["task_id"] in keep]
    hidden = [t for t in hidden if t["task_id"] in keep]
    if with_user:
        for task in public:
            task["human_hint"] = USER_KNOWS.format(problem=task["prompt"], examples=known[task["task_id"]][1])
    for name, rows in ((PUBLIC_FILE, public), (HIDDEN_FILE, hidden)):
        (out / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    manifest = json.loads((out / MANIFEST_FILE).read_text())
    manifest.update(
        train_task_ids=[t for t in manifest["train_task_ids"] if t in keep],
        eval_task_ids=[t for t in manifest["eval_task_ids"] if t in keep],
        public_sha256=sha256_file(out / PUBLIC_FILE), hidden_sha256=sha256_file(out / HIDDEN_FILE),
        e1_subset="problems with user tests" if with_user else "problems without user tests",
        e1_user_tests_rule=USER_TESTS_RULE)
    (out / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n")
    return {qid: known[qid][0] for qid in sorted(keep)}


def cmd_prepare(args):
    user_test_indexes = None
    if args.dataset.startswith("lcb"):
        adapter.write_task_files(args.out, difficulty="all", released_after=None)
        if args.dataset != "lcb_all":
            user_test_indexes = keep_lcb_subset(args.out, args.dataset == "lcb_user")
    else:
        adapter.write_humanevalcomm(args.out)
    tasks = [json.loads(line) for line in (args.out / PUBLIC_FILE).read_text().splitlines() if line.strip()]
    hec = args.dataset == "humanevalcomm"
    problem_of = {t["task_id"]: hec_problem_id(t["task_id"]) if hec else t["task_id"] for t in tasks}
    strata = {p: "all" for p in problem_of.values()} if hec else lcb_strata()
    strata = {p: strata[p] for p in sorted(set(problem_of.values()))}
    user = {} if user_test_indexes is None else {
        "user_tests": user_test_indexes, "user_tests_rule": USER_TESTS_RULE,
        "user": "lcb_user: the simulated user knows the statement and these private tests, none of which "
                "is graded or visible; lcb_no_user: no such tests exist, so there is no user and no ask"}
    folds = {"kind": "e1_folds_v1", "dataset": args.dataset, "k": args.folds, "seed": args.fold_seed,
             "rule": "repro.adapters.e1.assign_folds: seeded shuffle within stratum, dealt round-robin",
             "strata": "LCB: release date (pre / post 2024-11-12) x difficulty; HumanEvalComm: none "
                       "(folds are over problems; every category of a problem is in its fold)",
             "fold_of_problem": assign_folds(strata, args.folds, args.fold_seed), "stratum_of_problem": strata,
             "problem_of_task": problem_of, "public_sha256": sha256_file(args.out / PUBLIC_FILE), **user}
    (args.out / FOLDS_FILE).write_text(json.dumps(folds, indent=1) + "\n")
    sizes = [sum(f == i for f in folds["fold_of_problem"].values()) for i in range(args.folds)]
    print(f"{len(tasks)} tasks, {len(strata)} problems, fold sizes {sizes} -> {args.out}")


# ---------------------------------------------------------------- shared

class Run:
    """Task files, folds, runner and tape of one stage."""

    def __init__(self, args, stage: str, model_calls: bool):
        self.args, self.stage, self.out = args, stage, args.out
        self.kind, tasks, self.split, tests, self.public, self.hidden = adapter.load_task_files(args.tasks_dir)
        self.folds = json.loads((args.tasks_dir / FOLDS_FILE).read_text())
        if self.folds["public_sha256"] != sha256_file(self.public):
            sys.exit("folds.json was written for different task files")
        self.problem_of, self.fold_of = self.folds["problem_of_task"], self.folds["fold_of_problem"]
        wanted = set(range(self.folds["k"])) if args.folds is None else set(args.folds)
        self.tasks = [t for t in tasks if self.fold_of[self.problem_of[t["task_id"]]] in wanted]
        if getattr(args, "limit", 0):
            self.tasks = self.tasks[:args.limit]
        # ASK needs a user who knows more than the task statement (`human_hint`): on HumanEvalComm
        # the original description, on lcb_user hidden tests that are never graded. The agent
        # asks and the user answers with the same protocol on both (realistic_user.realistic_hint).
        self.hec = self.split.get("benchmark") == HEC_BENCHMARK
        self.realistic = self.has_hints = any(t.get("human_hint") for t in tasks)
        self.sandbox = adapter.make_sandbox(self.kind, args.backend, tests, args.harness, args.image)
        self.sandbox_meta = self.sandbox.preflight()
        self.tape = Tape(self.out / "tape", stage)
        self.model_calls = model_calls
        if model_calls:
            probe = self.agent()
            self.model, self.decoding = probe.model, {"temperature": probe.temperature, "max_tokens": probe.max_tokens}

    def agent(self):
        return adapter.make_agent(self.args, self.kind, self.split)

    def user(self):
        return adapter.make_user(self.args) if self.realistic else None

    def fold(self, task_id: str) -> int:
        return self.fold_of[self.problem_of[task_id]]

    def episodes_path(self, stage: str, task_id: str, repeat: int) -> Path:
        return self.out / "episodes" / stage / f"{slug(task_id)}.r{repeat}.json"

    def manifest(self, errors: dict, extra: dict | None = None) -> None:
        settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(self.args).items()
                    if k not in ("api_key", "func")}
        data = {"kind": "e1_stage_v1", "stage": self.stage, "created": adapter.now_id(), "settings": settings,
                "tasks_public_sha256": sha256_file(self.public), "hidden_sha256": sha256_file(self.hidden),
                "folds_sha256": sha256_file(self.args.tasks_dir / FOLDS_FILE), "benchmark": self.split.get("benchmark"),
                "sandbox": self.sandbox_meta, "python_version": platform.python_version(),
                "source_sha256": adapter.source_hashes(), "n_tasks": len(self.tasks),
                "label_protocol": adapter.FINAL_GRADING_PROTOCOL,
                "tape": {"calls_made": self.tape.made, "calls_reused": self.tape.reused},
                "task_errors": errors, **(extra or {})}
        if self.model_calls:
            data.update(requested_model=self.model, decoding=self.decoding,
                        user="none" if not self.realistic else "realistic (Q9 ask_q protocol); knows "
                        + ("the original description" if self.hec else "ungraded hidden tests (folds.json user_tests)"))
        folder = self.out / "manifests"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{self.stage}_{data['created']}.json").write_text(json.dumps(data, indent=1) + "\n")


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data))
    temporary.replace(path)


def grade_tasks(run: Run) -> dict:
    """Offline: grade every code on the tape for the run's tasks. Returns {task: error}."""
    def grade_one(item):
        task_id, task = item
        withheld = load_hidden_tests(run.hidden, {task_id})[task_id]
        for entry in run.tape.calls(task_id):
            if entry["kind"] == "ask":
                continue
            code = entry["call"]["code"]

            def grade(code=code):
                result = grade_available_tests(task, code, withheld, run.sandbox)
                return {"passed": result["passed"], "visible_passed": result["visible_result"]["passed"],
                        "hidden_passed": result["withheld_result"]["passed"]}

            run.tape.grade(task_id, hashlib.sha256(code.encode()).hexdigest(), grade)

    errors = adapter.parallel(grade_one, [(t["task_id"], t) for t in run.tasks], run.args.workers)
    print(f"graded {len(run.tasks) - len(errors)}/{len(run.tasks)} tasks")
    return errors


# ---------------------------------------------------------------- phase A: rules

def rule_policies(has_hints: bool, probe: bool) -> tuple:
    rules = tuple(r for r in RULES if has_hints or r not in ASK_RULES)  # without a user they are fixed_retry
    return rules + (PROBES if probe else ())


def cmd_rules(args):
    run = Run(args, "rules", model_calls=True)
    if args.probe_repeats is None:
        # Wrong first attempts that pass their visible tests are rare on LiveCodeBench: with one
        # probe repeat a fold's repair_after_pass would rest on fewer than --min-support cases.
        args.probe_repeats = 1 if run.hec else args.repeats

    def one(item):
        task_id, task = item
        agent, user = run.agent(), run.user()
        hints = bool(task.get("human_hint"))
        priors = make_priors(NO_RATES, 0.0, 1.3, hints, args.max_repairs, run.realistic)
        for repeat in range(args.repeats):
            path = run.episodes_path("rules", task_id, repeat)
            if path.exists():
                continue
            if run.episodes_path("plan", task_id, repeat).exists():
                # Calls the planners made first are marked "plan" and left out of the rates; a rule
                # run after them would reuse those calls and its rates would miss them.
                raise RuntimeError("planner episodes exist for this task and repeat; rules must run first")
            episodes = [run_episode(task, repeat, AllActionsController(policy, priors, hints, NO_RATES),
                                    run.tape, agent, run.sandbox, user, args.max_actions)
                        for policy in rule_policies(hints, repeat < args.probe_repeats)]
            write_json(path, episodes)
        print(f"{task_id}: rules done", flush=True)

    errors = adapter.parallel(one, [(t["task_id"], t) for t in run.tasks], args.workers)
    grade_errors = {} if args.no_grade else grade_tasks(run)
    run.manifest(errors, {"grade_errors": grade_errors, "policies": list(rule_policies(run.has_hints, True))})
    print(f"rules: {len(run.tasks) - len(errors)}/{len(run.tasks)} tasks; calls made {run.tape.made}, "
          f"reused {run.tape.reused}")
    sys.exit(1 if errors or grade_errors else 0)


def cmd_grade(args):
    run = Run(args, "grade", model_calls=False)
    errors = grade_tasks(run)
    run.manifest(errors)
    sys.exit(1 if errors else 0)


# ---------------------------------------------------------------- fit

def count_rates(tape: Tape, task_ids) -> dict:
    """{rate: [successes, total]} over the distinct rule-phase calls of these tasks.

    initial_correct      first attempts that are correct
    false_pass           wrong first attempts that pass the visible tests
    plain_k              k-th repair in a row of wrong code, no answer in the prompt: correct
    ask_first / _later   repair of wrong code with the answer: the first after the ask / later ones
    false_pass_repaired  wrong repairs of visibly failing code that pass the visible tests
    preserve_correct     repairs of correct code (the probe) that are still correct
    repair_after_pass    repairs of wrong code that passed its visible tests (the probe): correct
    false_pass_after_pass  wrong repairs of visibly passing code (the probe) that pass the visible tests
    resample_success     fresh attempts after the first attempt failed its visible tests: correct

    Repair rates count only the first repair of a given code with a given answer (nth = 0). A
    rule's second try at code whose repair came back unchanged is a different event, one the
    planners never take (all_actions.py, repair_blocked); those are counted under
    retry_unchanged (how often the retry fixes wrong code), which no planner reads.
    """
    counts = {name: [0, 0] for name in NEEDED + NEEDED_ASK + INFO_ONLY}

    def add(name, success):
        counts[name][0] += bool(success)
        counts[name][1] += 1

    for task_id in task_ids:
        for entry in tape.calls(task_id):
            if entry["stage"] != "rules" or entry["kind"] == "ask":
                continue
            grade = tape.grade(task_id, hashlib.sha256(entry["call"]["code"].encode()).hexdigest())
            if grade is None:
                sys.exit(f"{task_id}: code without a grade; run `grade` first")
            meta = entry["meta"]
            if entry["kind"] == "generate":
                add("initial_correct", grade["passed"])
                if not grade["passed"]:
                    add("false_pass", grade["visible_passed"])
            elif entry["kind"] == "fresh":
                if not meta["first_attempt_passed"]:
                    add("resample_success", grade["passed"])
            else:
                parent = tape.grade(task_id, meta["parent"])
                if parent is None:
                    sys.exit(f"{task_id}: repaired code without a grade; run `grade` first")
                if entry["nth"] > 0:
                    if not parent["passed"]:
                        add("retry_unchanged", grade["passed"])
                    continue
                if parent["passed"]:
                    add("preserve_correct", grade["passed"])
                elif meta["parent_passed"]:
                    add("repair_after_pass", grade["passed"])
                elif meta["asked"]:
                    add("ask_first" if meta["first_after_ask"] else "ask_later", grade["passed"])
                else:
                    add(f"plain_{min(meta['round'], 2) + 1}", grade["passed"])
                if not grade["passed"]:
                    add("false_pass_after_pass" if meta["parent_passed"] else "false_pass_repaired",
                        grade["visible_passed"])
    return counts


def smoothed(count) -> float:
    return (count[0] + 1) / (count[1] + 2)  # Beta(1,1)


def plain_groups(counts: dict, min_support: int) -> list:
    """Which rounds share a plain repair rate. Fixed before the run: each round has its own; if
    round 3 has fewer than min_support observations it is pooled with round 2; if that is still
    too few, all three rounds are pooled."""
    n = lambda names: sum(counts[name][1] for name in names)
    if n(("plain_3",)) >= min_support and n(("plain_2",)) >= min_support:
        return [("plain_1",), ("plain_2",), ("plain_3",)]
    if n(("plain_2", "plain_3")) >= min_support:
        return [("plain_1",), ("plain_2", "plain_3"), ("plain_2", "plain_3")]
    return [("plain_1", "plain_2", "plain_3")] * 3


def rates_from_counts(counts: dict, has_hints: bool, min_support: int = 0) -> dict:
    pooled = lambda names: [sum(counts[n][i] for n in names) for i in (0, 1)]
    plain = tuple(smoothed(pooled(group)) for group in plain_groups(counts, min_support))
    rates = {name: smoothed(counts[name]) for name in (
        "initial_correct", "false_pass", "preserve_correct", "false_pass_repaired", "resample_success",
        "repair_after_pass", "false_pass_after_pass")}
    rates.update(plain=plain, constant_repair=smoothed(pooled(("plain_1", "plain_2", "plain_3"))))
    if has_hints:
        rates.update(ask_first=smoothed(counts["ask_first"]), ask_later=smoothed(counts["ask_later"]),
                     constant_ask=smoothed(pooled(NEEDED_ASK)))
    else:  # no user on this dataset: ASK is not an action, these are never read
        rates.update(ask_first=plain[0], ask_later=plain[0], constant_ask=plain[0])
    return rates


def cmd_fit(args):
    args.folds = None  # every fold's rates need every other fold's tasks
    run = Run(args, "fit", model_calls=False)
    k = run.folds["k"]
    excluded = lambda task_id: any(text in task_id for text in args.fit_exclude)
    thin = {}
    for fold in range(k):
        train = [t["task_id"] for t in run.tasks if run.fold(t["task_id"]) != fold and not excluded(t["task_id"])]
        held_out = sorted({run.problem_of[t["task_id"]] for t in run.tasks if run.fold(t["task_id"]) == fold})
        train_problems = sorted({run.problem_of[t] for t in train})
        if set(train_problems) & set(held_out):
            sys.exit("a held-out problem is among the training problems")
        unfinished = [t for t in train if not run.episodes_path("rules", t, 0).exists()]
        if unfinished and not args.allow_thin:
            sys.exit(f"fold {fold}: {len(unfinished)} of {len(train)} training tasks have no rule episodes "
                     f"(e.g. {unfinished[0]}); finish `rules` on every fold first")
        counts = count_rates(run.tape, train)
        groups = plain_groups(counts, args.min_support)
        needed = tuple(n for n in NEEDED if not n.startswith("plain_")) + (NEEDED_ASK if run.has_hints else ())
        short = {n: counts[n][1] for n in needed if counts[n][1] < args.min_support}
        for group in groups:
            support = sum(counts[n][1] for n in group)
            if support < args.min_support:
                short["+".join(group)] = support
        if short:
            thin[fold] = short
        rates = rates_from_counts(counts, run.has_hints, args.min_support)
        write_json(run.out / "fit" / f"fold_{fold}.json", {
            "kind": "e1_fold_rates_v1", "fold": fold, "rates": rates, "counts": counts,
            "smoothing": "Beta(1,1): (successes + 1) / (total + 2), pooled over distinct calls",
            "label": "strict (visible and hidden tests)", "definitions": count_rates.__doc__,
            "source": "rule-phase calls on the tape (stage rules) of the other folds' problems",
            "excluded_tasks_containing": args.fit_exclude, "n_train_tasks": len(train),
            "train_problems": train_problems, "held_out_problems": held_out,
            "n_train_tasks_without_rule_episodes": len(unfinished),
            "plain_rate_rounds": ["+".join(group) for group in groups], "plain_pooling_rule": plain_groups.__doc__,
            "ask": "measured" if run.has_hints else "unused: no user on this dataset",
            "tasks_public_sha256": sha256_file(run.public), "folds_sha256": sha256_file(args.tasks_dir / FOLDS_FILE),
            "thin_support": short})
        print(f"fold {fold}: {len(train_problems)} train problems; " + ", ".join(
            f"{n} {smoothed(c):.3f} ({c[0]}/{c[1]})" for n, c in counts.items()))
    run.manifest({}, {"thin_support": thin, "min_support": args.min_support})
    if thin and not args.allow_thin:
        sys.exit(f"too few observations (below {args.min_support}) for: {thin}. Not for a real run; "
                 "pass --allow-thin for a smoke run")


# ---------------------------------------------------------------- phase B: planners

def cmd_plan(args):
    run = Run(args, "plan", model_calls=True)
    unknown = set(args.policies) - set(PLANNERS)
    if unknown:
        sys.exit(f"not planners: {sorted(unknown)}")
    fits = {}
    for fold in sorted({run.fold(t["task_id"]) for t in run.tasks}):
        path = run.out / "fit" / f"fold_{fold}.json"
        if not path.exists():
            sys.exit(f"{path} is missing: run `rules` on every fold, then `fit`")
        fit = json.loads(path.read_text())
        if fit["tasks_public_sha256"] != sha256_file(run.public) or fit["folds_sha256"] != sha256_file(
                args.tasks_dir / FOLDS_FILE):
            sys.exit(f"{path} was fitted on different task files or folds")
        if fit["thin_support"] and not args.allow_thin:
            sys.exit(f"{path} has thin support {fit['thin_support']}; pass --allow-thin for a smoke run")
        fit["rates"]["plain"] = tuple(fit["rates"]["plain"])
        fits[fold] = (fit["rates"], sha256_file(path), set(fit["held_out_problems"]))

    def one(item):
        task_id, task = item
        fold = run.fold(task_id)
        rates, rates_sha, held_out = fits[fold]
        if run.problem_of[task_id] not in held_out:
            raise RuntimeError("task is not held out of its fold's rates")
        agent, user = run.agent(), run.user()
        hints = bool(task.get("human_hint"))
        human_costs = args.human_costs if hints else args.human_costs[:1]  # without a user the price is unused
        policies = [p for p in args.policies if hints or p not in NO_ASK_PLANNERS]
        controllers = {}
        for repeat in range(args.repeats):
            if not run.episodes_path("rules", task_id, repeat).exists():
                raise RuntimeError("run `rules` for this task and repeat first")
            path = run.episodes_path("plan", task_id, repeat)
            if path.exists():
                continue
            episodes = []
            for penalty in args.give_up:
                for human_cost in human_costs:
                    for policy in policies:
                        key = (policy, penalty, human_cost)
                        if key not in controllers:
                            priors = make_priors(rates, penalty, human_cost, hints, args.max_repairs, run.realistic)
                            controllers[key] = AllActionsController(policy, priors, hints, rates)
                        episode = run_episode(task, repeat, controllers[key], run.tape, agent, run.sandbox, user,
                                              args.max_actions)
                        episode.update(give_up_penalty=penalty, human_cost=human_cost if hints else None,
                                       fold=fold, rates_sha256=rates_sha)
                        episodes.append(episode)
            write_json(path, episodes)
        print(f"{task_id}: planners done", flush=True)

    errors = adapter.parallel(one, [(t["task_id"], t) for t in run.tasks], args.workers)
    grade_errors = {} if args.no_grade else grade_tasks(run)
    run.manifest(errors, {"grade_errors": grade_errors, "rates": {f: fit[1] for f, fit in fits.items()}})
    print(f"plan: {len(run.tasks) - len(errors)}/{len(run.tasks)} tasks; calls made {run.tape.made}, "
          f"reused {run.tape.reused}")
    sys.exit(1 if errors or grade_errors else 0)


# ---------------------------------------------------------------- export

def cmd_export(args):
    run = Run(args, "export", model_calls=False)
    rows, missing = [], 0
    for task in run.tasks:
        task_id = task["task_id"]
        problem = run.problem_of[task_id]
        hints = bool(task.get("human_hint"))
        base = {"task_id": task_id, "problem_id": problem, "fold": run.fold(task_id),
                "stratum": run.folds["stratum_of_problem"][problem]}
        for stage in ("rules", "plan"):
            for path in sorted((run.out / "episodes" / stage).glob(f"{slug(task_id)}.r*.json")):
                for episode in json.loads(path.read_text()):
                    if episode["task_id"] != task_id:
                        continue  # another task with the same file-name slug
                    grades = [run.tape.grade(task_id, v["digest"]) for v in episode["versions"]]
                    if any(g is None for g in grades):
                        missing += 1
                        continue
                    correct = grades[episode["final_version"]]["passed"]
                    if stage == "rules":  # a rule's actions do not depend on the prices: score it at each
                        settings = [(g, c) for g in args.give_up for c in (args.human_costs if hints else [None])]
                    else:
                        settings = [(episode["give_up_penalty"], episode["human_cost"])]
                    for penalty, human_cost in settings:
                        rows.append({**base, "repeat": episode["repeat"], "policy": episode["policy"], "kind": stage,
                                     "give_up_penalty": penalty, "human_cost": human_cost,
                                     "actions": [e["action"] for e in episode["events"]],
                                     "tests_passed": [e["passed"] for e in episode["events"] if e["action"] == "test"],
                                     "beliefs": [e.get("belief_correct") for e in episode["events"]],
                                     "revisits": sum("revisited_version" in e for e in episode["events"]),
                                     "versions": [{"kind": v["kind"], "parent": v["parent"], "correct": g["passed"],
                                                   "visible_passed": g["visible_passed"]}
                                                  for v, g in zip(episode["versions"], grades)],
                                     "final_version": episode["final_version"],
                                     "initial_correct": grades[0]["passed"],
                                     **utility(episode, correct, penalty, human_cost or 0.0, run.realistic)})
    target = args.to or run.out / "episodes.jsonl.gz"
    with gzip.open(target, "wt") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(f"{len(rows)} rows -> {target}; {missing} episodes without grades were left out")
    sys.exit(1 if missing else 0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare")
    s.add_argument("--dataset", choices=["lcb_user", "lcb_no_user", "lcb_all", "humanevalcomm"], required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--folds", type=int, default=5)
    s.add_argument("--fold-seed", type=int, default=238)
    s.set_defaults(func=cmd_prepare)

    def stage(name, func, model: bool):
        s = sub.add_parser(name)
        s.add_argument("--tasks-dir", type=Path, required=True)
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--folds", type=int, nargs="+", default=None, help="only the tasks of these folds (default: all)")
        s.add_argument("--limit", type=int, default=0, help="first N of those tasks (smoke runs)")
        s.add_argument("--backend", choices=["harness", "docker"], default="harness")
        s.add_argument("--harness", choices=["lcb_prelude", "repo"], default="lcb_prelude")
        s.add_argument("--image", default="cs238-python-sandbox:1", help="docker backend only")
        s.add_argument("--workers", type=int, default=8)
        if model:
            s.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
            s.add_argument("--model", required=True)
            s.add_argument("--api-key", default="EMPTY")
            s.add_argument("--temperature", type=float, default=None, help="default 0.7 (LCB and HumanEvalComm)")
            s.add_argument("--max-tokens", type=int, default=None, help="default 4000")
            s.add_argument("--timeout", type=float, default=300)
            s.add_argument("--repeats", type=int, default=3)
            s.add_argument("--max-actions", type=int, default=7)
            s.add_argument("--max-repairs", type=int, default=3, help="model calls after the first attempt")
            s.add_argument("--no-grade", action="store_true", help="skip the offline grading at the end")
        s.set_defaults(func=func)
        return s

    s = stage("rules", cmd_rules, True)
    s.add_argument("--probe-repeats", type=int, default=None,
                   help="repeats that also run the repair-of-passing-code probe "
                        "(default: 1 on HumanEvalComm, every repeat elsewhere)")
    stage("grade", cmd_grade, False)
    s = stage("fit", cmd_fit, False)
    s.add_argument("--min-support", type=int, default=30, help="least observations behind every rate a planner reads")
    s.add_argument("--allow-thin", action="store_true", help="smoke runs only")
    s.add_argument("--fit-exclude", nargs="*", default=[], help="leave tasks whose id contains one of these out of the rates")
    s = stage("plan", cmd_plan, True)
    s.add_argument("--policies", nargs="+", default=list(PLANNERS))
    s.add_argument("--give-up", type=float, nargs="+", default=[0.0, 25.0, 50.0],
                   help="what leaving a task unsolved costs, paper units (50 = C_ver: no better than submitting failing code)")
    s.add_argument("--human-costs", type=float, nargs="+", default=[1.3], help="her units")
    s.add_argument("--allow-thin", action="store_true", help="smoke runs only")
    s = stage("export", cmd_export, False)
    s.add_argument("--give-up", type=float, nargs="+", default=[0.0, 25.0, 50.0])
    s.add_argument("--human-costs", type=float, nargs="+", default=[1.3])
    s.add_argument("--to", type=Path, default=None)
    s.set_defaults(func=cmd_export)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

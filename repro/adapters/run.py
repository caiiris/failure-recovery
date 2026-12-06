"""Run Tara's recovery pipeline (src/) on a choice of datasets with our model server.

Datasets (`prepare --dataset`; later steps detect the dataset from the task files):
  lcb_post  default. All LeetCode problems dated after Qwen2.5-Coder-32B's release (2024-11-12):
            103 (easy + medium + hard), paper split 77 train / 26 eval, paper's harness
  lcb       LiveCodeBench-medium, 207 problems, paper split 155 train / 52 eval (the baseline's
            problem set, for the Table 7 comparison)
  mbpp      Tara's frozen sanitized-MBPP subset, 20 train / 20 eval (her scripts/prepare_mbpp.py;
            downloads the pinned upstream file)
  fixtures  Tara's 5 smoke tasks (data/fixtures), 2 train / 3 eval
  humanevalplus, mbppplus  EvalPlus: original tests visible, EvalPlus suite hidden, split 75/25
            (repro/adapters/evalplus_tasks.py; old public benchmarks, likely contaminated)
  humanevalcomm  the E6 / ASK benchmark (decision I17, repro/ask/HEC_SPEC.md): HumanEvalComm's
            damaged descriptions plus the original, humanevalplus tests, original description
            as human_hint, split by problem as humanevalplus (repro/adapters/humanevalcomm_tasks.py)
  HumanEval needs researcher-written visible tests; prepare it with her
            scripts/prepare_humaneval.py and pass that directory as --tasks-dir.

Steps (from the project root):
  prepare   write task files for a dataset
  collect   generate -> public tests -> repair loop on train tasks (her collect_study),
            one collection per task, run in parallel; then offline grading (her grade_study)
  fit       her fit_real_model.py on every fully graded per-task collection
  evaluate  her policies (run_trajectory + grade_submission) on eval tasks, in parallel
  parity    regrade a baseline run's saved responses with an adapter runner and diff
            against its L2_public_tests / Y

RESAMPLE (E4): `evaluate --policies` also takes the restart policies of
repro/adapters/resample.py (fixed_resample, restart_cutoff1/2, restart_luby,
one_step_voi_resample, pomdp_resample); her five policies still run through her code.

ASK (E6): use `evaluate --ask-user realistic` for ASK experiments. It answers ASK like Q9's
`ask_q` (repro/adapters/realistic_user.py: the agent's questions, answered by a simulated user
who sees the original description). The default, `--ask-user hint`, is her runner's
`human_hint` unchanged: on HumanEvalComm the whole original description, Q9's ceiling.
Baselines: never ask is fixed_retry, fixed escalation is hers, always ask is `always_ask`
(repro/adapters/ask_policies.py; runs with either user). `--ask-success P`
sets P(fixed | repair after asking) as helpful_repair = misleading_repair = P and allows ASK,
also with --fitted-model (her fitter does not estimate it); record its origin with
--ask-success-source.

Measured priors: `evaluate --measured-priors FILE` gives the controllers train-split rates that
were counted outside her fitter (repro/ask/hec_priors.py writes the file from Q9 for
HumanEvalComm, where no `collect` run exists). The file must name the same task files, model
and decoding, and tasks disjoint from the ones evaluated; the manifest and every trajectory
record priors_source TRAIN_MEASURED and the file's contents.

Differences from her CLI scripts, which hard-code DockerSandbox and the .env client:
  - runner: --backend harness (default; LCB: paper's subprocess runner; her datasets: her
    runner script as a plain subprocess) or docker (her container; not available on Modal)
  - model: --base-url (local vLLM / Ollama). LCB: paper prompts and decoding (T=0.7, 4000
    tokens). Her datasets: her prompts and her default decoding (T=0.2, 1024 tokens)
  - one collection directory per training task, so a failed request loses one task, not the
    whole study; rerunning `collect` with the same --out redoes only tasks that are not graded
    (failed attempts are moved to <out>/failed/ and kept)

Example (Ollama smoke):
  .venv/bin/python -m repro.adapters.run prepare --dataset lcb_post --out repro/experiments/2026-12-02_R2_recovery_lcb_post_smoke_7b/tasks
  .venv/bin/python -m repro.adapters.run collect --tasks-dir repro/experiments/2026-12-02_R2_recovery_lcb_post_smoke_7b/tasks \\
      --out repro/experiments/2026-12-02_R2_recovery_lcb_post_smoke_7b/smoke/training --base-url http://localhost:11434/v1 \\
      --model qwen2.5-coder:7b-instruct --limit 3 --workers 3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

from repro.adapters import SRC
from repro.adapters.agent import LCBAgent, LocalQwenAgent
from repro.adapters.evalplus_tasks import DATASETS as EVALPLUS, write_task_files as write_evalplus
from repro.adapters.humanevalcomm_tasks import BENCHMARK as HEC_BENCHMARK, write_task_files as write_humanevalcomm
from repro.adapters.resample import ALL_POLICIES, RESAMPLE_POLICIES, run_trajectory as run_trajectory_resample
from repro.adapters.costs import PaperPriors, run_trajectory as run_trajectory_costs
from repro.adapters.ask_policies import ASK_POLICIES
from repro.adapters.ask_rates import ROUND_POLICIES, load_ask_rates
from repro.adapters.realistic_user import ASK_MAX_TOKENS, run_trajectory as run_trajectory_realistic
from repro.adapters.lcb_tasks import (
    HIDDEN_FILE, MANIFEST_FILE, PUBLIC_FILE, SELECTIONS, LCBTests, ref_line, sha256_file, write_task_files,
)
from repro.adapters.sandboxes import make_sandbox
from repro.paper_code.lcb_harness import extract_code

from benchmark import FINAL_GRADING_PROTOCOL, load_hidden_tests, load_public_tasks, validate_dataset_files, validate_split_manifest  # noqa: E402
from collect_training import collect_study, grade_study  # noqa: E402
from real_policies import Priors  # noqa: E402
from run_real import grade_submission, rotated_policy_order, run_trajectory, save_json  # noqa: E402

ADAPTER_DIR = Path(__file__).resolve().parent

# Cost columns in paper units, R = 100 (INTEGRATION.md section 3, "Decision"). "tara" is her
# own vector x5; her planner is scale-invariant, so it runs with her unscaled defaults.
COST_COLUMNS = {
    "fast": {"reward": 100.0, "verify": 5.0, "test": 1.0, "model_call": 10.0, "rollback": 0.0, "give_up": True},
    "slow": {"reward": 100.0, "verify": 90.0, "test": 2.0, "model_call": 10.0, "rollback": 0.0, "give_up": True},
    "tara": {"reward": 100.0, "verify": 50.0, "test": 2.0, "model_call": 4.5, "rollback": 2.75, "give_up": False},
}


def cost_priors(column: str) -> dict:
    """Priors cost fields for a column. fast/slow set reward, verify_cost and allow_give_up, which
    her Priors does not have: build them with priors_class(column) (repro/adapters/costs.py)."""
    if column == "tara":
        return {}
    c = COST_COLUMNS[column]
    return {"reward": c["reward"], "verify_cost": c["verify"], "test_cost": c["test"], "debug_cost": c["model_call"],
            "rollback_cost": c["rollback"], "allow_give_up": c["give_up"]}


def priors_class(column: str):
    return Priors if column == "tara" else PaperPriors


def default_break_ties(column: str) -> bool:
    """On in the paper columns, where a free rollback ties with repairing (repro/adapters/costs.py);
    off in hers, which keeps her controller exactly."""
    return column != "tara"


def planner_may_ask_unpriced(column: str, has_hints: bool, priors) -> bool:
    """True when a controller could choose ASK in a paper column. There ASK is not wired: the
    planner would price it at human_cost on her scale (1.3 against a model call at 10), and
    paper_utility has no price for it, so the run would fail at scoring after its model calls."""
    return column != "tara" and has_hints and priors.allow_human


def paper_utility(trace: dict, correct: bool, column: str, ask_price: float | None = None,
                  give_up_penalty: float = 0.0) -> dict:
    """Per-problem utility in paper units: R if submitted and correct, minus C_ver if submitted,
    minus give_up_penalty if it gave up, minus the column's price of every action taken. The first
    generation is free. ASK has no column price (C_human is swept in E6); pass it as ask_price."""
    c = COST_COLUMNS[column]
    price = {"test": c["test"], "debug": c["model_call"], "resample": c["model_call"], "rollback": c["rollback"]}
    if ask_price is not None:
        price["ask"] = ask_price
    actions = [e["action"] for e in trace["events"] if e.get("status") == "completed"]
    unknown = sorted(set(actions) - set(price))
    if unknown:
        raise ValueError(f"no price for actions {unknown} in column {column}")
    submitted = not trace.get("gave_up", False)
    spent = sum(price[a] for a in actions)
    return {"cost_column": column, "submitted": submitted, "correct": correct, "action_cost": spent,
            "give_up_penalty": give_up_penalty,
            "utility": c["reward"] * (submitted and correct) - c["verify"] * submitted
                       - give_up_penalty * (not submitted) - spent}


def now_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")


def source_hashes() -> dict:
    files = [SRC / n for n in ("collect_training.py", "run_real.py", "real_policies.py", "benchmark.py",
                               "qwen_agent.py", "fit_real_model.py")]
    files += sorted(ADAPTER_DIR.glob("*.py"))
    return {str(f.relative_to(SRC.parent)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def load_task_files(tasks_dir: Path):
    public, hidden, manifest = tasks_dir / PUBLIC_FILE, tasks_dir / HIDDEN_FILE, tasks_dir / MANIFEST_FILE
    all_tasks = load_public_tasks(public)
    split = validate_split_manifest(all_tasks, manifest)
    validate_dataset_files(public, hidden, split)
    if "lcb_tests_sha256" not in split:
        return "assert", all_tasks, split, None, public, hidden
    tests = LCBTests.load(**split.get("lcb_selection", SELECTIONS["lcb"]))
    if tests.fingerprint() != split["lcb_tests_sha256"]:
        sys.exit("LCB snapshot differs from the one the task files were frozen with")
    return "lcb", all_tasks, split, tests, public, hidden


DECODING = {"lcb": (0.7, 4000), "assert": (0.2, 1024)}  # paper's / Tara's defaults
# HumanEvalComm is compared with the LCB runs and the Q pilots, so it decodes like them.
DECODING_BY_BENCHMARK = {HEC_BENCHMARK: DECODING["lcb"]}


def make_agent(args, kind: str, split: dict | None = None):
    temperature, max_tokens = DECODING_BY_BENCHMARK.get((split or {}).get("benchmark"), DECODING[kind])
    cls = LCBAgent if kind == "lcb" else LocalQwenAgent
    return cls(args.base_url, args.model, args.api_key,
               temperature=temperature if args.temperature is None else args.temperature,
               max_tokens=max_tokens if args.max_tokens is None else args.max_tokens, timeout=args.timeout)


def make_user(args):
    """The simulated user for --ask-user realistic: the same model at T = 1.0, as in Q9."""
    from repro.ask.humanevalcomm import EVALUATOR_TEMPERATURE
    return LocalQwenAgent(args.base_url, args.model, args.api_key, temperature=EVALUATOR_TEMPERATURE,
                          max_tokens=ASK_MAX_TOKENS, timeout=args.timeout)


def ask_price(args, realistic: bool = False) -> float | None:
    """Paper-unit price of one ASK: --ask-price, else 5 x --human-cost in the "tara" column
    (her vector x5, as for her other costs); fast/slow need --ask-price. The realistic user
    adds the agent's question-writing call at the column's model-call price."""
    human = args.ask_price if args.ask_price is not None else 5 * args.human_cost if args.costs == "tara" else None
    if human is None:
        return None
    return human + (COST_COLUMNS[args.costs]["model_call"] if realistic else 0.0)


def ask_priors(args) -> dict:
    """Priors fields for --ask-success (empty without it)."""
    if args.ask_success is None:
        return {}
    if not 0 < args.ask_success < 1:
        sys.exit("--ask-success must lie strictly between 0 and 1")
    return {"helpful_repair": args.ask_success, "misleading_repair": args.ask_success}


MEASURED_KIND = "train_measured_rates_v1"
MEASURED_REQUIRED = ("initial_correct", "false_pass", "repair_success")
MEASURED_ALLOWED = MEASURED_REQUIRED + ("preserve_correct", "true_pass")


def load_measured_priors(path: Path, split: dict, manifest_path: Path, eval_task_ids, model: str, decoding: dict):
    """Rates counted on the train split outside her fitter (e.g. repro/ask/hec_priors.py).
    Returns (Priors fields, the file's contents). Exits unless the file is for these task files,
    this model and decoding, and its tasks are train tasks disjoint from the evaluated ones."""
    data = json.loads(path.read_text())
    problems = []
    if data.get("kind") != MEASURED_KIND or data.get("split") != "train":
        problems.append(f"not a {MEASURED_KIND} file for the train split")
    if data.get("split_manifest_sha256") != sha256_file(manifest_path):
        problems.append("measured on different task files (split manifest hash differs)")
    measured_on = set(data.get("training_task_ids") or [])
    if not measured_on or not measured_on <= set(split["train_task_ids"]) or measured_on & set(eval_task_ids):
        problems.append("its tasks must be train tasks, disjoint from the evaluated tasks")
    if data.get("requested_model") != model:
        problems.append(f"measured with model {data.get('requested_model')!r}, evaluating {model!r}")
    if data.get("decoding") != decoding:
        problems.append(f"measured with decoding {data.get('decoding')}, evaluating with {decoding}")
    parameters = data.get("parameters") or {}
    if set(MEASURED_REQUIRED) - set(parameters) or set(parameters) - set(MEASURED_ALLOWED):
        problems.append(f"parameters must include {MEASURED_REQUIRED} and only {MEASURED_ALLOWED}")
    if problems:
        sys.exit(f"--measured-priors {path}: " + "; ".join(problems))
    return dict(parameters), data


def mark_measured(directory: Path, source: str) -> None:
    """Her runner labels a trajectory without her fitted model ASSUMED_NOT_FITTED. With measured
    priors that is wrong, so the saved trajectory is relabelled (nothing else changes)."""
    path = directory / "trajectory.json"
    trace = json.loads(path.read_text())
    trace["priors_source"] = "TRAIN_MEASURED"
    trace["measured_priors_source"] = source
    save_json(path, trace)


def parallel(fn, items, workers):
    """Run fn(item) concurrently; return {item_key: exception} for failures."""
    errors = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fn, item): item for item in items}
        for fut in as_completed(futures):
            key = futures[fut][0]
            try:
                fut.result()
            except Exception as error:
                errors[key] = f"{type(error).__name__}: {error}"
                print(f"{key}: FAILED {errors[key]}", flush=True)
    return errors


def cmd_prepare(args):
    if args.dataset in SELECTIONS:
        write_task_files(args.out, **SELECTIONS[args.dataset])
    elif args.dataset == "mbpp":
        source = args.out.parent / "mbpp_source"
        subprocess.run([sys.executable, str(SRC.parent / "scripts/prepare_mbpp.py"), "--download",
                        "--input", str(source / "sanitized-mbpp.json"), "--license-file", str(source / "LICENSE"),
                        "--output-dir", str(args.out)], check=True)
    elif args.dataset == "fixtures":
        shutil.copytree(SRC.parent / "data/fixtures", args.out)
    elif args.dataset in EVALPLUS:
        write_evalplus(args.out, args.dataset)
    elif args.dataset == "humanevalcomm":
        write_humanevalcomm(args.out)
    manifest = json.loads((args.out / MANIFEST_FILE).read_text())
    print(f"{len(manifest['train_task_ids'])} train / {len(manifest['eval_task_ids'])} eval tasks -> {args.out}")


def cmd_collect(args):
    kind, all_tasks, split, tests, public, hidden = load_task_files(args.tasks_dir)
    sandbox = make_sandbox(kind, args.backend, tests, args.harness, args.image)
    sandbox_meta = sandbox.preflight()
    train = [t for t in all_tasks if t["split"] == "train"]
    if args.limit:
        train = train[:args.limit]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    probe = make_agent(args, kind, split)
    metadata = {"tasks_sha256": sha256_file(public), "sandbox": sandbox_meta,
                "python_version": platform.python_version(), "source_sha256": source_hashes(),
                "adapter": "repro.adapters.run collect"}

    def task_dir(qid):
        return out / re.sub(r"[^\w.-]", "_", qid)

    def graded(qid):
        m = task_dir(qid) / "manifest.json"
        return m.exists() and json.loads(m.read_text()).get("status") == "graded"

    todo = []
    for index, task in enumerate(train):
        qid = task["task_id"]
        if graded(qid):
            continue
        if task_dir(qid).exists():
            failed = out / "failed"
            failed.mkdir(exist_ok=True)
            k = len(list(failed.glob(f"{task_dir(qid).name}-*")))
            shutil.move(str(task_dir(qid)), str(failed / f"{task_dir(qid).name}-{k}"))
        todo.append((qid, index, task))
    print(f"{len(train)} train tasks, {len(train) - len(todo)} already graded, {len(todo)} to collect", flush=True)

    def collect_one(item):
        qid, index, task = item
        agent = make_agent(args, kind, split)
        collect_study([task], split, agent, sandbox, task_dir(qid), seed=args.seed + index * 100,
                      max_repairs=args.max_repairs, branch_checkpoints=args.branch_checkpoints,
                      branch_selection=args.branch_selection, branch_continuations=args.branch_continuations,
                      branch_repairs=args.branch_repairs, metadata=metadata)
        print(f"{qid}: collected", flush=True)

    collect_errors = parallel(collect_one, todo, args.workers)

    # Offline grading starts only after every generation/repair call has stopped.
    def grade_one(item):
        qid = item[0]
        grade_study(task_dir(qid), hidden, sandbox)

    to_grade = [item for item in todo if item[0] not in collect_errors]
    grade_errors = parallel(grade_one, to_grade, args.workers)
    status = {t["task_id"]: ("graded" if graded(t["task_id"]) else "not graded") for t in train}
    index = {"created": now_id(), "tasks_dir": str(args.tasks_dir), "requested_model": probe.model,
             "decoding": {"temperature": probe.temperature, "max_tokens": probe.max_tokens},
             "sandbox": sandbox_meta, "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                                                   if k not in ("api_key", "func")},
             "task_status": status, "collect_errors": collect_errors, "grade_errors": grade_errors}
    save_json(out / "collection.json", index)
    n_ok = sum(v == "graded" for v in status.values())
    print(f"graded {n_ok}/{len(train)}; collection errors {len(collect_errors)}, grading errors {len(grade_errors)}")
    print("rerun the same command to redo tasks that are not graded" if n_ok < len(train) else "all train tasks graded")


def graded_dirs(root: Path) -> list[Path]:
    dirs = []
    for m in sorted(root.glob("*/manifest.json")):
        if json.loads(m.read_text()).get("status") == "graded":
            dirs.append(m.parent)
    return dirs


def cmd_fit(args):
    dirs = graded_dirs(args.training)
    if not dirs:
        sys.exit(f"no graded collections in {args.training}")
    print(f"fitting on {len(dirs)} graded per-task collections in {args.training}")
    cmd = [sys.executable, str(SRC / "fit_real_model.py"), *map(str, dirs), "--output", str(args.output),
           "--alpha", str(args.alpha), "--min-support", str(args.min_support),
           "--min-training-tasks", str(args.min_training_tasks), "--min-row-tasks", str(args.min_row_tasks)]
    sys.exit(subprocess.run(cmd).returncode)


def cmd_evaluate(args):
    kind, all_tasks, split, tests, public, hidden = load_task_files(args.tasks_dir)
    sandbox = make_sandbox(kind, args.backend, tests, args.harness, args.image)
    sandbox_meta = sandbox.preflight()
    tasks = [t for t in all_tasks if t["split"] == "eval"]
    if args.limit:
        tasks = tasks[:args.limit]
    agent = make_agent(args, kind, split)
    decoding = {"temperature": agent.temperature, "max_tokens": agent.max_tokens}
    priors_metadata = None
    measured = None
    if sum(map(bool, (args.fitted_model, args.measured_priors, args.allow_assumed_priors))) > 1:
        sys.exit("pass one of --fitted-model, --measured-priors, --allow-assumed-priors")
    if args.fitted_model:
        from fit_real_model import load_fitted_parameters
        parameters, priors_metadata = load_fitted_parameters(
            args.fitted_model, eval_task_ids=[t["task_id"] for t in tasks],
            requested_model=agent.model, decoding=decoding)
        if priors_metadata.get("split_manifest") != split:
            sys.exit("Fitted model and evaluation must use the same frozen task files")
        if priors_metadata.get("sandbox") != sandbox_meta:
            sys.exit("Fitted model and evaluation must use the same runner settings")
        priors = priors_class(args.costs)(**parameters, human_cost=args.human_cost, human_reliability=args.human_reliability,
                        allow_human=args.ask_success is not None, max_repairs=args.max_repairs,
                        **ask_priors(args), **cost_priors(args.costs))
    elif args.measured_priors:
        parameters, measured = load_measured_priors(
            args.measured_priors, split, args.tasks_dir / MANIFEST_FILE, [t["task_id"] for t in tasks],
            agent.model, decoding)
        priors = priors_class(args.costs)(**parameters, human_cost=args.human_cost, human_reliability=args.human_reliability,
                        allow_human=args.ask_success is not None, max_repairs=args.max_repairs,
                        **ask_priors(args), **cost_priors(args.costs))
    elif args.allow_assumed_priors:
        priors = priors_class(args.costs)(human_cost=args.human_cost, human_reliability=args.human_reliability,
                        max_repairs=args.max_repairs, **ask_priors(args), **cost_priors(args.costs))
    else:
        sys.exit("evaluate needs --fitted-model, --measured-priors (train-split rates counted outside her "
                 "fitter) or --allow-assumed-priors (an uncalibrated pilot)")
    has_hints = any(t.get("human_hint") for t in tasks)
    realistic = args.ask_user == "realistic" and has_hints
    if realistic and set(args.policies) & set(RESAMPLE_POLICIES):
        sys.exit("--ask-user realistic does not combine with the resample policies yet")
    if realistic:
        # The agent's question-writing call is a model call; the controller plans with it.
        priors = replace(priors, human_cost=priors.human_cost + priors.debug_cost)
    paper_column = args.costs != "tara"
    break_ties = default_break_ties(args.costs) if args.break_ties is None else args.break_ties
    rounds = set(args.policies) & set(ROUND_POLICIES)
    if bool(rounds) != bool(args.ask_rates):
        sys.exit(f"{', '.join(ROUND_POLICIES)} need --ask-rates, and --ask-rates is only used by them")
    ask_rates = load_ask_rates(args.ask_rates) if args.ask_rates else None
    give_up = args.give_up_penalty is not None
    if give_up:
        if paper_column or args.give_up_penalty < 0:
            sys.exit("--give-up-penalty is for --costs tara (E6) and must be >= 0; the paper columns give up at 0")
        if set(args.policies) & set(RESAMPLE_POLICIES):
            sys.exit("--give-up-penalty does not combine with the resample policies yet")
        # Her units are paper units / 5 (R 20, C_ver 10): giving up is worth -G / 5 to the planner.
        scale = COST_COLUMNS["tara"]["reward"] / 20.0
        priors = PaperPriors(**asdict(priors), reward=20.0, verify_cost=COST_COLUMNS["tara"]["verify"] / scale,
                             allow_give_up=True, give_up_value=-args.give_up_penalty / scale)
    if paper_column and (realistic or set(args.policies) & set(ASK_POLICIES + ROUND_POLICIES)):
        sys.exit(f"--costs {args.costs} (give-up) is not wired into the ASK runner yet; use --costs tara for ASK")
    if planner_may_ask_unpriced(args.costs, has_hints, priors):
        sys.exit(f"--costs {args.costs}: these tasks have hints and ASK is allowed, so the planners and "
                 "fixed_escalation can ask, but ASK has no price in the paper columns (human_cost stays on her "
                 "scale and utility.json cannot be scored). Use --costs tara for ASK, or a fitted model without "
                 "--ask-success, which turns ASK off.")
    if set(args.policies) & set(ASK_POLICIES) and not (has_hints and priors.allow_human):
        sys.exit("always_ask needs tasks with hints and ASK allowed (--ask-success with --fitted-model)")
    if has_hints and args.ask_user == "hint" and priors.allow_human:
        print("WARNING: --ask-user hint hands over the task's whole human_hint (on HumanEvalComm the original "
              "description): the ceiling, not a realistic user. ASK experiments use --ask-user realistic "
              "(repro/AGENTS.md).", file=sys.stderr, flush=True)

    run_dir = args.out / now_id()
    run_dir.mkdir(parents=True)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in ("api_key", "func")}
    manifest = {"experiment_type": "REAL_QWEN", "status": "running", "label_protocol": FINAL_GRADING_PROTOCOL,
                "primary_outcome": "passes_all_available_assertions", "settings": settings,
                "tasks_sha256": sha256_file(public), "split_manifest": split,
                "hidden_file_sha256": sha256_file(hidden), "sandbox": sandbox_meta, "priors": asdict(priors),
                "priors_source": ("TRAINING_FITTED" if priors_metadata else "TRAIN_MEASURED" if measured
                                  else "ASSUMED_NOT_FITTED"),
                "fitted_model": priors_metadata, "measured_priors": measured,
                "requested_model": agent.model, "decoding": decoding,
                "python_version": platform.python_version(), "source_sha256": source_hashes(),
                "task_ids": [t["task_id"] for t in tasks],
                "pairing": "same task IDs and requested seeds; policies share one initial generation per task/replicate",
                "initial_generation": "one shared actual generation per task/replicate; fresh policy-specific repairs",
                "policy_order": "Rotate requested order by task index plus replicate index",
                "resource_limits": {"max_actions_per_policy": args.max_actions,
                                    "max_repair_calls_per_policy": args.max_repairs,
                                    "max_output_tokens_per_call": agent.max_tokens},
                "adapter": "repro.adapters.run evaluate", "stopped_after_error": False,
                "cost_column": {"name": args.costs, **COST_COLUMNS[args.costs]},
                "controller": {"adapter": "repro.adapters.costs" if paper_column or give_up else "src (hers)",
                               "give_up": COST_COLUMNS[args.costs]["give_up"] or give_up,
                               "give_up_penalty_paper_units": args.give_up_penalty, "break_ties": break_ties},
                "ask_rates": ask_rates,
                "resample": {"success": args.resample_success, "cost": args.resample_cost,
                             "success_source": args.resample_source},
                "ask": {"user": args.ask_user if has_hints else "none (no hints)",
                        "success": args.ask_success,
                        "success_source": args.ask_success_source, "price_paper_units": ask_price(args, realistic),
                        "planning_cost": priors.human_cost,
                        "question_call_included": realistic}}
    save_json(run_dir / "manifest.json", manifest)

    def evaluate_one(item):
        qid, task_number, task = item
        worker_agent = make_agent(args, kind, split)
        user = make_user(args) if realistic else None
        for repeat in range(args.repeats):
            seed = args.seed + task_number * 10000 + repeat * 100
            initial_path = run_dir / f"task{task_number:03d}-rep{repeat}-initial.json"
            save_json(initial_path, {"status": "attempting", "task_id": qid, "seed": seed})
            try:
                initial = worker_agent.generate_solution(task, seed=seed)
            except Exception:
                save_json(initial_path, {"status": "error", "task_id": qid,
                                         "last_attempted_request": getattr(worker_agent, "last_request", None)})
                raise
            save_json(initial_path, {"status": "complete", "call": initial})
            for policy in rotated_policy_order(args.policies, task_number, repeat):
                directory = run_dir / f"task{task_number:03d}-rep{repeat}-{policy}"
                if paper_column:
                    trace = run_trajectory_costs(task, worker_agent, sandbox, policy, priors, args.max_actions,
                                                 seed, directory, initial, initial_path.name, priors_metadata,
                                                 args.resample_success, args.resample_cost, args.resample_source,
                                                 break_ties=break_ties)
                elif policy in RESAMPLE_POLICIES:
                    trace = run_trajectory_resample(task, worker_agent, sandbox, policy, priors, args.max_actions,
                                                    seed, directory, initial, initial_path.name, priors_metadata,
                                                    args.resample_success, args.resample_cost, args.resample_source)
                elif realistic or give_up or policy in ASK_POLICIES + ROUND_POLICIES:
                    trace = run_trajectory_realistic(task, worker_agent, sandbox, policy, priors, args.max_actions,
                                                     seed, directory, user, initial, initial_path.name,
                                                     priors_metadata, "realistic" if realistic else "hint",
                                                     ask_rates)
                else:
                    trace = run_trajectory(task, worker_agent, sandbox, policy, priors, args.max_actions, seed,
                                           directory, initial, initial_path.name, priors_metadata)
                withheld = load_hidden_tests(hidden, {qid})[qid]
                score = grade_submission(trace, withheld, sandbox, directory)
                if measured:
                    mark_measured(directory, str(args.measured_priors))
                utility = paper_utility(trace, score["final"]["passed"], args.costs, ask_price(args, realistic),
                                        args.give_up_penalty or 0.0)
                save_json(directory / "utility.json", {"task_id": qid, "policy": policy, "repeat": repeat, **utility})
                print(qid, policy, "correct=", score["final"]["passed"], "utility=", utility["utility"], flush=True)

    errors = parallel(evaluate_one, [(t["task_id"], i, t) for i, t in enumerate(tasks)], args.workers)
    manifest.update(status="error" if errors else "complete", stopped_after_error=bool(errors), task_errors=errors)
    save_json(run_dir / "manifest.json", manifest)
    print(f"{len(tasks) - len(errors)}/{len(tasks)} eval tasks finished -> {run_dir}")
    if paper_column:
        # Her summarizer counts the final code of an episode that gave up as a submission.
        print(f"paper-column results are in {run_dir}/*/utility.json (submitted, correct, utility); "
              "src/summarize_real.py does not know give-up")
    else:
        print(f"summarize with: python src/summarize_real.py {run_dir}")


def cmd_parity(args):
    """Regrade baseline raw responses; L2_public_tests and Y must match."""
    tests = LCBTests.load()
    sandbox = make_sandbox("lcb", args.backend, tests, args.harness, args.image)
    sandbox.preflight()
    gen_dir = args.records.parent
    records = [json.loads(l) for l in open(args.records) if l.strip()]
    if args.limit:
        records = records[:args.limit]

    def check(rec):
        qid, pid = str(rec["instance_id"]), rec["patch_id"]
        code = extract_code((gen_dir / "raw_responses" / f"{qid}_p{pid}.txt").read_text())
        case = tests.problems[qid]
        refs = lambda kind: "\n".join(ref_line(qid, kind, i) for i in range(len(case[kind])))
        pub, hid = sandbox.run(code, refs("public")), sandbox.run(code, refs("private"))
        return (qid, pid), (pub["passed"] == rec["L2_public_tests"], hid["passed"] == bool(rec["Y"]), pub["feedback"])

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = dict(pool.map(check, records))
    bad = {k: v for k, v in results.items() if not (v[0] and v[1])}
    print(f"{len(results)} records; L2 mismatches {sum(not v[0] for v in results.values())}, "
          f"Y mismatches {sum(not v[1] for v in results.values())}", sorted(bad)[:20])
    if args.show_feedback:
        for k, v in list(results.items())[:args.show_feedback]:
            print(f"--- {k}\n{v[2]}")
    sys.exit(1 if bad else 0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def runner_args(s):
        s.add_argument("--backend", choices=["harness", "docker"], default="harness")
        s.add_argument("--harness", choices=["lcb_prelude", "repo"], default="lcb_prelude")
        s.add_argument("--image", default="cs238-python-sandbox:1", help="docker backend only")
        s.add_argument("--workers", type=int, default=8)

    def model_args(s):
        s.add_argument("--tasks-dir", type=Path, required=True)
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
        s.add_argument("--model", required=True)
        s.add_argument("--api-key", default="EMPTY")
        s.add_argument("--temperature", type=float, default=None, help="default: 0.7 for lcb and humanevalcomm, 0.2 for her datasets")
        s.add_argument("--max-tokens", type=int, default=None, help="default: 4000 for lcb, 1024 for her datasets")
        s.add_argument("--timeout", type=float, default=300)
        s.add_argument("--limit", type=int, default=0, help="first N tasks of the split (0 = all)")
        s.add_argument("--max-repairs", type=int, default=3, choices=range(4))
        runner_args(s)

    s = sub.add_parser("prepare")
    s.add_argument("--dataset", choices=["lcb", "lcb_post", "mbpp", "fixtures", *EVALPLUS, "humanevalcomm"], default="lcb_post")
    s.add_argument("--out", type=Path, required=True)
    s.set_defaults(func=cmd_prepare)

    s = sub.add_parser("collect")
    model_args(s)
    s.add_argument("--seed", type=int, default=238)
    s.add_argument("--branch-checkpoints", type=int, default=1, help="checkpoint probes per task")
    s.add_argument("--branch-selection", choices=["all", "failed"], default="all")
    s.add_argument("--branch-continuations", type=int, default=2)
    s.add_argument("--branch-repairs", type=int, default=1, choices=range(1, 4))
    s.set_defaults(func=cmd_collect)

    s = sub.add_parser("fit")
    s.add_argument("training", type=Path, help="collect --out directory")
    s.add_argument("--output", type=Path, required=True)
    s.add_argument("--alpha", type=float, default=1.0)
    s.add_argument("--min-support", type=int, default=5)
    s.add_argument("--min-training-tasks", type=int, default=5)
    s.add_argument("--min-row-tasks", type=int, default=3)
    s.set_defaults(func=cmd_fit)

    s = sub.add_parser("evaluate")
    model_args(s)
    s.add_argument("--seed", type=int, default=1238)
    s.add_argument("--policies", nargs="+", choices=ALL_POLICIES + ASK_POLICIES + ROUND_POLICIES, default=["fixed_retry", "one_step_voi", "pomdp"])
    s.add_argument("--repeats", type=int, default=1)
    s.add_argument("--costs", choices=sorted(COST_COLUMNS), default="tara",
                   help="cost column, paper units (INTEGRATION.md section 3); fast/slow add give-up via repro/adapters/costs.py")
    s.add_argument("--max-actions", type=int, default=7)
    s.add_argument("--fitted-model", type=Path)
    s.add_argument("--allow-assumed-priors", action="store_true")
    s.add_argument("--measured-priors", type=Path,
                   help="train-split rates counted outside her fitter (repro/ask/hec_priors.py); checked against "
                        "the task files, model and decoding")
    s.add_argument("--human-cost", type=float, default=1.3)
    s.add_argument("--human-reliability", type=float, default=0.75)
    s.add_argument("--resample-success", type=float, default=None,
                   help="P(fresh solution correct) for the resample policies; default: the priors' initial_correct")
    s.add_argument("--resample-cost", type=float, default=None, help="default: the priors' debug_cost (one model call)")
    s.add_argument("--resample-source", default=None, help="where --resample-success comes from, recorded in every trace")
    s.add_argument("--break-ties", action=argparse.BooleanOptionalAction, default=None,
                   help="break exact planner ties toward not rolling back (default: on for fast/slow, off for tara)")
    s.add_argument("--ask-user", choices=["hint", "realistic"], default="hint",
                   help="USE realistic FOR ASK EXPERIMENTS: Q9's ask_q user (repro/adapters/realistic_user.py). "
                        "hint (default, her runner): the whole human_hint, on HumanEvalComm the ceiling")
    s.add_argument("--ask-success", type=float, default=None,
                   help="P(fixed | repair after asking), set as helpful_repair = misleading_repair; allows ASK "
                        "with --fitted-model (Q9 train: 0.354 realistic, 0.670 whole description)")
    s.add_argument("--ask-success-source", default=None, help="where --ask-success comes from, recorded in the manifest")
    s.add_argument("--ask-rates", type=Path, default=None,
                   help="JSON with plain / ask_first / ask_later repair rates for the *_rounds policies "
                        "(repro/adapters/ask_rates.py; Q9 + Q10 train: repro/experiments/2026-12-05_A14_q12_decisions/eval/ask_rates_train.json)")
    s.add_argument("--give-up-penalty", type=float, default=None,
                   help="E6 in her column with a give-up action: what leaving a task unsolved costs, paper units "
                        "(0 = the paper's give-up; 50 = C_ver, no better than submitting failing code). One value "
                        "per run; sweep with several runs (A16)")
    s.add_argument("--ask-price", type=float, default=None,
                   help="paper-unit price of one ASK in utility.json; default 5 x --human-cost for --costs tara")
    s.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("parity")
    s.add_argument("records", type=Path, help="baseline critic_results.jsonl (raw_responses/ next to it)")
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--show-feedback", type=int, default=0)
    runner_args(s)
    s.set_defaults(func=cmd_parity)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

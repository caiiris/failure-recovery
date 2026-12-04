"""HumanEvalComm (Wu and Fard, TOSEM 2025) as assert-style task files for Tara's pipeline:
the E6 / ASK benchmark (decision I17, spec in repro/ask/HEC_SPEC.md).

One task per (HumanEval problem, description variant):

  task_id         "HumanEval/<n>#<category>", category in CATEGORIES. "original" is the
                  intact HumanEval description (the control: nothing is missing).
  prompt          that variant's description (HumanEvalComm's prompt1a ... prompt3acp).
  entry_point     the function the variant defines: the HumanEval name, or `candidate`
                  when the variant hides the name, so no test reveals it.
  visible_tests   the humanevalplus visible tests (first 3 EvalPlus inputs, which are
                  the original HumanEval inputs), calling entry_point.
  hidden tests    the full EvalPlus suite, check(entry_point).
  human_hint      what the simulated user knows: the original HumanEval description.
                  Tara's ask returns it with probability human_reliability, otherwise her
                  default distractor ("Review the specification carefully."). For the
                  "original" variant the hint restates the prompt (a placebo).

Problems and split are those of `prepare --dataset humanevalplus` (same build rule,
reference check and paper_split), so every variant of a problem is on the same side and
HumanEval/<n> is train here iff it is train there. A variant is dropped if the reference solution,
renamed to the variant's function, fails its tests.

HumanEvalComm's data has no license file, so it is read from the local clone
(external/human-eval-comm, gitignored) and the built files stay under repro/data/.
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from repro.adapters.evalplus_tasks import (DATASETS, REFERENCE_MAX_S, VISIBLE_K, check_reference,
                                           humanevalplus_task, load_rows)
from repro.adapters.lcb_tasks import HIDDEN_FILE, MANIFEST_FILE, PUBLIC_FILE, sha256_file
from repro.baselines.heuristics import paper_split

ROOT = Path(__file__).resolve().parent.parent.parent
HEC_DIR = ROOT / "external" / "human-eval-comm"
HEC_COMMIT = "794a91f"
BENCHMARK = "humanevalcomm_on_humanevalplus"
CATEGORIES = {"original": "prompt", "1a": "prompt1a", "1c": "prompt1c", "1p": "prompt1p",
              "2ac": "prompt2ac", "2ap": "prompt2ap", "2cp": "prompt2cp", "3acp": "prompt3acp"}
HINT = "The user answers: here is the full original description of the task.\n\n{original}"
RENAMED = "\n\nKeep the required function name `{name}`; the tests call it."


def problem_id(task_id: str) -> str:
    return task_id.split("#")[0]


def category(task_id: str) -> str:
    return task_id.split("#")[1]


def original_description(hint: str) -> str:
    """The original description inside a task's human_hint (what the simulated user knows)."""
    head = HINT.split("{original}")[0]
    if not hint.startswith(head):
        raise ValueError("not a HumanEvalComm hint")
    return hint[len(head):].split("\n\nKeep the required function name")[0]


def load_hec(hec_dir: Path = HEC_DIR) -> list[dict]:
    path = Path(hec_dir) / "Benchmark" / "HumanEvalComm.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def function_name(prompt: str, entry: str) -> str:
    defs = re.findall(r"^\s*def\s+(\w+)\s*\(", prompt, re.M)
    if not defs:
        raise ValueError("variant defines no function")
    return entry if entry in defs else defs[-1]


def rename_calls(text: str, entry: str, name: str) -> str:
    return text if name == entry else re.sub(rf"\b{re.escape(entry)}\(", f"{name}(", text)


def variant_task(hec_row: dict, base: tuple[dict, str, str], cat: str) -> tuple[dict, str, str]:
    """(public, hidden, reference) for one variant, from the humanevalplus task of its problem."""
    public, hidden, reference = base
    prompt = hec_row.get(CATEGORIES[cat])
    if not prompt:
        raise ValueError("variant not in HumanEvalComm")
    entry = public["entry_point"]
    name = function_name(prompt, entry)
    visible = [rename_calls(t, entry, name) for t in public["visible_tests"]]
    hidden = hidden.rsplit(f"check({entry})", 1)[0] + f"check({name})\n"
    hint = HINT.format(original=hec_row["prompt"].strip())
    if name != entry:
        reference += f"\n\n{name} = {entry}\n"
        hint += RENAMED.format(name=name)
    task = {"task_id": f"{public['task_id']}#{cat}", "prompt": prompt, "entry_point": name,
            "visible_tests": visible, "human_hint": hint}
    return task, hidden, reference


def write_task_files(out_dir: Path, categories: list[str] | None = None, hec_dir: Path = HEC_DIR,
                     plus_rows: list[dict] | None = None, workers: int = 8) -> dict:
    from repro.adapters.sandboxes import AssertSubprocessSandbox
    categories = list(CATEGORIES) if categories is None else categories
    if unknown := set(categories) - set(CATEGORIES):
        raise ValueError(f"unknown categories {sorted(unknown)}")
    hec = {r["name"]: r for r in load_hec(hec_dir)}
    plus_rows = load_rows("humanevalplus") if plus_rows is None else plus_rows
    sandbox = AssertSubprocessSandbox()

    def check(t):
        c = check_reference(*t, sandbox)
        return c if c["passed"] and c["seconds"] <= REFERENCE_MAX_S else {**c, "passed": False}

    base, dropped = {}, {}
    for row in plus_rows:
        try:
            base[row["task_id"]] = humanevalplus_task(row)
        except (ValueError, SyntaxError) as error:
            dropped[row["task_id"]] = f"build: {error}"
    train_problems, eval_problems = paper_split(sorted(base))  # = evalplus_tasks' humanevalplus split
    with ThreadPoolExecutor(workers) as pool:
        base_checks = dict(zip(base, pool.map(check, base.values())))
    for pid, c in base_checks.items():
        if not c["passed"]:
            dropped[pid] = f"reference: {c}"
        elif pid not in hec:
            dropped[pid] = "not in HumanEvalComm"
    problems = sorted(p for p in base if p not in dropped)
    train_problems = [p for p in train_problems if p not in dropped]
    eval_problems = [p for p in eval_problems if p not in dropped]

    built = {}
    for pid in problems:
        for cat in categories:
            try:
                public, hidden, reference = variant_task(hec[pid], base[pid], cat)
            except ValueError as error:
                if str(error) != "variant not in HumanEvalComm":
                    dropped[f"{pid}#{cat}"] = f"build: {error}"
                continue
            built[public["task_id"]] = (public, hidden, reference)
    with ThreadPoolExecutor(workers) as pool:
        checks = dict(zip(built, pool.map(check, built.values())))
    for task_id, c in checks.items():
        if not c["passed"]:
            dropped[task_id] = f"reference: {c}"
            del built[task_id]

    train = set(train_problems)
    source = f"HumanEvalComm@{HEC_COMMIT} + {DATASETS['humanevalplus']['hf']}@{DATASETS['humanevalplus']['revision']}"
    public_rows, hidden_rows = [], []
    for task_id in sorted(built):
        public, hidden, _ = built[task_id]
        public_rows.append({**public, "split": "train" if problem_id(task_id) in train else "eval",
                            "benchmark": BENCHMARK, "source": source})
        hidden_rows.append({"task_id": task_id, "hidden_tests": hidden})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for file, items in ((PUBLIC_FILE, public_rows), (HIDDEN_FILE, hidden_rows)):
        (out_dir / file).write_text("".join(json.dumps(r) + "\n" for r in items))
    counts = {cat: {s: sum(1 for r in public_rows if category(r["task_id"]) == cat and r["split"] == s)
                    for s in ("train", "eval")} for cat in categories}
    manifest = {
        "benchmark": BENCHMARK, "source": source,
        "license": "HumanEvalComm: no license file in the repository (built locally, not committed); "
                   "humanevalplus: apache-2.0 (Hugging Face dataset card)",
        "train_task_ids": sorted(r["task_id"] for r in public_rows if r["split"] == "train"),
        "eval_task_ids": sorted(r["task_id"] for r in public_rows if r["split"] == "eval"),
        "train_problem_ids": sorted(train_problems), "eval_problem_ids": sorted(eval_problems),
        "public_sha256": sha256_file(out_dir / PUBLIC_FILE), "hidden_sha256": sha256_file(out_dir / HIDDEN_FILE),
        "categories": categories, "tasks_per_category": counts,
        "visible_rule": f"humanevalplus visible tests (first {VISIBLE_K} EvalPlus inputs, with_message), "
                        "calls renamed to the variant's function",
        "hidden_rule": "full EvalPlus suite, check(<variant function>); final label = visible AND hidden",
        "hint_rule": "human_hint = the original HumanEval description; no distractor_hint (Tara's default text)",
        "reference_check": {"runner": "AssertSubprocessSandbox (10 s)", "max_seconds": REFERENCE_MAX_S,
                            "variant_reference": "canonical solution, aliased to the variant's function name"},
        "dropped": dropped,
        "split_rule": "paper_split over the HumanEval problem ids that build, then drops removed (identical to "
                      "prepare --dataset humanevalplus); every variant of a problem is on its problem's side",
        "grouping": "variants of one problem share tests and solution: cluster by problem_id (task_id before '#') "
                    "in any bootstrap or support count",
        "contamination": "HumanEval (2021-07) and its solutions are in pretraining corpora; the damaged descriptions "
                         "are public since 2024-06, before Qwen2.5-Coder's release, so they may be too. Q3 found no use "
                         "of hidden function names; see repro/ask/HEC_SPEC.md. Not a clean benchmark.",
    }
    (out_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest

"""Load tasks, check splits, and grade saved solutions offline."""

import json
import hashlib
import keyword
from pathlib import Path

PUBLIC_FIELDS = {"task_id", "prompt", "entry_point", "visible_tests", "split",
                 "benchmark", "human_hint", "distractor_hint", "source"}
FINAL_GRADING_PROTOCOL = "visible_and_withheld_v1"


def compose_final_tests(problem, withheld_tests):
    """Final correctness requires the visible AND withheld assertions.

    Call only in offline grading. The controller still receives visible tests
    alone, and the frozen public/withheld dataset files remain unchanged.
    """
    visible = problem.get("visible_tests")
    if (not isinstance(visible, list) or not visible
            or any(not isinstance(test, str) or not test.strip() for test in visible)):
        raise ValueError("Final grading needs the original nonempty visible test list")
    if not isinstance(withheld_tests, str) or not withheld_tests.strip():
        raise ValueError("Final grading needs a nonempty withheld test suite")
    return "\n".join(visible) + "\n\n" + withheld_tests


def final_grading_provenance(problem, withheld_tests):
    """Fingerprint the exact label definition without copying tests into logs."""
    combined = compose_final_tests(problem, withheld_tests)
    return {"label_protocol": FINAL_GRADING_PROTOCOL,
            "correctness_definition": "passes_visible_and_withheld_tests",
            "primary_outcome": "passes_all_available_assertions",
            "visible_tests_sha256": hashlib.sha256("\n".join(problem["visible_tests"]).encode()).hexdigest(),
            "hidden_tests_sha256": hashlib.sha256(withheld_tests.encode()).hexdigest(),
            "final_tests_sha256": hashlib.sha256(combined.encode()).hexdigest()}


def grade_available_tests(problem, code, withheld_tests, sandbox):
    """Grade both suites separately, retaining raw withheld-only outcomes.

    This helper is offline only. A visible failure can never be labeled correct
    just because the remaining assertions pass. Infrastructure errors propagate
    instead of becoming observations of bad candidate code.
    """
    compose_final_tests(problem, withheld_tests)  # Validate both nonempty suites.
    results = []
    for tests in ("\n".join(problem["visible_tests"]), withheld_tests):
        result = sandbox.run(code, tests)
        if (type(result.get("passed")) is not bool
                or result.get("status") not in ("completed", "timeout", "output_limit",
                                                "memory_limit", "cpu_limit")):
            raise ValueError("Offline grading requires valid candidate outcomes, not infrastructure errors")
        results.append(result)
    visible, withheld = results
    passed = visible["passed"] and withheld["passed"]
    times = [visible.get("seconds"), withheld.get("seconds")]
    return {"passed": passed, "passes_all_available_assertions": passed,
            "status": "completed", "visible_result": visible, "withheld_result": withheld,
            "seconds": sum(times) if all(isinstance(value, (int, float)) for value in times) else None}


def read_jsonl(path):
    records = []
    with Path(path).open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                raise ValueError(f"Invalid JSON at line {line_number}.") from None
            if not isinstance(record, dict):
                raise ValueError(f"Line {line_number} must be a JSON object.")
            records.append(record)
    if not records:
        raise ValueError("The task file is empty.")
    ids = [record.get("task_id") for record in records]
    if any(not isinstance(task_id, str) or not task_id for task_id in ids):
        raise ValueError("Every record needs a nonempty task_id.")
    if len(ids) != len(set(ids)):
        raise ValueError("Task IDs must be unique.")
    return records


def load_public_tasks(path, split=None):
    tasks = read_jsonl(path)
    for task in tasks:
        if set(task) - PUBLIC_FIELDS:
            raise ValueError("Unexpected public fields: keep hidden tests and reference solutions in a separate file.")
        for name in ("prompt", "entry_point", "benchmark"):
            if not isinstance(task.get(name), str) or not task[name].strip():
                raise ValueError(f"Each public task needs a nonempty {name}.")
        entry = task["entry_point"]
        if not entry.isidentifier() or keyword.iskeyword(entry):
            raise ValueError("entry_point must be a Python function name.")
        tests = task.get("visible_tests")
        if not isinstance(tests, list) or not tests or any(not isinstance(test, str) or not test.strip() for test in tests):
            raise ValueError("visible_tests must be a nonempty list of Python test strings.")
        if task.get("split") not in ("train", "eval"):
            raise ValueError("Each task must be assigned to train or eval before experimentation.")
        for name in ("human_hint", "distractor_hint", "source"):
            if name in task and not isinstance(task[name], str):
                raise ValueError(f"{name} must be text.")
    if split is not None:
        if split not in ("train", "eval"):
            raise ValueError("Choose split train or eval.")
        tasks = [task for task in tasks if task["split"] == split]
        if not tasks:
            raise ValueError(f"No tasks are assigned to split {split}.")
    return tasks


def load_hidden_tests(path, task_ids=None):
    """Call only from the final grader, after the controller has stopped."""
    tests = {}
    for record in read_jsonl(path):
        if set(record) != {"task_id", "hidden_tests"}:
            raise ValueError("Hidden records must contain only task_id and hidden_tests.")
        if not isinstance(record["hidden_tests"], str) or not record["hidden_tests"].strip():
            raise ValueError("hidden_tests must be a nonempty Python test string.")
        tests[record["task_id"]] = record["hidden_tests"]
    if task_ids is not None:
        missing = set(task_ids) - set(tests)
        if missing:
            raise ValueError("Missing hidden tests for one or more selected tasks.")
        tests = {task_id: tests[task_id] for task_id in task_ids}
    return tests


def validate_split_manifest(tasks, path):
    """Check a predeclared problem-level split and its provenance."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("The split manifest must be a JSON object.")
    for name in ("benchmark", "source", "license"):
        if not isinstance(manifest.get(name), str) or not manifest[name].strip():
            raise ValueError(f"The split manifest needs {name} provenance.")
    for name in ("train_task_ids", "eval_task_ids"):
        ids = manifest.get(name)
        if not isinstance(ids, list) or any(not isinstance(value, str) for value in ids):
            raise ValueError(f"Manifest {name} must be a list of task IDs.")
        if len(ids) != len(set(ids)):
            raise ValueError("The split manifest contains duplicate task IDs.")
    train = set(manifest["train_task_ids"])
    evaluation = set(manifest["eval_task_ids"])
    if train & evaluation:
        raise ValueError("Training and evaluation task IDs overlap.")
    if train | evaluation != {task["task_id"] for task in tasks}:
        raise ValueError("The manifest must cover exactly the public task IDs.")
    for task in tasks:
        expected = "train" if task["task_id"] in train else "eval"
        if task["split"] != expected or task["benchmark"] != manifest["benchmark"]:
            raise ValueError("Task metadata disagrees with the split manifest.")
    return manifest


def validate_dataset_files(public_path, hidden_path, manifest):
    """Check frozen files by bytes without executing or exposing test content."""
    for path, name in ((public_path, "public_sha256"), (hidden_path, "hidden_sha256")):
        if path is not None and name in manifest:
            fingerprint = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            if fingerprint != manifest[name]:
                raise ValueError("Dataset file changed after the split was frozen: " + name)

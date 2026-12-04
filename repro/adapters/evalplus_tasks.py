"""EvalPlus (HumanEval+ / MBPP+) as assert-style task files for Tara's recovery pipeline.

Visible tests are what the agent sees; the EvalPlus suite is the hidden ground truth:

  humanevalplus  164 problems. Visible = the first VISIBLE_K inputs of the EvalPlus suite
                 (these are the original HumanEval test inputs) as plain asserts, with
                 EvalPlus's expected outputs. Hidden = the full EvalPlus check(candidate).
  mbppplus       378 problems. Visible = the original MBPP test_list asserts (3). Hidden =
                 the full EvalPlus suite.

Expected outputs come precomputed in the EvalPlus files, so building tasks runs no
reference code. Validation does: every reference solution is graded once with Tara's
runner (AssertSubprocessSandbox, her 10 s limit) on visible + hidden tests, and problems
whose reference fails or needs more than REFERENCE_MAX_S are dropped (listed in the
manifest), so a correct candidate is not failed by the time limit. Reference code never
enters the task files.

Split = paper_split (sorted ids, seed 42, 75% train), as for the LCB task files, over the
problems that build; the timed reference check then only removes problems from their side.
Both datasets are old and public: contamination is likely (see the manifest).
"""
from __future__ import annotations

import ast
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from repro.adapters.lcb_tasks import HIDDEN_FILE, MANIFEST_FILE, PUBLIC_FILE, sha256_file
from repro.baselines.heuristics import paper_split

DATASETS = {
    "humanevalplus": {"hf": "evalplus/humanevalplus", "revision": "d32357cf319e50e9c8d8dab5ea876c72b0fd321b",
                      "benchmark": "humanevalplus_visible_base3"},
    "mbppplus": {"hf": "evalplus/mbppplus", "revision": "b2d74c91837c3f2a20c1299ae98133cbe7cfa077",
                 "benchmark": "mbppplus_visible_original"},
}
VISIBLE_K = 3
VISIBLE_MAX_CHARS = 300
REFERENCE_MAX_S = 2.5
_DATA_NAMES = {"__builtins__": {"float": float, "complex": complex, "set": set, "frozenset": frozenset,
                                "tuple": tuple, "list": list, "dict": dict}, "inf": math.inf, "nan": math.nan}


def suite_data(test: str) -> tuple[list, list, float]:
    """The `inputs` and `results` literals and the atol of an EvalPlus suite (data only)."""
    found = {}
    for node in ast.walk(ast.parse(test)):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in ("inputs", "results"):
            found[node.targets[0].id] = eval(compile(ast.Expression(node.value), "suite", "eval"), dict(_DATA_NAMES))
    atol = re.search(r"assertion\(.*?\(\*inp\),\s*exp,\s*([^)]+)\)", test)
    if set(found) != {"inputs", "results"} or len(found["inputs"]) != len(found["results"]) or not atol:
        raise ValueError("suite has no inputs/results literals (expected outputs computed by an embedded "
                         "reference or a custom check)")
    return found["inputs"], found["results"], float(eval(atol.group(1), dict(_DATA_NAMES)))


def _is_floats(x) -> bool:
    return isinstance(x, float) or (isinstance(x, (list, tuple)) and bool(x) and all(isinstance(i, float) for i in x))


def visible_assert(entry: str, args: list, expected, atol: float) -> str:
    call = f"{entry}({', '.join(map(repr, args))})"
    tol = max(atol, 1e-6)
    if isinstance(expected, float):
        return f"assert abs({call} - {expected!r}) <= {tol!r}"
    if _is_floats(expected):
        return f"assert all(abs(a - b) <= {tol!r} for a, b in zip({call}, {expected!r}))"
    return f"assert {call} == {expected!r}"


def with_message(test: str) -> str:
    """`assert X == Y` -> `assert (_got := X) == Y, f"X returned {_got!r}, expected Y"`.

    Tara's runner reports only the traceback, which for an assert compiled from a string has
    no source text; the message gives the repair prompt the call, expected and actual
    value, as the LCB feedback does. Other statements and asserts are left as they are.
    """
    tree = ast.parse(test)
    for node in tree.body:
        if (isinstance(node, ast.Assert) and node.msg is None and isinstance(node.test, ast.Compare)
                and len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.Eq)):
            left, right = ast.unparse(node.test.left), ast.unparse(node.test.comparators[0])
            node.test.left = ast.NamedExpr(target=ast.Name("_got", ast.Store()), value=node.test.left)
            node.msg = ast.JoinedStr([ast.Constant(f"{left} returned "),
                                      ast.FormattedValue(ast.Name("_got", ast.Load()), ord("r")),
                                      ast.Constant(f", expected {right}")])
    return ast.unparse(ast.fix_missing_locations(tree))


def humanevalplus_task(row: dict) -> tuple[dict, str, str]:
    entry = row["entry_point"]
    inputs, results, atol = suite_data(row["test"])
    visible = []
    for args, expected in zip(inputs, results):
        line = visible_assert(entry, args, expected, atol)
        if len(line) <= VISIBLE_MAX_CHARS:
            visible.append(with_message(line))
        if len(visible) == VISIBLE_K:
            break
    if not visible:
        raise ValueError("no short visible test")
    public = {"task_id": row["task_id"], "prompt": row["prompt"], "entry_point": entry, "visible_tests": visible}
    return public, row["test"] + f"\ncheck({entry})\n", row["prompt"] + row["canonical_solution"]


def mbppplus_task(row: dict) -> tuple[dict, str, str]:
    m = re.search(r"assertion\((\w+)\(\*inp\)", row["test"])
    tests = list(row["test_list"])
    if not m or not tests or not re.search(rf"\b{m.group(1)}\(", tests[0]):
        raise ValueError("entry point not found in the visible tests")
    tests = [with_message(t) for t in tests]
    imports = "\n".join(row["test_imports"] or [])
    if imports:
        tests[0] = imports + "\n" + tests[0]
    public = {"task_id": f"Mbpp/{row['task_id']}", "prompt": row["prompt"], "entry_point": m.group(1),
              "visible_tests": tests}
    return public, row["test"], row["code"]


BUILDERS = {"humanevalplus": humanevalplus_task, "mbppplus": mbppplus_task}


def load_rows(name: str) -> list[dict]:
    from datasets import load_dataset
    spec = DATASETS[name]
    return list(load_dataset(spec["hf"], revision=spec["revision"], split="test"))


def check_reference(public: dict, hidden: str, reference: str, sandbox) -> dict:
    from benchmark import compose_final_tests
    result = sandbox.run(reference, compose_final_tests(public, hidden))
    return {"passed": bool(result.get("passed")), "status": result.get("status"),
            "seconds": round(result.get("seconds") or 0.0, 3)}


def write_task_files(out_dir: Path, name: str, rows: list[dict] | None = None, workers: int = 8) -> dict:
    from repro.adapters.sandboxes import AssertSubprocessSandbox
    spec = DATASETS[name]
    rows = load_rows(name) if rows is None else rows
    sandbox = AssertSubprocessSandbox()
    built, dropped = {}, {}
    for row in rows:
        try:
            public, hidden, reference = BUILDERS[name](row)
        except (ValueError, SyntaxError) as error:
            dropped[str(row["task_id"])] = f"build: {error}"
            continue
        built[public["task_id"]] = (public, hidden, reference)
    # Split before the timed reference check so a slow machine cannot move problems across sides.
    train_ids, eval_ids = paper_split(sorted(built))
    with ThreadPoolExecutor(workers) as pool:
        checks = dict(zip(built, pool.map(lambda t: check_reference(*t, sandbox), built.values())))
    for task_id, check in checks.items():
        if not check["passed"] or check["seconds"] > REFERENCE_MAX_S:
            dropped[task_id] = f"reference: {check}"
            del built[task_id]
    train_ids = [t for t in train_ids if t in built]
    eval_ids = [t for t in eval_ids if t in built]
    train = set(train_ids)
    source = f"{spec['hf']}@{spec['revision']}"
    public_rows, hidden_rows = [], []
    for task_id in sorted(built):
        public, hidden, _ = built[task_id]
        public_rows.append({**public, "split": "train" if task_id in train else "eval",
                            "benchmark": spec["benchmark"], "source": source})
        hidden_rows.append({"task_id": task_id, "hidden_tests": hidden})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for file, items in ((PUBLIC_FILE, public_rows), (HIDDEN_FILE, hidden_rows)):
        (out_dir / file).write_text("".join(json.dumps(r) + "\n" for r in items))
    seconds = sorted(c["seconds"] for t, c in checks.items() if t in built)
    manifest = {
        "benchmark": spec["benchmark"], "source": source, "license": "apache-2.0 (Hugging Face dataset card)",
        "train_task_ids": sorted(train_ids), "eval_task_ids": sorted(eval_ids),
        "public_sha256": sha256_file(out_dir / PUBLIC_FILE), "hidden_sha256": sha256_file(out_dir / HIDDEN_FILE),
        "visible_rule": (f"first {VISIBLE_K} EvalPlus inputs (original HumanEval inputs) with asserts of at most "
                         f"{VISIBLE_MAX_CHARS} chars" if name == "humanevalplus" else "original MBPP test_list asserts")
                        + "; each `assert X == Y` carries the message 'X returned <actual>, expected Y' (with_message)",
        "hidden_rule": "full EvalPlus suite; final label = visible AND hidden (Tara's compose_final_tests)",
        "reference_check": {"runner": "AssertSubprocessSandbox (10 s)", "max_seconds": REFERENCE_MAX_S,
                            "median_seconds": seconds[len(seconds) // 2] if seconds else None,
                            "max_seen_seconds": seconds[-1] if seconds else None},
        "dropped": dropped,
        "split_rule": "repro.baselines.heuristics.paper_split over the ids that build (sorted, random.Random(42)"
                      ".shuffle, first 75% train), then reference-check drops removed from their side",
        "contamination": "HumanEval (2021) and MBPP (2021) predate Qwen2.5-Coder; EvalPlus inputs are public since 2023. "
                         "Treat results as a setting where repair has room to work, not a clean benchmark.",
        "max_hidden_chars": max((len(r["hidden_tests"]) for r in hidden_rows), default=0),
    }
    (out_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest

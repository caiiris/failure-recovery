"""HumanEvalComm task files (repro/adapters/humanevalcomm_tasks.py) on synthetic rows, no download."""
import json

from repro.adapters import evalplus_tasks as ep
from repro.adapters import humanevalcomm_tasks as hc
from repro.adapters.run import load_task_files
from repro.adapters.sandboxes import AssertSubprocessSandbox
from repro.tests.test_evalplus_tasks import he_row

ORIGINAL = "def double(x):\n    \"\"\"Double x.\"\"\"\n"


def hec_row(i, **variants):
    return {"name": f"HumanEval/{i}", "prompt": ORIGINAL, "entry_point": "double",
            "prompt1a": "def candidate(x):\n    \"\"\"Multiply x.\"\"\"\n",
            "prompt1c": "def double(x):\n    \"\"\"Triple x.\n    >>> double(1)\n    3\n    \"\"\"\n",
            "prompt1p": "def candidate(...):\n    \"\"\"Change x.\"\"\"\n", **variants}


def write_hec(tmp_path, rows):
    bench = tmp_path / "hec" / "Benchmark"
    bench.mkdir(parents=True)
    (bench / "HumanEvalComm.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return tmp_path / "hec"


def test_variant_renames_tests_to_the_variant_function_and_hint_is_original():
    base = ep.humanevalplus_task(he_row(0))
    public, hidden, reference = hc.variant_task(hec_row(0), base, "1a")
    assert public["task_id"] == "HumanEval/0#1a" and public["entry_point"] == "candidate"
    assert "double" not in json.dumps(public["visible_tests"]) and "double" not in public["prompt"]
    assert hidden.endswith("check(candidate)\n") and reference.endswith("candidate = double\n")
    assert ORIGINAL.strip() in public["human_hint"] and public["human_hint"].endswith(hc.RENAMED.format(name="candidate"))
    sandbox = AssertSubprocessSandbox()
    from benchmark import compose_final_tests
    assert sandbox.run(reference, compose_final_tests(public, hidden))["passed"]
    kept, _, _ = hc.variant_task(hec_row(0), base, "1c")
    assert kept["entry_point"] == "double" and kept["visible_tests"] == base[0]["visible_tests"]
    assert kept["human_hint"].endswith(ORIGINAL.strip())


def test_split_is_by_problem_and_matches_humanevalplus(tmp_path):
    rows = [he_row(i) for i in range(8)] + [he_row(8, solution="    return x\n")]
    hec_dir = write_hec(tmp_path, [hec_row(i, prompt2ac="def candidate(x):\n    \"\"\"Do it.\"\"\"\n") if i == 2
                                   else hec_row(i) for i in range(9)])
    plus = ep.write_task_files(tmp_path / "plus", "humanevalplus", rows=rows, workers=4)
    m = hc.write_task_files(tmp_path / "hec_tasks", hec_dir=hec_dir, plus_rows=rows, workers=4)
    assert m["train_problem_ids"] == plus["train_task_ids"] and m["eval_problem_ids"] == plus["eval_task_ids"]
    assert all(hc.problem_id(t) in m["train_problem_ids"] for t in m["train_task_ids"])
    assert all(hc.problem_id(t) in m["eval_problem_ids"] for t in m["eval_task_ids"])
    assert "HumanEval/8" in m["dropped"] and not any(t.startswith("HumanEval/8#") for t in m["train_task_ids"])
    assert m["tasks_per_category"]["2ac"] == {"train": int("HumanEval/2" in m["train_problem_ids"]),
                                              "eval": int("HumanEval/2" in m["eval_problem_ids"])}
    kind, tasks, split, _, _, _ = load_task_files(tmp_path / "hec_tasks")
    assert kind == "assert" and len(tasks) == 8 * 4 + 1
    assert all(t["human_hint"] and "return" not in t["human_hint"] for t in tasks)

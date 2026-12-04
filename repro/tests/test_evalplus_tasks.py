"""EvalPlus task files (repro/adapters/evalplus_tasks.py) on small synthetic rows, no download."""
import json

from repro.adapters import evalplus_tasks as ep
from repro.adapters.run import load_task_files
from repro.adapters.sandboxes import AssertSubprocessSandbox

HELPER = "def assertion(out, exp, atol):\n    assert out == exp if not atol else abs(out - exp) <= atol\n"


def he_row(i, solution="    return x * 2\n", inputs=((1,), (2,), (3,), (40,)), atol=0):
    results = [2 * a[0] for a in inputs]
    test = (HELPER + "def check(candidate):\n"
            f"    inputs = {[list(a) for a in inputs]!r}\n    results = {results!r}\n"
            "    for i, (inp, exp) in enumerate(zip(inputs, results)):\n"
            f"        assertion(candidate(*inp), exp, {atol})\n")
    return {"task_id": f"HumanEval/{i}", "prompt": "def double(x):\n    \"\"\"Double x.\"\"\"\n",
            "canonical_solution": solution, "entry_point": "double", "test": test}


def mbpp_row(i, code="def double(x):\n    return x * 2\n", imports=()):
    test = (HELPER + "inputs = [[1], [5], [inf]]\nresults = [2, 10, inf]\nfrom math import inf\n"
            "for i, (inp, exp) in enumerate(zip(inputs, results)):\n    assertion(double(*inp), exp, 0)\n")
    test = "from math import inf\n" + test
    return {"task_id": i, "prompt": "Write a function to double a number.", "code": code,
            "test_imports": list(imports), "test_list": ["assert double(1) == 2", "assert double(3) == 6"],
            "test": test}


def test_suite_data_reads_literals_and_atol():
    inputs, results, atol = ep.suite_data(he_row(0, atol=1e-6)["test"])
    assert inputs == [[1], [2], [3], [40]] and results == [2, 4, 6, 80] and atol == 1e-6
    inputs, results, _ = ep.suite_data(mbpp_row(1)["test"])
    assert results[-1] == float("inf")


def test_visible_asserts_are_plain_and_handle_floats():
    assert ep.visible_assert("f", [1, "a"], [2], 0) == "assert f(1, 'a') == [2]"
    assert ep.visible_assert("f", [1.5], 3.0, 0) == "assert abs(f(1.5) - 3.0) <= 1e-06"
    assert ep.visible_assert("f", [1], [0.5, 1.5], 1e-3).startswith("assert all(abs(a - b) <= 0.001")


def test_humanevalplus_visible_is_first_k_and_hidden_calls_check():
    public, hidden, reference = ep.humanevalplus_task(he_row(0))
    assert public["visible_tests"] == [ep.with_message(f"assert double({a}) == {2 * a}") for a in (1, 2, 3)]
    assert hidden.endswith("\ncheck(double)\n") and reference.endswith("return x * 2\n")
    assert "canonical" not in json.dumps(public) and "return x * 2" not in json.dumps(public)


def test_mbppplus_uses_original_asserts_and_prepends_imports():
    public, hidden, _ = ep.mbppplus_task(mbpp_row(7, imports=("import math",)))
    assert public["task_id"] == "Mbpp/7" and public["entry_point"] == "double"
    assert public["visible_tests"] == ["import math\n" + ep.with_message("assert double(1) == 2"),
                                       ep.with_message("assert double(3) == 6")]


def test_with_message_reports_call_actual_and_expected():
    line = ep.with_message("assert set(f((1, 2))) == set((2,))")
    assert line == "assert (_got := set(f((1, 2)))) == set((2,)), f'set(f((1, 2))) returned {_got!r}, expected set((2,))'"
    assert ep.with_message("x = 1\nassert f(1)") == "x = 1\nassert f(1)"
    result = AssertSubprocessSandbox().run("def double(x):\n    return x\n", ep.with_message("assert double(3) == 6"))
    assert not result["passed"] and "AssertionError: double(3) returned 3, expected 6" in result["feedback"]
    assert AssertSubprocessSandbox().run("def double(x):\n    return 2 * x\n",
                                         ep.with_message("assert double(3) == 6"))["passed"]


def test_write_task_files_drops_bad_references_and_loads_as_assert_kind(tmp_path):
    rows = [he_row(i) for i in range(8)] + [he_row(8, solution="    return x\n")]
    m = ep.write_task_files(tmp_path, "humanevalplus", rows=rows, workers=4)
    assert list(m["dropped"]) == ["HumanEval/8"] and m["dropped"]["HumanEval/8"].startswith("reference:")
    assert len(m["train_task_ids"]) == 6 and len(m["eval_task_ids"]) == 2
    from repro.baselines.heuristics import paper_split
    train_all, _ = paper_split([r["task_id"] for r in rows])
    assert m["train_task_ids"] == [t for t in train_all if t != "HumanEval/8"]  # split does not depend on drops
    kind, tasks, split, tests, public, hidden = load_task_files(tmp_path)
    assert kind == "assert" and tests is None and len(tasks) == 8
    from benchmark import grade_available_tests, load_hidden_tests
    withheld = load_hidden_tests(hidden)
    sandbox = AssertSubprocessSandbox()
    # visible tests pass for a solution that is right only on the first inputs; hidden tests catch it
    near_miss = "def double(x):\n    return x * 2 if x < 10 else x\n"
    graded = grade_available_tests(tasks[0], near_miss, withheld[tasks[0]["task_id"]], sandbox)
    assert graded["visible_result"]["passed"] and not graded["passed"]

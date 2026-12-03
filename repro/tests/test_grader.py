"""The shared grader (D5, repro/lcb/grader.py): the paper's runner with arguments via file."""
import ast
import inspect
import json

import pytest

from repro.lcb import grader as G
from repro.paper_code import lcb_harness as P

STARTER = "class Solution:\n    def total(self, nums: List[int], k: int) -> int:\n        "
CODE = "from typing import List\nclass Solution:\n    def total(self, nums, k):\n        return sum(nums) + k\n"


def canonical(fn) -> str:
    """Source without docstrings, comments or formatting."""
    tree = ast.parse(inspect.getsource(fn).lstrip())
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
            node.body = body[1:]
    return ast.unparse(tree)


def test_only_the_argument_passing_differs_from_the_paper():
    paper = canonical(P.run_solution_functional)
    expected = (paper
                .replace("json.loads(sys.argv[1])", "json.load(open(sys.argv[1]))")
                .replace("    try:\n        proc = subprocess.run([TEST_PYTHON, script, json.dumps(args)]",
                         "    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:\n"
                         "        json.dump(args, f)\n        args_path = f.name\n"
                         "    try:\n        proc = subprocess.run([TEST_PYTHON, script, args_path]")
                .replace("        os.unlink(script)", "        os.unlink(script)\n        os.unlink(args_path)"))
    assert expected != paper
    assert canonical(G.run_solution_functional) == expected
    assert canonical(G.check_tests) == canonical(P.check_tests)


def test_same_result_as_paper_on_small_inputs():
    for nums, k, out in [([1, 2, 3], 4, 10), ([], 0, 0), ([5], 1, 7)]:
        test = {"input": f"{json.dumps(nums)}\n{k}", "output": str(out)}
        for fn in (G.run_solution_functional, P.run_solution_functional):
            assert fn(CODE, test["input"], test["output"], STARTER) == (sum(nums) + k == out)


def test_large_input_passes_on_every_os():
    nums = list(range(300_000))  # ~2 MB of JSON: over the Linux and macOS argv limits
    test = {"input": f"{json.dumps(nums)}\n1", "output": str(sum(nums) + 1), "testtype": "functional"}
    assert G.check_tests(CODE, [test], STARTER) == (1, 1)
    assert P.check_tests(CODE, [test], STARTER) == (0, 1)


@pytest.mark.parametrize("module", ["repro.lcb.generate", "repro.adapters.sandboxes"])
def test_callers_use_the_shared_grader(module):
    import importlib
    m = importlib.import_module(module)
    assert not {"check_tests", "run_solution_functional"} & _paper_imports(m)
    assert getattr(m, "check_tests", G.check_tests) is G.check_tests
    assert getattr(m, "run_solution_functional", G.run_solution_functional) is G.run_solution_functional


def _paper_imports(m) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(inspect.getsource(m))):
        if isinstance(node, ast.ImportFrom) and node.module == "repro.paper_code.lcb_harness":
            names |= {a.name for a in node.names}
    return names

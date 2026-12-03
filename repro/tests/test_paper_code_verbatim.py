import inspect
import sys
from pathlib import Path

import pytest

from repro.paper_code import lcb_harness as ours

PAPER = (Path(__file__).resolve().parents[2]
         / "external/bayesian_control_for_coding_agents/experiments/orchestration_hypothesis_testing")
sys.path.insert(0, str(PAPER))
if not PAPER.exists():
    pytest.skip("paper repo not cloned into external/ (see repro/README.md)", allow_module_level=True)

from _common import critics, extract  # noqa: E402
from calibration import lcb  # noqa: E402

FUNCTIONS = [
    (lcb, "load_lcb"), (lcb, "decode_private_tests"), (lcb, "run_solution_stdin"),
    (lcb, "_parse_lcb_test_input"), (lcb, "_parse_lcb_test_output"),
    (lcb, "run_solution_functional"), (lcb, "check_tests"), (lcb, "build_prompt"),
    (extract, "extract_code"), (critics, "critic_L0_syntax"),
]
CONSTANTS = ["CACHED_LCB", "TEST_PYTHON", "TIMEOUT_S", "MAX_PRIVATE_TESTS"]


@pytest.mark.parametrize("module, name", FUNCTIONS, ids=[n for _, n in FUNCTIONS])
def test_function_source_identical(module, name):
    assert inspect.getsource(getattr(ours, name)) == inspect.getsource(getattr(module, name))


@pytest.mark.parametrize("name", CONSTANTS)
def test_constant_identical(name):
    assert getattr(ours, name) == getattr(lcb, name)
    line = next(l for l in Path(lcb.__file__).read_text().splitlines() if l.startswith(f"{name} ="))
    assert line in Path(ours.__file__).read_text().splitlines()

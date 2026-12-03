"""The shared LCB test runner (deviation D5). Everyone grades with this: baseline
generation and regrades (`repro/lcb/generate.py`) and the recovery adapter
(`repro/adapters/sandboxes.py`).

Same as the paper's `run_solution_functional` / `check_tests`
(`repro/paper_code/lcb_harness.py`) except one line: the test's arguments reach the
driver through a temp JSON file, not as one command-line argument. With argv, Linux
rejects any argument over 128 KB and macOS over ~1 MB, and the error counts as a
failed test, so grades depended on the machine (F1: prior 0.24 on Linux, 0.36 on
macOS, 0.488 here; paper 0.484). Driver, comparison, 5 s timeout and stdin tests are
the paper's. `repro/tests/test_grader.py` checks that the source differs from the
paper's only in those lines.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile

from repro.paper_code.lcb_harness import (
    TEST_PYTHON, TIMEOUT_S, _parse_lcb_test_input, _parse_lcb_test_output, run_solution_stdin,
)

GRADER = "lcb_args_file_v1"


def run_solution_functional(code: str, input_str: str, expected_output: str,
                            starter_code: str) -> bool:
    if not code or not starter_code:
        return False
    m = re.search(r"def\s+(\w+)\s*\(\s*self", starter_code)
    if not m:
        return False
    method_name = m.group(1)
    try:
        args = _parse_lcb_test_input(input_str)
        expected = _parse_lcb_test_output(expected_output)
    except Exception:
        return False
    driver = f"""
import sys, json
{code}

try:
    sol = Solution()
    args = json.load(open(sys.argv[1]))
    result = sol.{method_name}(*args)
    print(json.dumps(result))
except Exception as e:
    print(f"ERROR: {{e}}", file=sys.stderr)
    sys.exit(1)
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(driver)
        script = f.name
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(args, f)
        args_path = f.name
    try:
        proc = subprocess.run([TEST_PYTHON, script, args_path], capture_output=True, text=True,
                              timeout=TIMEOUT_S)
        if proc.returncode != 0:
            return False
        try:
            actual = json.loads(proc.stdout.strip())
        except json.JSONDecodeError:
            actual = proc.stdout.strip()
        return actual == expected
    except (subprocess.TimeoutExpired, Exception):
        return False
    finally:
        os.unlink(script)
        os.unlink(args_path)


def check_tests(code: str, tests: list[dict], starter_code: str = "") -> tuple[int, int]:
    if not tests:
        return 0, 0
    n_pass = 0
    for t in tests:
        testtype = t.get("testtype", "stdin")
        if testtype == "functional" and starter_code.strip():
            ok = run_solution_functional(code, t.get("input", ""),
                                         t.get("output", ""), starter_code)
        else:
            stdin = t.get("input", "")
            expected = t.get("output", "").strip()
            ok, out = run_solution_stdin(code, stdin)
            ok = ok and out.strip() == expected
        if ok:
            n_pass += 1
    return n_pass, len(tests)

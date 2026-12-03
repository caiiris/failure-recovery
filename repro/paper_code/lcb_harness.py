"""Verbatim copies of the paper repo functions used by our LiveCodeBench pipeline.

Source: github.com/rvz16/bayesian_control_for_coding_agents @ 2a3de1d
  experiments/orchestration_hypothesis_testing/calibration/lcb.py
    CACHED_LCB, load_lcb, decode_private_tests, TEST_PYTHON, TIMEOUT_S,
    MAX_PRIVATE_TESTS, run_solution_stdin, _parse_lcb_test_input,
    _parse_lcb_test_output, run_solution_functional, check_tests, build_prompt
  experiments/orchestration_hypothesis_testing/_common/extract.py
    extract_code
  experiments/orchestration_hypothesis_testing/_common/critics.py
    critic_L0_syntax

License: MIT, copyright the paper authors; see repro/paper_code/LICENSE.

Function and constant definitions are copied unchanged; only the imports below
were written here. Do not edit: repro/tests/test_paper_code_verbatim.py checks
every definition against the original.
"""
from __future__ import annotations

import ast
import base64
import json
import logging
import os
import pickle
import re
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

log = logging.getLogger("lcb_cal")

CACHED_LCB = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))) / "hub/datasets--livecodebench--code_generation_lite/snapshots/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test.jsonl"


def load_lcb(difficulty: str = "hard", platform: str = "leetcode",
             lcb_version: str = "v1") -> list[dict]:
    """Load LiveCodeBench code-generation problems.

    lcb_version:
      "v1"  → only the original test.jsonl (400 problems, May 2023 - Mar 2024)
      "all" → union of test.jsonl + test2.jsonl + ... + test6.jsonl
              (1055 problems through v6). Each testN.jsonl is the *delta*
              for that release, so the union is cumulative.

    Prefers the locally-cached HF snapshot to avoid the broken Xet
    downloader. Falls back to hf_hub_download if cache is missing.
    """
    if lcb_version == "v1":
        files = ["test.jsonl"]
    elif lcb_version == "all":
        files = ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl",
                 "test5.jsonl", "test6.jsonl"]
    else:
        raise ValueError(f"unknown lcb_version: {lcb_version!r}")

    raw = []
    seen_ids = set()
    for fname in files:
        cached_path = CACHED_LCB.parent / fname
        if cached_path.exists():
            path = cached_path
            log.info("using cached LCB %s", path)
        else:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(
                "livecodebench/code_generation_lite",
                fname,
                repo_type="dataset",
            )
            log.info("downloaded LCB %s", path)
        n_in_file = 0
        for line in open(path):
            r = json.loads(line)
            if r["question_id"] in seen_ids:
                continue
            seen_ids.add(r["question_id"])
            raw.append(r)
            n_in_file += 1
        log.info("  +%d new problems from %s (cumulative pool: %d)",
                 n_in_file, fname, len(raw))

    out = []
    for r in raw:
        if difficulty != "all" and r.get("difficulty") != difficulty:
            continue
        if platform != "all" and r.get("platform") != platform:
            continue
        out.append(r)
    log.info("loaded %d LCB problems (%s/%s) of %d total", len(out), platform, difficulty, len(raw))
    return out


def decode_private_tests(encoded: str) -> list[dict]:
    """LCB encodes private_test_cases as zlib-compressed pickled JSON."""
    if not encoded:
        return []
    try:
        decoded = json.loads(pickle.loads(zlib.decompress(base64.b64decode(encoded.encode("utf-8")))))
        return decoded
    except Exception as e:
        log.warning("decode_private_tests failed: %s", e)
        return []


TEST_PYTHON = sys.executable
TIMEOUT_S = 5
MAX_PRIVATE_TESTS = 12


def run_solution_stdin(code: str, stdin: str) -> tuple[bool, str]:
    """Run code as standalone script with stdin input. Returns (passed, output)."""
    if not code:
        return False, ""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(code)
        script = f.name
    try:
        proc = subprocess.run(
            [TEST_PYTHON, script], input=stdin, capture_output=True, text=True, timeout=TIMEOUT_S,
        )
        return proc.returncode == 0, proc.stdout
    except subprocess.TimeoutExpired:
        return False, ""
    except Exception:
        return False, ""
    finally:
        os.unlink(script)


def _parse_lcb_test_input(input_str: str) -> list:
    """Parse LCB functional test inputs.

    LCB encodes args as one-per-line, each value JSON-encoded:
      "1"        -> str "1"
      "12"       -> str "12"
      1          -> int 1
      [1,2,3]    -> list [1,2,3]
    Returns the args as Python objects.
    """
    args = []
    for line in input_str.split("\n"):
        line = line.strip()
        if not line:
            continue
        try:
            args.append(json.loads(line))
        except json.JSONDecodeError:
            args.append(line)  # fall back to raw string
    return args


def _parse_lcb_test_output(output_str: str):
    """Parse expected output. JSON-decoded if possible."""
    s = output_str.strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return s


def run_solution_functional(code: str, input_str: str, expected_output: str,
                             starter_code: str) -> bool:
    """Run a functional LeetCode-style test.

    Wraps the model's `class Solution` with a runner that calls the method
    declared in `starter_code` with parsed args, and compares the return
    value to the expected output (JSON-decoded).
    """
    if not code or not starter_code:
        return False
    # Extract method name from starter_code: `def <name>(self, ...)`
    m = re.search(r"def\s+(\w+)\s*\(\s*self", starter_code)
    if not m:
        return False
    method_name = m.group(1)
    try:
        args = _parse_lcb_test_input(input_str)
        expected = _parse_lcb_test_output(expected_output)
    except Exception:
        return False

    # Build a small driver script that imports the model code, calls the method, prints JSON.
    driver = f"""
import sys, json
{code}

try:
    sol = Solution()
    args = json.loads(sys.argv[1])
    result = sol.{method_name}(*args)
    print(json.dumps(result))
except Exception as e:
    print(f"ERROR: {{e}}", file=sys.stderr)
    sys.exit(1)
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(driver)
        script = f.name
    try:
        proc = subprocess.run(
            [TEST_PYTHON, script, json.dumps(args)],
            capture_output=True, text=True, timeout=TIMEOUT_S,
        )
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


def check_tests(code: str, tests: list[dict], starter_code: str = "") -> tuple[int, int]:
    """Run all tests. Detects functional vs stdin tests automatically.

    Returns (n_passed, n_total). For functional tests, requires `starter_code`
    to extract the method name.
    """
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


def build_prompt(problem: dict) -> str:
    title = problem.get("question_title", "")
    statement = problem.get("question_content", "")
    starter = problem.get("starter_code", "") or ""
    if starter.strip():
        # Functional (LeetCode-style) — model fills in the method
        return (
            f"# Problem: {title}\n\n"
            f"{statement}\n\n"
            f"Starter code (you MUST complete this exact class and method signature):\n"
            f"```python\n{starter}\n```\n\n"
            "Output ONLY a complete `class Solution:` definition in a single "
            "```python``` code block. The class must contain the method exactly "
            "as declared in the starter code. Do NOT add a `__main__` block or "
            "stdin parsing — your code will be imported and the method called "
            "directly with parsed arguments."
        )
    # Stdin-based (atcoder, codeforces) — model writes a script
    return (
        f"# Problem: {title}\n\n"
        f"{statement}\n\n"
        "Write a complete Python solution that reads input from stdin and "
        "writes results to stdout. Output ONLY the code in a single ```python``` "
        "code block."
    )


def extract_code(response: str) -> str:
    """Pull the first Python code block out of a model response.

    Tries fenced ```python ... ``` (or unlabeled ``` ... ```) blocks
    first; falls back to the stripped raw response if no fence is found.
    """
    if not response:
        return ""
    m = re.search(r"```(?:python)?\s*\n([\s\S]+?)```", response)
    if m:
        return m.group(1).strip()
    return response.strip()


def critic_L0_syntax(code: str) -> bool:
    """L0: parses cleanly under ast.parse(). Essentially free."""
    if not code.strip():
        return False
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False

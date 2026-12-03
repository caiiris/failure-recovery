"""LCB test runners with the interface Tara's pipeline calls: run(code, tests), preflight().

`tests` is newline-joined lcb_test(...) references (see lcb_tasks.py). Both runners
prepend LiveCodeBench's import header (D3) unless harness="repo", and both run each
test in its own process with the paper's 5 s limit.

LCBHarnessSandbox: the shared grader (repro/lcb/grader.py, D5: the paper's
  run_solution_functional with arguments via file), so pass/fail equals the
  baseline's L2_public_tests (public tests) and Y (hidden tests). Plain subprocess,
  no isolation beyond the host it runs on (on Modal: the gVisor container).
LCBDockerSandbox: each test as an assert script in Tara's restricted Docker runner.
  Needs a Docker daemon, so it cannot run inside Modal.
AssertSubprocessSandbox: for Tara's own datasets, whose tests are assert lines.

Results carry a `feedback` text for repair prompts: the first failing public test's
input, expected output and actual output or error. Hidden tests get counts only.
"""
from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import tempfile
import time

from repro.adapters import SRC  # noqa: F401  (puts src/ on sys.path)
from repro.adapters.lcb_tasks import LCBTests
from repro.lcb.generate import LCB_PRELUDE
from repro.lcb.grader import GRADER, run_solution_functional
from repro.paper_code.lcb_harness import TEST_PYTHON, TIMEOUT_S, _parse_lcb_test_input, _parse_lcb_test_output

CLIP = 400

DIAGNOSTIC_DRIVER = """
import sys, json, traceback
{code}

try:
    print(json.dumps(Solution().{method}(*json.load(open(sys.argv[1])))))
except Exception:
    traceback.print_exc(limit=2)
    sys.exit(1)
"""

ASSERT_TEST = """import json as _json
_args = _json.loads({args!r})
_expected = _json.loads({expected!r})
_actual = _json.loads(_json.dumps(Solution().{method}(*_args)))
assert _actual == _expected, "returned " + _json.dumps(_actual)[:{clip}]
"""


def clip(text: str, n: int = CLIP) -> str:
    text = text.strip()
    return text if len(text) <= n else text[:n] + f" ... [{len(text) - n} more chars]"


def failure_feedback(n_passed: int, n_total: int, test: dict, outcome: str) -> str:
    return (f"Passed {n_passed}/{n_total} public tests. First failing test:\n"
            f"input:\n{clip(test['input'])}\nexpected: {clip(test['output'])}\n{outcome}")


class _LCBSandbox:
    backend = ""

    def __init__(self, tests: LCBTests, harness: str = "lcb_prelude"):
        if harness not in ("lcb_prelude", "repo"):
            raise ValueError(f"unknown harness {harness!r}")
        self.tests = tests
        self.harness = harness

    def prepare(self, code: str) -> str:
        return (LCB_PRELUDE + code) if (code and self.harness == "lcb_prelude") else code

    def metadata(self) -> dict:
        return {"backend": self.backend, "harness": self.harness, "per_test_timeout_s": TIMEOUT_S,
                "lcb_tests_sha256": self.tests.fingerprint()}

    def run(self, code: str, tests: str) -> dict:
        from docker_sandbox import SandboxError
        try:
            cases = [self.tests.resolve(line) for line in tests.split("\n") if line.strip()]
        except KeyError as error:
            raise SandboxError(f"Unresolvable LCB test reference: {error}", "invalid_tests") from None
        if not cases:
            raise SandboxError("No LCB tests to run.", "invalid_tests")
        public = all(kind == "public" for _, kind, _, _, _ in cases)
        start = time.monotonic()
        n_passed, first_failure, statuses = 0, None, []
        for _, _, _, test, starter in cases:
            ok, status, outcome = self.run_one(code, test, starter, want_detail=public and first_failure is None)
            statuses.append(status)
            n_passed += ok
            if not ok and first_failure is None:
                first_failure = (test, outcome)
        passed = n_passed == len(cases)
        if passed:
            feedback = f"Passed {n_passed}/{len(cases)} tests."
        elif public:
            feedback = failure_feedback(n_passed, len(cases), *first_failure)
        else:
            feedback = f"Passed {n_passed}/{len(cases)} tests."
        return {"passed": passed, "status": "completed", "feedback": feedback,
                "candidate_error_type": None if passed else "LCBTestFailure",
                "n_passed": n_passed, "n_total": len(cases), "test_statuses": statuses,
                "seconds": time.monotonic() - start}


class LCBHarnessSandbox(_LCBSandbox):
    backend = "lcb_harness"

    def preflight(self) -> dict:
        return {**self.metadata(), "grader": GRADER, "python": platform.python_version()}

    def run_one(self, code, test, starter, want_detail):
        run_code = self.prepare(code)
        ok = run_solution_functional(run_code, test.get("input", ""), test.get("output", ""), starter)
        if ok or not want_detail:
            return ok, "completed", ""
        return ok, "completed", self.diagnose(run_code, test, starter)

    @staticmethod
    def diagnose(run_code: str, test: dict, starter: str) -> str:
        """Re-run one failing public test to report what the code returned."""
        method = re.search(r"def\s+(\w+)\s*\(\s*self", starter).group(1)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(DIAGNOSTIC_DRIVER.format(code=run_code, method=method))
            script = f.name
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(_parse_lcb_test_input(test["input"]), f)
            args_path = f.name
        try:
            proc = subprocess.run([TEST_PYTHON, script, args_path],
                                  capture_output=True, text=True, timeout=TIMEOUT_S)
            if proc.returncode == 0:
                return f"got: {clip(proc.stdout)}"
            err = proc.stderr.replace(script, "solution.py").strip().splitlines()
            return "error:\n" + clip("\n".join(err[-4:]))
        except subprocess.TimeoutExpired:
            return f"got: no result within {TIMEOUT_S} s (time limit)"
        finally:
            os.unlink(script)
            os.unlink(args_path)


class LCBDockerSandbox(_LCBSandbox):
    backend = "lcb_docker"

    def __init__(self, tests: LCBTests, harness: str = "lcb_prelude", image: str = "cs238-python-sandbox:1"):
        super().__init__(tests, harness)
        from docker_sandbox import DockerSandbox
        self.docker = DockerSandbox(image, timeout=TIMEOUT_S)

    def preflight(self) -> dict:
        return {**self.docker.preflight(), **self.metadata()}

    @staticmethod
    def assert_script(test: dict, starter: str) -> str:
        """Same comparison as run_solution_functional: JSON round-trip of the return value."""
        method = re.search(r"def\s+(\w+)\s*\(\s*self", starter).group(1)
        return ASSERT_TEST.format(args=json.dumps(_parse_lcb_test_input(test.get("input", ""))),
                                  expected=json.dumps(_parse_lcb_test_output(test.get("output", ""))),
                                  method=method, clip=CLIP)

    def run_one(self, code, test, starter, want_detail):
        if not code or not starter:
            return False, "completed", "error: empty code"
        result = self.docker.run(self.prepare(code), self.assert_script(test, starter))
        if result["passed"]:
            return True, result["status"], ""
        if result["status"] != "completed":
            return False, result["status"], f"got: {result['feedback']}"
        lines = [l for l in result["feedback"].strip().splitlines() if l.strip()]
        return False, "completed", "error:\n" + clip("\n".join(lines[-3:]))


class AssertSubprocessSandbox:
    """Tara's datasets (assert-line tests) without Docker: her in-container runner script,
    run as a plain subprocess with her default 10 s limit. Same result format as
    DockerSandbox, but none of its isolation or memory/CPU/process limits."""

    def __init__(self, timeout: float = 10):
        self.timeout = timeout

    def preflight(self) -> dict:
        from docker_sandbox import RUNNER_PROTOCOL
        return {"backend": "assert_subprocess", "runner_protocol": RUNNER_PROTOCOL,
                "timeout_s": self.timeout, "python": platform.python_version()}

    def run(self, code: str, tests: str) -> dict:
        from docker_sandbox import CONTAINER_RUNNER, RUNNER_READY, SandboxError
        start = time.monotonic()
        try:
            proc = subprocess.run([TEST_PYTHON, "-c", CONTAINER_RUNNER], input=json.dumps({"code": code, "tests": tests}),
                                  capture_output=True, text=True, timeout=self.timeout)
        except subprocess.TimeoutExpired:
            return {"passed": False, "status": "timeout", "feedback": "Candidate exceeded wall time limit.",
                    "seconds": time.monotonic() - start}
        lines = proc.stdout.splitlines()
        if not lines or lines[0] + "\n" != RUNNER_READY.decode():
            raise SandboxError("Runner did not start; no score recorded.", "runner_start_failed")
        try:
            result = json.loads(lines[-1])
        except (ValueError, IndexError):
            if proc.returncode != 0:
                return {"passed": False, "status": "completed", "candidate_error_type": "ProcessExit",
                        "feedback": f"Candidate exited the process (code {proc.returncode}).",
                        "seconds": time.monotonic() - start}
            raise SandboxError("Runner output is missing or malformed; no score recorded.", "invalid_output") from None
        if result.get("infrastructure_error"):
            raise SandboxError("The grading program is invalid; no score recorded.", "invalid_tests")
        return {**result, "status": "completed", "seconds": time.monotonic() - start}


def make_sandbox(kind: str, backend: str, tests: LCBTests | None = None, harness: str = "lcb_prelude",
                 image: str = "cs238-python-sandbox:1"):
    """kind: "lcb" (our task files) or "assert" (Tara's MBPP / HumanEval / fixtures)."""
    if kind == "lcb":
        if backend == "harness":
            return LCBHarnessSandbox(tests, harness)
        if backend == "docker":
            return LCBDockerSandbox(tests, harness, image)
    elif kind == "assert":
        if backend == "harness":
            return AssertSubprocessSandbox()
        if backend == "docker":
            from docker_sandbox import DockerSandbox
            return DockerSandbox(image)
    raise ValueError(f"unknown dataset kind / backend {kind!r} / {backend!r}")

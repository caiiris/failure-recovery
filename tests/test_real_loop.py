import json
import os
from pathlib import Path
import sys
import tempfile
import io
import subprocess
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from docker_sandbox import DockerSandbox, SandboxError, RUNNER_READY
from real_policies import Priors, Controller, initial_belief, test_belief
from run_real import run_trajectory, grade_submission


PROBLEM = {"task_id": "mock/0", "split": "smoke", "prompt": "Write f(x)",
           "entry_point": "f", "visible_tests": ["assert f(1) == 2"]}


class FakeAgent:
    """Returns inert strings. Tests never execute these strings on the host."""
    def __init__(self):
        self.calls = []

    def generate_solution(self, problem, seed=None):
        self.calls.append(problem)
        return {"code": "original_mock_code", "usage": {"total_tokens": 10},
                "model": "MOCK_NOT_QWEN", "messages": [{"content": problem["prompt"]}]}

    def repair_solution(self, problem, code, visible_feedback, seed=None):
        self.calls.append({"problem": problem, "feedback": visible_feedback})
        return {"code": "repaired_mock_code", "usage": {"total_tokens": 8},
                "model": "MOCK_NOT_QWEN", "messages": [{"content": str(visible_feedback)}]}


class FakeSandbox:
    def __init__(self):
        self.calls = []

    def run(self, code, tests):
        self.calls.append((code, tests))
        return {"passed": code == "repaired_mock_code", "feedback": "mock visible feedback",
                "status": "completed", "seconds": 0.01}


class RealLoopTests(unittest.TestCase):
    def test_repair_and_offline_grading_never_leak_hidden_tests(self):
        agent, sandbox = FakeAgent(), FakeSandbox()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "trace"
            trace = run_trajectory(PROBLEM, agent, sandbox, "fixed_retry", Priors(), 7, 1, output)
            self.assertEqual([e["action"] for e in trace["events"]],
                             ["generate", "test", "debug", "test", "submit"])
            self.assertEqual(len(trace["versions"]), 2)
            self.assertEqual(trace["actions"], 3)
            hidden = "HIDDEN_SENTINEL_MUST_NEVER_REACH_AGENT"
            grading = grade_submission(trace, hidden, sandbox, output)
            self.assertTrue(grading["recovered"])
            self.assertNotIn(hidden, json.dumps(agent.calls))
            self.assertNotIn(hidden, (output / "trajectory.json").read_text())
            self.assertEqual(sum(hidden in tests for _, tests in sandbox.calls), 2)

    def test_zero_budget_submits_without_testing_or_repairing(self):
        with tempfile.TemporaryDirectory() as directory:
            sandbox = FakeSandbox()
            trace = run_trajectory(PROBLEM, FakeAgent(), sandbox, "fixed_retry", Priors(),
                                   0, 1, Path(directory) / "trace")
            self.assertEqual(trace["actions"], 0)
            self.assertEqual(sandbox.calls, [])

    def test_partial_trace_survives_provider_failure(self):
        agent = FakeAgent()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "trace"
            with patch.object(agent, "repair_solution", side_effect=RuntimeError("provider unavailable")):
                with self.assertRaises(RuntimeError):
                    run_trajectory(PROBLEM, agent, FakeSandbox(), "fixed_retry", Priors(), 7, 1, output)
            trace = json.loads((output / "trajectory.json").read_text())
            self.assertEqual(trace["status"], "error")
            self.assertEqual(len(trace["versions"]), 1)

    def test_test_evidence_is_not_requested_twice_on_same_version(self):
        controller = Controller("pomdp", Priors())
        self.assertNotIn("test", controller.actions(7, True, True, False, False))
        posterior = test_belief(initial_belief(Priors()), False, Priors())
        self.assertAlmostEqual(posterior[1] + posterior[3], 0)

    def test_simulated_hint_uses_public_material_only(self):
        problem = {**PROBLEM, "human_hint": "Useful public advice", "distractor_hint": "Distractor"}
        actions = iter(["ask", "test", "debug", "submit"])
        with tempfile.TemporaryDirectory() as directory:
            agent = FakeAgent()
            with patch.object(Controller, "choose", side_effect=lambda *args: next(actions)):
                trace = run_trajectory(problem, agent, FakeSandbox(), "pomdp", Priors(),
                                       7, 1, Path(directory) / "trace")
            self.assertEqual(trace["events"][1]["observation"]["hint"], "Useful public advice")
            self.assertIn("Useful public advice", json.dumps(agent.calls))

    def test_shared_start_is_used_without_another_generation(self):
        agent = FakeAgent()
        initial = agent.generate_solution(PROBLEM)
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(agent, "generate_solution", side_effect=AssertionError("duplicate generation")):
                trace = run_trajectory(PROBLEM, agent, FakeSandbox(), "fixed_retry", Priors(),
                                       0, 1, Path(directory) / "trace", initial, "shared.json")
            self.assertEqual(trace["initial_source"], "shared.json")

    def test_all_real_policies_respect_action_cap(self):
        for policy in ("fixed_retry", "fixed_escalation", "fixed_rollback", "one_step_voi", "pomdp"):
            with self.subTest(policy=policy), tempfile.TemporaryDirectory() as directory:
                trace = run_trajectory(PROBLEM, FakeAgent(), FakeSandbox(), policy, Priors(),
                                       5, 1, Path(directory) / "trace")
                self.assertLessEqual(trace["actions"], 5)

    def test_nan_cost_is_rejected(self):
        with self.assertRaises(ValueError):
            Priors(human_cost=float("nan"))


class DockerSafetyTests(unittest.TestCase):
    def test_no_host_fallback_if_docker_is_missing(self):
        with patch("docker_sandbox.shutil.which", return_value=None):
            with self.assertRaises(SandboxError):
                DockerSandbox().preflight()

    def test_container_restrictions_and_no_host_mounts(self):
        sandbox = DockerSandbox()
        sandbox.image_id = "sha256:mock"
        command = sandbox.command("cs238-test")
        for option in ("--network=none", "--read-only", "--cap-drop=ALL", "--memory=256m",
                       "--memory-swap=256m", "--pids-limit=32", "--cpus=0.5",
                       "--security-opt=no-new-privileges:true", "--pull=never"):
            self.assertIn(option, command)
        for forbidden in ("-v", "--volume", "--mount", "--privileged", "--env-file", "--env"):
            self.assertNotIn(forbidden, command)

    def test_timeout_removes_actual_named_container(self):
        class FakeProcess:
            def __init__(self):
                self.stdin = io.BytesIO()
                self.stdout = io.BytesIO(RUNNER_READY)
                self.returncode = None

            def poll(self):
                return self.returncode

            def kill(self):
                self.returncode = -9

            def wait(self, timeout):
                return self.returncode

        sandbox = DockerSandbox(timeout=0)
        sandbox.image_id = "sha256:mock"

        def docker_result(command, **kwargs):
            state = {"Running": True, "OOMKilled": False, "ExitCode": 0,
                     "Status": "running", "Error": "", "StartedAt": "2026-11-30T00:00:01Z"}
            output = json.dumps(state) if command[1] == "inspect" else ""
            return subprocess.CompletedProcess(command, 0, output, "")

        with patch("docker_sandbox.subprocess.Popen", return_value=FakeProcess()) as start:
            with patch("docker_sandbox.subprocess.run", side_effect=docker_result) as cleanup:
                result = sandbox.run("inert candidate text", "inert test text")
        self.assertEqual(result["status"], "timeout")
        name = start.call_args.args[0][start.call_args.args[0].index("--name") + 1]
        self.assertEqual(cleanup.call_args.args[0], ["docker", "rm", "-f", name])


@unittest.skipUnless(os.environ.get("RUN_DOCKER_TESTS") == "1", "Live Docker tests require RUN_DOCKER_TESTS=1")
class LiveDockerTests(unittest.TestCase):
    def setUp(self):
        self.sandbox = DockerSandbox(timeout=5)
        self.sandbox.preflight()

    def test_correct_and_wrong_programs(self):
        self.assertTrue(self.sandbox.run("def f(x): return x+1", "assert f(1)==2")["passed"])
        self.assertFalse(self.sandbox.run("def f(x): return x", "assert f(1)==2")["passed"])

    def test_infinite_loop_is_stopped(self):
        self.assertFalse(self.sandbox.run("while True: pass", "")["passed"])

    def test_nonroot_readonly_and_network_isolation(self):
        code = "import os, socket\nassert os.getuid() == 65534\n"
        code += "try:\n open('/must_not_write','w')\nexcept OSError:\n pass\nelse:\n raise AssertionError('writable root')\n"
        code += "s=socket.socket(); s.settimeout(1)\ntry:\n s.connect(('1.1.1.1',53))\nexcept OSError:\n pass\nelse:\n raise AssertionError('network available')"
        self.assertTrue(self.sandbox.run(code, "")["passed"])

    def test_python_random_and_hash_seed_are_repeatable(self):
        code = "import random\nassert random.random() == 0.8444218515250481"
        code += "\nassert __import__('os').environ['PYTHONHASHSEED'] == '0'"
        self.assertTrue(self.sandbox.run(code, "")["passed"])


if __name__ == "__main__":
    unittest.main()

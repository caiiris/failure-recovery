"""Docker protocol/cleanup tests use inert streams; candidates run only in live Docker tests."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from docker_sandbox import DockerSandbox, SandboxError, RUNNER_READY, RUNNER_PROTOCOL


def state(exit_code=0, running=False, oom=False):
    return {"Running":running, "OOMKilled":oom, "ExitCode":exit_code,
            "Status":"running" if running else "exited", "Error":"",
            "StartedAt":"2026-11-30T00:00:01Z"}


def reply(passed=True, error=None):
    return RUNNER_READY + json.dumps({"runner_protocol":RUNNER_PROTOCOL, "passed":passed,
                                     "feedback":"candidate feedback", "candidate_error_type":error}).encode()


class FakeProcess:
    def __init__(self, output, exit_code=0):
        self.stdin = io.BytesIO()
        self.stdout = io.BytesIO(output)
        self.returncode = exit_code
        self.killed = False

    def poll(self):
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9

    def wait(self, timeout):
        return self.returncode


class DockerInfrastructureTests(unittest.TestCase):
    def sandbox(self, timeout=10, startup_timeout=10):
        sandbox = DockerSandbox(timeout=timeout,startup_timeout=startup_timeout)
        sandbox.image_id = "sha256:inert-test-image"
        return sandbox

    def run_mock(self, process, container_state=None, cleanup_code=0, inspect_failure=False,
                 timeout=10,startup_timeout=10):
        calls = []

        def docker_command(arguments, **kwargs):
            calls.append(arguments)
            if arguments[1] == "inspect":
                if inspect_failure:
                    return subprocess.CompletedProcess(arguments,1,"","Cannot connect to Docker daemon")
                return subprocess.CompletedProcess(arguments,0,json.dumps(container_state or state()),"")
            return subprocess.CompletedProcess(arguments,cleanup_code,"", "Cannot connect to Docker daemon" if cleanup_code else "")

        with patch("docker_sandbox.subprocess.Popen",return_value=process) as start,patch("docker_sandbox.subprocess.run",side_effect=docker_command):
            try:
                result = self.sandbox(timeout,startup_timeout).run("inert candidate","inert tests")
            except Exception as error:
                error.docker_test_calls = calls
                raise
        return result,calls,start.call_args.args[0]

    def test_candidate_syntax_failure_is_a_valid_false_result(self):
        result,calls,command = self.run_mock(FakeProcess(reply(False,"SyntaxError")))
        self.assertFalse(result["passed"])
        self.assertEqual(result["status"],"completed")
        self.assertEqual(result["candidate_error_type"],"SyntaxError")
        name = command[command.index("--name")+1]
        self.assertEqual(calls[-1],["docker","rm","-f",name])
        self.assertLess(next(i for i,c in enumerate(calls) if c[1] == "inspect"),len(calls)-1)

    def test_invalid_or_missing_runner_output_is_infrastructure(self):
        for output in (RUNNER_READY+b"not json",RUNNER_READY+b"{}",RUNNER_READY+b"[]"):
            with self.subTest(output=output),self.assertRaises(SandboxError) as caught:
                self.run_mock(FakeProcess(output))
            self.assertEqual(caught.exception.reason,"invalid_output")
            self.assertEqual(caught.exception.docker_test_calls[-1][1:3],["rm","-f"])

    def test_grader_syntax_failure_is_not_candidate_failure(self):
        output = RUNNER_READY+json.dumps({"runner_protocol":2,"infrastructure_error":"invalid_test_program"}).encode()
        with self.assertRaises(SandboxError) as caught:
            self.run_mock(FakeProcess(output))
        self.assertEqual(caught.exception.reason,"invalid_tests")

    def test_start_failure_and_unknown_nonzero_exit_do_not_supply_labels(self):
        for exit_code,reason in ((125,"container_start_failed"),(126,"container_start_failed"),
                                 (127,"container_start_failed"),(1,"unexpected_exit"),
                                 (137,"unexpected_exit")):
            with self.subTest(exit_code=exit_code),self.assertRaises(SandboxError) as caught:
                self.run_mock(FakeProcess(reply(False),exit_code),state(exit_code))
            self.assertEqual(caught.exception.reason,reason)
            self.assertEqual(caught.exception.docker_test_calls[-1][1:3],["rm","-f"])

    def test_daemon_loss_during_inspection_raises_and_still_attempts_cleanup(self):
        with self.assertRaises(SandboxError) as caught:
            self.run_mock(FakeProcess(reply()),inspect_failure=True)
        self.assertEqual(caught.exception.reason,"inspection_failed")
        self.assertEqual(caught.exception.docker_test_calls[-1][1:3],["rm","-f"])

    def test_cleanup_failure_invalidates_an_otherwise_valid_result(self):
        with self.assertRaises(SandboxError) as caught:
            self.run_mock(FakeProcess(reply()),cleanup_code=1)
        self.assertEqual(caught.exception.reason,"cleanup_failed")
        self.assertIn("remove container cs238-",str(caught.exception))

    def test_confirmed_oom_and_cpu_limit_are_separate_candidate_outcomes(self):
        oom,_,_ = self.run_mock(FakeProcess(RUNNER_READY,137),state(137,oom=True))
        cpu,_,_ = self.run_mock(FakeProcess(RUNNER_READY,152),state(152))
        self.assertEqual(oom["status"],"memory_limit")
        self.assertTrue(oom["oom_killed"])
        self.assertEqual(cpu["status"],"cpu_limit")
        self.assertFalse(oom["passed"])
        self.assertFalse(cpu["passed"])

    def test_candidate_wall_timeout_requires_runner_ready_and_cleans_actual_container(self):
        process = FakeProcess(RUNNER_READY,None)
        result,calls,command = self.run_mock(process,state(running=True),timeout=0)
        self.assertEqual(result["status"],"timeout")
        self.assertTrue(process.killed)
        name = command[command.index("--name")+1]
        self.assertEqual(calls[-1],["docker","rm","-f",name])

    def test_attach_delay_does_not_turn_completed_candidate_into_timeout(self):
        process = FakeProcess(reply(True),None)
        result,_,_ = self.run_mock(process,state(running=False),timeout=0)
        self.assertEqual(result["status"],"completed")
        self.assertTrue(result["passed"])

    def test_startup_timeout_is_infrastructure_even_when_container_client_hangs(self):
        with self.assertRaises(SandboxError) as caught:
            self.run_mock(FakeProcess(b"",None),startup_timeout=0)
        self.assertEqual(caught.exception.reason,"startup_timeout")
        self.assertEqual(caught.exception.docker_test_calls[-1][1:3],["rm","-f"])

    def test_output_limit_is_bounded_and_not_malformed_output_scoring(self):
        result,_,_ = self.run_mock(FakeProcess(RUNNER_READY+b"x"*40000))
        self.assertEqual(result["status"],"output_limit")
        self.assertFalse(result["passed"])

    def test_no_host_fallback_when_client_launch_fails(self):
        with patch("docker_sandbox.subprocess.Popen",side_effect=FileNotFoundError),patch("docker_sandbox.subprocess.run") as run:
            with self.assertRaises(SandboxError) as caught:
                self.sandbox().run("inert text","inert tests")
        self.assertEqual(caught.exception.reason,"client_start_failed")
        run.assert_not_called()

    def test_invalid_inputs_and_timeouts_are_rejected_without_starting_docker(self):
        for bad in (float("nan"),float("inf"),-1):
            with self.subTest(bad=bad),self.assertRaises(SandboxError):
                self.sandbox(timeout=bad)
        with patch("docker_sandbox.subprocess.Popen") as start:
            with self.assertRaises(SandboxError):
                self.sandbox().run("candidate",["not a string"])
        start.assert_not_called()

    def test_local_tag_lookup_fallback_verifies_exact_tag_before_pinning_id(self):
        image_id = "sha256:" + "a"*64
        details = {"Id":image_id,"RepoTags":["cs238-python-sandbox:1"],"Config":{},"RepoDigests":[]}
        commands = []
        def docker(arguments, **kwargs):
            commands.append(arguments)
            if arguments == ["docker","info"]:
                return subprocess.CompletedProcess(arguments,0,"","")
            if arguments == ["docker","image","inspect","cs238-python-sandbox:1"]:
                raise subprocess.CalledProcessError(1,arguments,stderr="No such image")
            if arguments[1:3] == ["image","ls"]:
                return subprocess.CompletedProcess(arguments,0,image_id+"\n","")
            return subprocess.CompletedProcess(arguments,0,json.dumps([details]),"")
        with patch("docker_sandbox.shutil.which",return_value="docker"),patch("docker_sandbox.subprocess.run",side_effect=docker):
            sandbox = DockerSandbox()
            metadata = sandbox.preflight()
        self.assertEqual(sandbox.image_id,image_id)
        self.assertEqual(metadata["seccomp_profile"],"builtin")
        self.assertIn(["docker","image","inspect",image_id],commands)
        details["RepoTags"] = ["unrelated:1"]
        with patch("docker_sandbox.shutil.which",return_value="docker"),patch("docker_sandbox.subprocess.run",side_effect=docker):
            with self.assertRaises(SandboxError):
                DockerSandbox().preflight()

    def test_flags_apply_hash_seed_while_disabling_unsafe_import_paths(self):
        command = self.sandbox().command("cs238-test")
        for argument in ("-P","-s","-B","--env=PYTHONHASHSEED=0","--env=PYTHONPATH=","cpu=3:4",
                         "--security-opt=seccomp=builtin"):
            self.assertIn(argument,command)
        self.assertNotIn("-I",command)
        self.assertNotIn("--rm",command)
        for forbidden in ("--mount","--volume","-v","--privileged","--env-file"):
            self.assertNotIn(forbidden,command)


@unittest.skipUnless(os.environ.get("RUN_DOCKER_TESTS") == "1","Live Docker tests require RUN_DOCKER_TESTS=1")
class LiveDockerInfrastructureTests(unittest.TestCase):
    def setUp(self):
        self.sandbox = DockerSandbox(timeout=12)
        self.sandbox.preflight()

    def test_real_candidate_syntax_error_and_invalid_grader_are_distinguished(self):
        candidate = self.sandbox.run("def broken(:\n    pass","assert True")
        self.assertEqual(candidate["status"],"completed")
        self.assertFalse(candidate["passed"])
        self.assertEqual(candidate["candidate_error_type"],"SyntaxError")
        with self.assertRaises(SandboxError) as caught:
            self.sandbox.run("value = 1","assert (")
        self.assertEqual(caught.exception.reason,"invalid_tests")

    def test_hash_seed_is_actually_repeatable_across_three_containers(self):
        results = [self.sandbox.run("print(hash('cs238-reproducibility'))","") for _ in range(3)]
        self.assertTrue(all(result["passed"] for result in results))
        self.assertEqual(len({result["feedback"] for result in results}),1)

    def test_seccomp_and_capability_restrictions_are_actually_enforced(self):
        code = "status = dict(line.split(':', 1) for line in open('/proc/self/status') if ':' in line)"
        code += "\nassert status['Seccomp'].strip() == '2'"
        code += "\nassert int(status['CapEff'].strip(), 16) == 0"
        code += "\nassert status['NoNewPrivs'].strip() == '1'"
        result = self.sandbox.run(code, "")
        self.assertTrue(result["passed"],result["feedback"])

    def test_cpu_limit_is_identified_from_container_exit(self):
        result = self.sandbox.run("while True: pass","")
        self.assertEqual(result["status"],"cpu_limit")
        self.assertFalse(result["passed"])

    def test_memory_limit_has_confirmed_oom_state(self):
        result = self.sandbox.run("large = bytearray(512 * 1024 * 1024)","")
        self.assertEqual(result["status"],"memory_limit")
        self.assertTrue(result["oom_killed"])


if __name__ == "__main__":
    unittest.main()

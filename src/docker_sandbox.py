"""Execute candidate Python only in restricted Docker; never on the host.

A candidate failure is a test result. A Docker or grader failure is a
SandboxError and must not become a correctness label or a fitted observation.
"""
import json
import math
import shutil
import subprocess
import threading
import time
import uuid

RUNNER_READY = b"CS238_RUNNER_READY\n"
RUNNER_PROTOCOL = 2

# This program runs INSIDE Docker. No candidate code is evaluated on the host.
CONTAINER_RUNNER = r'''
import contextlib, io, json, os, random, signal, sys, traceback
print("CS238_RUNNER_READY", flush=True)
job = json.load(sys.stdin)
random.seed(0)
# PID 1 may ignore default signal actions. Exit explicitly on the CPU soft limit.
signal.signal(signal.SIGXCPU, lambda signum, frame: os._exit(152))
class LimitedOutput(io.StringIO):
    def write(self, value):
        if self.tell() < 8192:
            super().write(value[:8192-self.tell()])
        return len(value)
output = LimitedOutput()
namespace = {"__name__": "candidate"}
passed = False
candidate_error = None
try:
    compiled_tests = compile(job["tests"], "tests.py", "exec")
except BaseException:
    print(json.dumps({"runner_protocol": 2, "infrastructure_error": "invalid_test_program"}))
    sys.exit(0)
with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
    try:
        exec(compile(job["code"], "candidate.py", "exec"), namespace)
        exec(compiled_tests, namespace)
        passed = True
    except BaseException as error:
        candidate_error = type(error).__name__
        traceback.print_exc(limit=4)
print(json.dumps({"runner_protocol": 2, "passed": passed,
                  "feedback": output.getvalue(), "candidate_error_type": candidate_error}))
'''


class SandboxError(RuntimeError):
    """Infrastructure error: callers must retain an incomplete run, not score it."""
    def __init__(self, message, reason="infrastructure_error"):
        super().__init__(message)
        self.reason = reason


def inspect_container(name):
    try:
        result = subprocess.run(["docker", "inspect", "--format", "{{json .State}}", name],
                                capture_output=True, text=True, timeout=10)
        if result.returncode != 0:
            raise ValueError("Docker could not inspect the container")
        state = json.loads(result.stdout)
        if (not isinstance(state, dict) or type(state.get("Running")) is not bool
                or type(state.get("OOMKilled")) is not bool
                or type(state.get("ExitCode")) is not int):
            raise ValueError("Malformed container state")
        return state
    except (OSError, subprocess.SubprocessError, ValueError, TypeError):
        raise SandboxError("Docker container state could not be verified; no correctness label recorded.",
                           "inspection_failed") from None


def remove_container(name):
    try:
        result = subprocess.run(["docker", "rm", "-f", name], capture_output=True,
                                text=True, timeout=10)
        missing = "No such container" in (result.stdout + result.stderr)
        if result.returncode != 0 and not missing:
            raise ValueError("Docker did not confirm removal")
    except (OSError, subprocess.SubprocessError, ValueError, TypeError):
        raise SandboxError("Docker cleanup failed; stop experiments and remove container " + name + ".",
                           "cleanup_failed") from None


def classify_result(raw, state, exit_code, limit, ready, seconds):
    """Score only a valid runner response or a confirmed candidate resource limit."""
    if not ready or state.get("Error") or state.get("Status") == "dead":
        raise SandboxError("The sandbox runner did not start normally; no score recorded.", "runner_start_failed")
    metadata = {"runner_protocol": RUNNER_PROTOCOL, "seconds": seconds,
                "container_exit_code": state["ExitCode"], "oom_killed": state["OOMKilled"]}
    if state["OOMKilled"]:
        return {**metadata, "passed": False, "status": "memory_limit", "feedback": "Candidate exceeded container memory limit."}
    # Linux containers report 128 + SIGXCPU (24) when the CPU soft limit fires.
    if not state["Running"] and state["ExitCode"] == 152:
        return {**metadata, "passed": False, "status": "cpu_limit", "feedback": "Candidate reached the CPU time limit."}
    if limit == "timeout" and not state["Running"]:
        # Docker attach can lag behind an already finished runner. Trust the
        # verified final state and response rather than invent a timeout label.
        limit = None
        if exit_code is None:
            exit_code = state["ExitCode"]
    if limit in ("timeout", "output_limit"):
        return {**metadata, "passed": False, "status": limit,
                "feedback": "Candidate exceeded " + ("wall time limit." if limit == "timeout" else "output limit.")}
    if state["Running"] or exit_code != 0 or state["ExitCode"] != 0:
        raise SandboxError("Sandbox command terminated without a valid result; no score recorded.", "unexpected_exit")
    try:
        result = json.loads(raw)
        if result.get("infrastructure_error"):
            raise SandboxError("The grading program is invalid; no score recorded.", "invalid_tests")
        if (result.get("runner_protocol") != RUNNER_PROTOCOL
                or type(result.get("passed")) is not bool
                or not isinstance(result.get("feedback"), str)):
            raise ValueError("Malformed runner response")
        return {**result, **metadata, "status": "completed"}
    except (ValueError, TypeError, AttributeError):
        raise SandboxError("Sandbox runner output is missing or malformed; no score recorded.", "invalid_output") from None


class DockerSandbox:
    def __init__(self, image="cs238-python-sandbox:1", timeout=10, startup_timeout=10):
        if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
               for value in (timeout, startup_timeout)):
            raise SandboxError("Sandbox time limits must be finite and nonnegative.", "invalid_configuration")
        self.image = image
        self.timeout = timeout
        self.startup_timeout = startup_timeout
        self.image_id = None

    def image_details(self):
        command = ["docker", "image", "inspect", self.image]
        try:
            found = subprocess.run(command, capture_output=True, text=True, check=True, timeout=10)
        except subprocess.CalledProcessError as error:
            # Some containerd stores list a tag while direct tag inspection
            # fails. Resolve locally and verify that exact tag on the image ID.
            if "No such image" not in str(error.stderr):
                raise
            listed = subprocess.run(["docker", "image", "ls", "--no-trunc", "--quiet", self.image],
                                    capture_output=True, text=True, check=True, timeout=10)
            identifiers = set(listed.stdout.split())
            if len(identifiers) != 1:
                raise ValueError("Sandbox image tag did not resolve uniquely")
            found = subprocess.run(["docker", "image", "inspect", identifiers.pop()],
                                   capture_output=True, text=True, check=True, timeout=10)
            details = json.loads(found.stdout)[0]
            aliases = (details.get("RepoTags") or []) + (details.get("RepoDigests") or [])
            if self.image not in aliases:
                raise ValueError("Resolved image does not carry the requested exact tag")
            return details
        return json.loads(found.stdout)[0]

    def preflight(self):
        if not shutil.which("docker"):
            raise SandboxError("Docker is not installed. Install and start Docker Desktop.", "docker_unavailable")
        self.image_id = None
        try:
            subprocess.run(["docker", "info"], capture_output=True, check=True, timeout=10)
            details = self.image_details()
            self.image_id = details["Id"]
            if not isinstance(self.image_id, str) or not self.image_id.startswith("sha256:"):
                raise ValueError("Missing immutable image ID")
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError, TypeError):
            raise SandboxError("Docker daemon/image unavailable. Start Docker Desktop, then "
                               "build the sandbox image; see SETUP.md.", "docker_unavailable") from None
        if details.get("Config", {}).get("Volumes"):
            self.image_id = None
            raise SandboxError("Sandbox image must not declare volumes.", "unsafe_image")
        return {"image": self.image, "image_id": self.image_id,
                "repo_digests": details.get("RepoDigests", []), "runner_protocol": RUNNER_PROTOCOL,
                "python_hash_seed": 0, "python_random_seed": 0,
                "python_flags": ["-P", "-s", "-B"], "python_path": "",
                "wall_timeout_seconds": self.timeout, "startup_timeout_seconds": self.startup_timeout,
                "cpu_soft_seconds": 3, "cpu_hard_seconds": 4,
                "cpu_limit_signal": "SIGXCPU_exit_152", "memory_mib": 256,
                "cpus": 0.5, "pids_limit": 32, "network": "none",
                "seccomp_profile": "builtin", "capabilities": "none", "no_new_privileges": True}

    def command(self, name):
        if not self.image_id:
            raise SandboxError("Run sandbox preflight before executing code.", "preflight_required")
        # Keep the stopped container until its state is inspected, then explicitly
        # remove it in finally. This lets us distinguish OOM from daemon failures.
        return ["docker", "run", "--pull=never", "--name", name,
                "--network=none", "--read-only", "--user=65534:65534",
                "--cap-drop=ALL", "--security-opt=no-new-privileges:true",
                "--security-opt=seccomp=builtin",
                "--pids-limit=32", "--memory=256m", "--memory-swap=256m",
                "--env=PYTHONHASHSEED=0", "--env=PYTHONPATH=",
                "--cpus=0.5", "--ulimit", "cpu=3:4", "--ulimit", "nofile=64:64",
                "--ulimit", "fsize=1048576:1048576", "--ulimit", "core=0:0",
                "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=16m,mode=1777",
                "--log-driver=none", "--entrypoint=python", "-i",
                self.image_id, "-P", "-s", "-B", "-c", CONTAINER_RUNNER]

    def run(self, code, tests):
        """Return a candidate outcome; raise SandboxError for infrastructure."""
        if not isinstance(code, str) or not isinstance(tests, str):
            raise SandboxError("Candidate code and tests must be text.", "invalid_input")
        job = json.dumps({"code": code, "tests": tests}).encode()
        if len(job) > 4_000_000:
            raise SandboxError("Code/test input exceeds the 4 MB sandbox limit.", "invalid_input")
        name = "cs238-" + uuid.uuid4().hex
        command = self.command(name)
        started = time.monotonic()
        try:
            process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        except OSError:
            raise SandboxError("Docker client could not start; no code executed.", "client_start_failed") from None
        captured = bytearray()
        ready = threading.Event()
        overflow = threading.Event()
        ready_time = []

        def drain():
            try:
                first = process.stdout.readline(256)
                if first == RUNNER_READY:
                    ready_time.append(time.monotonic())
                    ready.set()
                else:
                    captured.extend(first)
                while True:
                    chunk = process.stdout.read(4096)
                    if not chunk:
                        break
                    if len(captured) + len(chunk) > 32768:
                        overflow.set()
                        break
                    captured.extend(chunk)
            except (OSError, ValueError):
                pass

        def send_input():
            try:
                process.stdin.write(job)
            except (BrokenPipeError, OSError):
                pass
            finally:
                try:
                    process.stdin.close()
                except OSError:
                    pass

        reader = threading.Thread(target=drain, daemon=True)
        writer = threading.Thread(target=send_input, daemon=True)
        reader.start()
        writer.start()
        limit = None
        state = None
        exit_code = None
        try:
            while process.poll() is None:
                now = time.monotonic()
                if not ready.is_set() and now - started > self.startup_timeout:
                    raise SandboxError("Docker runner startup timed out; no candidate score recorded.", "startup_timeout")
                if ready.is_set() and now - ready_time[0] > self.timeout:
                    limit = "timeout"
                    break
                if overflow.is_set():
                    limit = "output_limit"
                    break
                time.sleep(0.02)
            exit_code = process.poll()
            if exit_code in (125, 126, 127):
                raise SandboxError("Docker could not start the test command; no score recorded.", "container_start_failed")
            state = inspect_container(name)
        finally:
            try:
                remove_container(name)
            finally:
                if process.poll() is None:
                    process.kill()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    raise SandboxError("Docker client did not stop after container cleanup.", "client_cleanup_failed") from None
                finally:
                    reader.join(timeout=2)
                    writer.join(timeout=2)
                    process.stdout.close()
        if overflow.is_set():
            limit = "output_limit"
        raw = bytes(captured).decode("utf-8", errors="replace")
        return classify_result(raw, state, exit_code, limit, ready.is_set(), time.monotonic() - started)

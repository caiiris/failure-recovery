"""Adapter between our LCB harness and Tara's recovery pipeline (repro/adapters)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from repro.adapters import SRC  # noqa: F401
from repro.adapters.agent import LCBAgent
from repro.adapters.lcb_tasks import (
    HIDDEN_FILE, MANIFEST_FILE, PUBLIC_FILE, SELECTIONS, LCBTests, ref_line, write_task_files,
)
from repro.adapters.sandboxes import AssertSubprocessSandbox, LCBDockerSandbox, LCBHarnessSandbox
from repro.baselines.heuristics import paper_split
from repro.lcb.generate import LCB_PRELUDE
from repro.lcb.grader import run_solution_functional
from repro.paper_code.lcb_harness import CACHED_LCB, extract_code, load_lcb

from benchmark import load_hidden_tests, load_public_tasks, validate_dataset_files, validate_split_manifest
from docker_sandbox import SandboxError
from qwen_agent import QwenAgent

ROOT = Path(__file__).resolve().parents[2]
S2 = ROOT / "repro/experiments/2026-11-16_S2_lcb_smoke_7b/qwen25_7b_ollama"
needs_lcb = pytest.mark.skipif(not CACHED_LCB.exists(), reason="LCB snapshot not cached")
needs_s2 = pytest.mark.skipif(not (S2 / "critic_results.jsonl").exists(), reason="S2 run not present")


@pytest.fixture(scope="module")
def problems():
    return load_lcb("medium", "leetcode", "all")


@pytest.fixture(scope="module")
def tests(problems):
    return LCBTests(problems)


def s2_records(qids):
    rows = [json.loads(l) for l in open(S2 / "critic_results.jsonl")]
    return [r for r in rows if str(r["instance_id"]) in qids]


def s2_code(rec):
    return extract_code((S2 / "raw_responses" / f"{rec['instance_id']}_p{rec['patch_id']}.txt").read_text())


@needs_lcb
def test_task_files_pass_taras_validators(problems, tmp_path):
    manifest = write_task_files(tmp_path, **SELECTIONS["lcb"])
    tasks = load_public_tasks(tmp_path / PUBLIC_FILE)
    split = validate_split_manifest(tasks, tmp_path / MANIFEST_FILE)
    validate_dataset_files(tmp_path / PUBLIC_FILE, tmp_path / HIDDEN_FILE, split)
    hidden = load_hidden_tests(tmp_path / HIDDEN_FILE, [t["task_id"] for t in tasks])
    train, held_out = paper_split(sorted(str(p["question_id"]) for p in problems))
    assert (len(tasks), manifest["train_task_ids"], manifest["eval_task_ids"]) == (207, train, held_out)
    assert all(len(hidden[t["task_id"]].split("\n")) == 12 for t in tasks)


@needs_lcb
def test_post_release_selection(tmp_path):
    manifest = write_task_files(tmp_path, **SELECTIONS["lcb_post"])
    tasks = load_public_tasks(tmp_path / PUBLIC_FILE)
    validate_split_manifest(tasks, tmp_path / MANIFEST_FILE)
    dates = {str(p["question_id"]): p["contest_date"][:10] for p in load_lcb("all", "leetcode", "all")}
    assert len(tasks) == 103 and (len(manifest["train_task_ids"]), len(manifest["eval_task_ids"])) == (77, 26)
    assert all(dates[t["task_id"]] > "2024-11-12" for t in tasks)
    tests = LCBTests.load(**manifest["lcb_selection"])
    assert tests.fingerprint() == manifest["lcb_tests_sha256"]


@needs_lcb
def test_references_resolve_and_bad_lines_are_infrastructure_errors(tests):
    qid = sorted(tests.problems)[0]
    _, kind, index, case, starter = tests.resolve(ref_line(qid, "private", 3))
    assert (kind, index, case, starter) == ("private", 3, tests.problems[qid]["private"][3],
                                            tests.problems[qid]["starter_code"])
    with pytest.raises(SandboxError):
        LCBHarnessSandbox(tests).run("class Solution: pass", "assert f(1) == 2")


@needs_lcb
@needs_s2
def test_harness_runner_reproduces_baseline_grades(tests):
    sandbox = LCBHarnessSandbox(tests)
    for rec in s2_records({"2916", "3141"}):
        qid, case = str(rec["instance_id"]), tests.problems[str(rec["instance_id"])]
        refs = lambda kind: "\n".join(ref_line(qid, kind, i) for i in range(len(case[kind])))
        pub, hid = sandbox.run(s2_code(rec), refs("public")), sandbox.run(s2_code(rec), refs("private"))
        assert (pub["passed"], hid["passed"]) == (rec["L2_public_tests"], bool(rec["Y"]))
        if not pub["passed"]:
            assert "First failing test" in pub["feedback"] and "expected:" in pub["feedback"]


@needs_lcb
@needs_s2
def test_docker_assert_scripts_match_paper_runner(tests):
    """The Docker backend's per-test script, run here in a plain subprocess."""
    n = 0
    for rec in s2_records({"2916", "3141", "2833"}):
        case = tests.problems[str(rec["instance_id"])]
        code = LCB_PRELUDE + s2_code(rec)
        for test in case["public"] + case["private"][:4]:
            script = code + "\n" + LCBDockerSandbox.assert_script(test, case["starter_code"])
            ok = subprocess.run([sys.executable, "-c", script], capture_output=True, timeout=10).returncode == 0
            assert ok == run_solution_functional(code, test["input"], test["output"], case["starter_code"])
            n += 1
    assert n > 30


def test_assert_runner_for_taras_datasets():
    sandbox = AssertSubprocessSandbox(timeout=3)
    tests = "assert f(1) == 2\nassert f(3) == 4"
    assert sandbox.run("def f(x):\n    return x + 1\n", tests)["passed"]
    wrong = sandbox.run("def f(x):\n    return x\n", tests)
    assert (wrong["passed"], wrong["status"], wrong["candidate_error_type"]) == (False, "completed", "AssertionError")
    assert 'File "tests.py", line 1' in wrong["feedback"]
    assert sandbox.run("def f(x):\n    while True: pass\n", tests)["status"] == "timeout"
    exited = sandbox.run("import os\nos._exit(3)\n", tests)
    assert (exited["passed"], exited["status"]) == (False, "completed")


def test_agent_uses_paper_prompt_and_extraction(monkeypatch):
    sent = []

    def fake_complete(self, messages, seed=None, max_tokens=None):
        sent.append(messages)
        return {"raw_response": "Sure:\n```python\nclass Solution:\n    pass\n```\n", "code": "unused",
                "response_id": "chatcmpl-1"}

    monkeypatch.setattr(QwenAgent, "complete", fake_complete)
    agent = LCBAgent("http://127.0.0.1:8000/v1", "Qwen/Qwen2.5-Coder-32B-Instruct", "EMPTY")
    problem = {"prompt": "# Problem: x\n\nstatement"}
    call = agent.generate_solution(problem)
    assert sent[-1] == [{"role": "user", "content": problem["prompt"]}]
    assert call["code"] == "class Solution:\n    pass"
    assert call["provider_response_id"] == "chatcmpl-1" and call["response_id"].startswith("chatcmpl-1-")
    feedback = {"visible_test_result": {"feedback": "Passed 0/2 public tests. ..."}, "simulated_human_hint": ""}
    agent.repair_solution(problem, "class Solution: pass", feedback)
    prompt = sent[-1][0]["content"]
    assert problem["prompt"] in prompt and "Passed 0/2 public tests" in prompt and "Hint" not in prompt

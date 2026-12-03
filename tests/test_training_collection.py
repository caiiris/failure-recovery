"""Offline mocks only; temporary outputs are never real research evidence."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from collect_training import (collect_trajectory, collect_study, grade_study,
                              select_checkpoints, main, read_json)
from run_real import digest
from docker_sandbox import SandboxError
from qwen_agent import QwenError

MOCK_COLLECTION = "MOCK_QWEN_TRAINING_COLLECTION"
MOCK_TRACE = "MOCK_QWEN_TRAINING"
MOCK_GRADE = "MOCK_QWEN_TRAINING_GRADING_ONLY"


def problem(task_id="train/0"):
    return {"task_id": task_id, "split": "train", "benchmark": "MOCK_ONLY",
            "prompt": "def solve():\n    \"\"\"Return one.\"\"\"",
            "entry_point": "solve", "visible_tests": ["VISIBLE_TEST_SENTINEL"]}


class FakeAgent:
    model = "MOCK_QWEN"
    temperature = 0.2
    max_tokens = 512

    def __init__(self, codes, timeline=None):
        self.codes = iter(codes)
        self.calls = []
        self.last_request = None
        self.timeline = timeline if timeline is not None else []

    def call(self, action, task, seed, code=None, feedback=None):
        self.last_request = {"requested_model": self.model, "messages": [task["prompt"], code, feedback],
                             "decoding": {"seed": seed, "temperature": self.temperature, "max_tokens": self.max_tokens}}
        self.calls.append({"action": action, "seed": seed, "code": code, "feedback": feedback})
        self.timeline.append("model")
        answer = next(self.codes)
        if isinstance(answer, Exception):
            raise answer
        return {"code": answer, "model": self.model, "messages": self.last_request["messages"],
                "requested_model": self.model, "usage": {"prompt_tokens": 3, "completion_tokens": 2},
                "latency_seconds": 0.01, "cost_usd": None, "decoding": self.last_request["decoding"]}

    def generate_solution(self, task, seed=None):
        return self.call("generate", task, seed)

    def repair_solution(self, task, code, feedback, seed=None):
        return self.call("debug", task, seed, code, feedback)


class FakeSandbox:
    def __init__(self, timeline=None):
        self.runs = []
        self.timeline = timeline if timeline is not None else []

    def run(self, code, tests):
        self.runs.append((code, tests))
        self.timeline.append("hidden" if "HIDDEN_TEST_SENTINEL" in tests else "visible")
        return {"passed": code.startswith("PASS"), "status": "completed",
                "feedback": "hidden feedback" if "HIDDEN_TEST_SENTINEL" in tests else "visible feedback",
                "seconds": 0.01}


class TrainingCollectionTests(unittest.TestCase):
    def test_real_failures_drive_repairs_and_passing_initials_are_retained(self):
        with tempfile.TemporaryDirectory() as temporary:
            timeline = []
            agent = FakeAgent(["FAIL initial", "FAIL repair", "PASS final", "PASS initial"], timeline)
            sandbox = FakeSandbox(timeline)
            first = collect_trajectory(problem(), agent, sandbox, Path(temporary)/"first", 238,
                                       trace_type=MOCK_TRACE)
            second = collect_trajectory(problem("train/1"), agent, sandbox, Path(temporary)/"second", 338,
                                        trace_type=MOCK_TRACE)
            self.assertEqual([version["action"] for version in first["versions"]], ["generate", "debug", "debug"])
            self.assertEqual(len(second["versions"]), 1)
            self.assertEqual(first["stop_reason"], "visible_pass")
            self.assertEqual([call["seed"] for call in agent.calls], [238, 239, 240, 338])
            self.assertEqual(len(sandbox.runs), 4)
            self.assertTrue(all(version["visible_result"] is not None for version in first["versions"]))
            self.assertTrue(all(tests == "VISIBLE_TEST_SENTINEL" for _, tests in sandbox.runs))
            self.assertNotIn("HIDDEN_TEST_SENTINEL", json.dumps(agent.calls))

    def test_retry_limit_and_same_code_calls_are_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            agent = FakeAgent(["FAIL same"] * 4)
            trace = collect_trajectory(problem(), agent, FakeSandbox(), Path(temporary)/"trace", 1,
                                       trace_type=MOCK_TRACE)
            self.assertEqual(len(trace["versions"]), 4)
            self.assertEqual(trace["stop_reason"], "repair_limit")
            self.assertEqual(len({version["code_sha256"] for version in trace["versions"]}), 1)
            self.assertTrue(all(version["repair_context"] == "standard" for version in trace["versions"][1:]))

    def test_failed_call_keeps_saved_code_and_attempted_prompt(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)/"trace"
            agent = FakeAgent(["FAIL original", QwenError("request unavailable")])
            with self.assertRaises(QwenError):
                collect_trajectory(problem(), agent, FakeSandbox(), output, 1, trace_type=MOCK_TRACE)
            trace = read_json(output/"trajectory.json")
            self.assertEqual(trace["status"], "error")
            self.assertEqual(trace["versions"][0]["code"], "FAIL original")
            self.assertEqual(trace["events"][-1]["action"], "debug")
            self.assertEqual(trace["events"][-1]["status"], "attempting")
            self.assertIn("FAIL original", json.dumps(trace["last_attempted_request"]))

    def test_probes_share_exact_checkpoint_and_use_two_fresh_seeds(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)/"study"
            agent = FakeAgent(["PASS original", "FAIL probe", "PASS other probe"])
            sandbox = FakeSandbox()
            manifest = collect_study([problem()], {"train_task_ids":["train/0"], "eval_task_ids":["eval/0"]},
                                     agent, sandbox, run_dir, max_repairs=0, branch_checkpoints=1,
                                     collection_type=MOCK_COLLECTION, trace_type=MOCK_TRACE)
            paths = [run_dir/path for path in manifest["trajectory_paths"]]
            branches = [read_json(path) for path in paths[1:]]
            self.assertEqual([call["action"] for call in agent.calls], ["generate", "debug", "debug"])
            self.assertNotEqual(agent.calls[1]["seed"], agent.calls[2]["seed"])
            self.assertTrue(all(branch["calibration_probe"] for branch in branches))
            self.assertTrue(all(branch["versions"][0]["call"] is None for branch in branches))
            self.assertEqual(branches[0]["parent_checkpoint"], branches[1]["parent_checkpoint"])
            self.assertEqual(branches[0]["versions"][0]["code_sha256"], digest("PASS original"))
            self.assertTrue(all(call["feedback"]["visible_test_result"]["passed"] for call in agent.calls[1:]))
            self.assertFalse(any(path.name == "grading.json" for path in run_dir.rglob("*.json")))

    def test_checkpoint_selection_is_visible_only_and_deterministic(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            first = run_dir/"first"
            second = run_dir/"second"
            collect_trajectory(problem(), FakeAgent(["FAIL first", "PASS later"]), FakeSandbox(), first, 1,
                               trace_type=MOCK_TRACE)
            collect_trajectory(problem("train/1"), FakeAgent(["PASS independent"]), FakeSandbox(), second, 2,
                               trace_type=MOCK_TRACE)
            paths = [second/"trajectory.json", first/"trajectory.json"]
            selected = select_checkpoints(run_dir, paths, 2, "all")
            self.assertEqual([(row["task_id"],row["version"]) for row in selected], [("train/0",0),("train/1",0)])
            failed = select_checkpoints(run_dir, paths, 5, "failed")
            self.assertEqual([(row["task_id"],row["version"]) for row in failed], [("train/0",0)])
            self.assertEqual(selected, select_checkpoints(run_dir, list(reversed(paths)), 2, "all"))

    def test_all_version_hidden_grading_occurs_after_all_model_calls(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)/"study"
            hidden = Path(temporary)/"hidden.jsonl"
            hidden.write_text(json.dumps({"task_id":"train/0", "hidden_tests":"HIDDEN_TEST_SENTINEL"})+"\n")
            timeline = []
            agent = FakeAgent(["FAIL original","PASS repaired","PASS probe0","FAIL probe1"],timeline)
            sandbox = FakeSandbox(timeline)
            manifest = collect_study([problem()], {"train_task_ids":["train/0"],"eval_task_ids":["eval/0"]},
                                     agent,sandbox,run_dir,branch_checkpoints=1,
                                     collection_type=MOCK_COLLECTION,trace_type=MOCK_TRACE)
            before_grading = len(timeline)
            grade_study(run_dir,hidden,sandbox,MOCK_COLLECTION,MOCK_TRACE,MOCK_GRADE)
            offline_events = timeline[before_grading:]
            self.assertEqual(offline_events, ["visible", "hidden"] * (len(offline_events) // 2))
            self.assertNotIn("hidden", timeline[:before_grading])
            version_count = 0
            for relative in manifest["trajectory_paths"]:
                path = run_dir/relative
                trace = read_json(path)
                grade = read_json(path.parent/"grading.json")
                self.assertEqual(grade["trajectory_sha256"], digest(path.read_text()))
                self.assertEqual(len(grade["versions"]),len(trace["versions"]))
                self.assertEqual(grade["experiment_type"],MOCK_GRADE)
                version_count += len(trace["versions"])
                self.assertNotIn("HIDDEN_TEST_SENTINEL",path.read_text())
            self.assertEqual(sum(value == "hidden" for value in timeline),version_count)
            self.assertEqual(read_json(run_dir/"manifest.json")["status"],"graded")

    def test_offline_grading_resume_reuses_labels_without_duplicate_execution(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)/"study"
            hidden = Path(temporary)/"hidden.jsonl"
            hidden.write_text(json.dumps({"task_id":"train/0", "hidden_tests":"HIDDEN_TEST_SENTINEL"})+"\n")
            sandbox = FakeSandbox()
            collect_study([problem()], {"train_task_ids":["train/0"],"eval_task_ids":["eval/0"]},
                          FakeAgent(["FAIL original","PASS repaired"]),sandbox,run_dir,
                          branch_checkpoints=0,collection_type=MOCK_COLLECTION,trace_type=MOCK_TRACE)
            grade_study(run_dir,hidden,sandbox,MOCK_COLLECTION,MOCK_TRACE,MOCK_GRADE)
            count = len(sandbox.runs)
            grade_study(run_dir,hidden,sandbox,MOCK_COLLECTION,MOCK_TRACE,MOCK_GRADE)
            self.assertEqual(len(sandbox.runs),count)
            path = run_dir/"trajectory000/grading.json"
            saved = read_json(path)
            saved["versions"].pop()
            saved["status"] = "running"
            path.write_text(json.dumps(saved))
            grade_study(run_dir,hidden,sandbox,MOCK_COLLECTION,MOCK_TRACE,MOCK_GRADE)
            self.assertEqual(len(sandbox.runs),count+2)
            self.assertEqual(len(read_json(path)["versions"]),2)

    def test_eval_tasks_are_rejected_before_creating_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            task = problem()
            task["split"] = "eval"
            output = Path(temporary)/"trace"
            with self.assertRaises(ValueError):
                collect_trajectory(task,FakeAgent([]),FakeSandbox(),output,1,trace_type=MOCK_TRACE)
            self.assertFalse(output.exists())

    def test_running_collection_cannot_be_graded(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            (run_dir/"manifest.json").write_text(json.dumps({"experiment_type":MOCK_COLLECTION,
                                                             "split":"train","collection_status":"running"}))
            with self.assertRaisesRegex(ValueError,"Stop all training"):
                grade_study(run_dir,Path(temporary)/"absent",FakeSandbox(),MOCK_COLLECTION,MOCK_TRACE,MOCK_GRADE)

    def test_preflight_fails_closed_without_network_or_candidate_execution(self):
        argv = ["collect_training.py","--preflight","--trajectories","2"]
        with patch.object(sys,"argv",argv), patch("collect_training.QwenAgent.from_env", side_effect=QwenError("missing credentials")) as factory, patch("collect_training.DockerSandbox.preflight",side_effect=SandboxError("Docker unavailable")), patch("collect_training.collect_study") as collect:
            with self.assertRaises(SystemExit) as caught:
                main()
        self.assertEqual(caught.exception.code,2)
        factory.assert_called_once_with(Path(".env"))
        collect.assert_not_called()

    def test_grade_only_preflight_needs_no_qwen_credentials(self):
        with patch.object(sys,"argv",["collect_training.py","--grade-only","unused","--preflight"]), patch("collect_training.QwenAgent.from_env") as factory, patch("collect_training.DockerSandbox.preflight",return_value={}), patch("collect_training.grade_study") as grade:
            main()
        factory.assert_not_called()
        grade.assert_not_called()


if __name__ == "__main__":
    unittest.main()

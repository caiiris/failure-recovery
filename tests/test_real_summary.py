import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from summarize_real import collect_rows, summarize, task_bootstrap, paired_differences, code_hash
from benchmark import FINAL_GRADING_PROTOCOL


class RealSummaryTests(unittest.TestCase):
    def make_trace(self, root, name="one", grading_type="REAL_QWEN_GRADING_ONLY"):
        (root / "manifest.json").write_text(json.dumps({"experiment_type": "REAL_QWEN"}))
        directory = root / name
        directory.mkdir()
        trace = {"experiment_type": "REAL_QWEN", "status": "submitted", "policy": "pomdp",
                 "task_id": "one_problem", "seed": 1, "split": "eval", "actions": 0,
                 "action_cost_units": 0, "events": [], "final_version": 0,
                 "versions": [{"code": "inert", "call": {"model": "test model"}}]}
        grading = {"experiment_type": grading_type, "task_id": "one_problem",
                   "label_protocol": FINAL_GRADING_PROTOCOL,
                   "initial": self.grade(False, False), "final": self.grade(True, True),
                   "initially_incorrect": True, "recovered": True,
                   "initial_code_sha256": code_hash("inert"), "final_code_sha256": code_hash("inert"),
                   "hidden_tests_sha256": "0" * 64}
        (directory / "trajectory.json").write_text(json.dumps(trace))
        (directory / "grading.json").write_text(json.dumps(grading))
        return trace, grading

    def grade(self, visible, withheld):
        return {"passed": visible and withheld, "passes_all_available_assertions": visible and withheld,
                "status": "completed", "visible_result": {"passed": visible, "status": "completed"},
                "withheld_result": {"passed": withheld, "status": "completed"}}

    def test_refuses_simulation_data(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "manifest.json").write_text(json.dumps({"experiment_type": "SYNTHETIC_SIMULATION_NOT_REAL_LLM"}))
            with self.assertRaises(ValueError):
                collect_rows(path)

    def test_unknown_costs_stay_unknown_and_recovery_uses_wrong_starts(self):
        rows = []
        for task, correct, initial_bad in (("a", 1, 1), ("b", 1, 0)):
            rows.append({"task_id": task, "policy": "pomdp", "correct": correct,
                         "initially_incorrect": initial_bad, "recovered": initial_bad,
                         "cost_units": 1, "simulated_human_requests": 0, "repairs": 1,
                         "api_seconds": None, "estimated_usd": None})
        summary = summarize(rows, [{"policy": "pomdp", "task_id": "c", "status": "error"}])["pomdp"]
        self.assertEqual(summary["initially_incorrect_count"], 1)
        self.assertEqual(summary["recovery_success_completed_only"], 1)
        self.assertEqual(summary["n_incomplete"], 1)
        self.assertAlmostEqual(summary["success_lower_bound_per_started"], 2 / 3)
        self.assertIsNone(summary["mean_estimated_usd_attributed_completed_only"])

    def test_single_task_is_not_independent_evidence_from_many_repeats(self):
        rows = [{"task_id": "one_problem", "correct": int(i % 2 == 0)} for i in range(20)]
        self.assertIsNone(task_bootstrap(rows, "correct"))

    def test_paired_comparison_uses_common_tasks_and_replicates_only(self):
        rows = [{"task_id": "a", "seed": 1, "policy": "pomdp", "correct": 1},
                {"task_id": "a", "seed": 1, "policy": "fixed_retry", "correct": 0},
                {"task_id": "b", "seed": 1, "policy": "pomdp", "correct": 0}]
        result = paired_differences(rows)["fixed_retry"]
        self.assertEqual(result["paired_runs"], 1)
        self.assertEqual(result["mean_pomdp_minus_baseline"], 1)
        self.assertIsNone(result["task_bootstrap_95"])

    def test_rejects_mixed_grading_and_duplicate_replicates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_trace(root, grading_type="MOCK")
            with self.assertRaisesRegex(ValueError, "Grading type"):
                collect_rows(root)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_trace(root, "one")
            self.make_trace(root, "two")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                collect_rows(root)

    def test_rejects_modified_shared_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trace, _ = self.make_trace(root)
            trace["initial_source"] = "initial.json"
            (root / "initial.json").write_text(json.dumps({"status": "complete", "call": {"code": "different"}}))
            (root / "one/trajectory.json").write_text(json.dumps(trace))
            with self.assertRaisesRegex(ValueError, "shared generation ledger"):
                collect_rows(root)

    def test_rejects_stale_grades_and_counts_unstarted_arms(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, grade = self.make_trace(root)
            grade["final_code_sha256"] = "0" * 64
            (root / "one/grading.json").write_text(json.dumps(grade))
            with self.assertRaisesRegex(ValueError, "code hashes"):
                collect_rows(root)
        counts = summarize([], [], {"pomdp": 5})["pomdp"]
        self.assertEqual(counts["n_unstarted"], 5)
        self.assertEqual(counts["n_started"], 0)

    def test_withheld_only_success_cannot_override_visible_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, grade = self.make_trace(root)
            grade['final'] = self.grade(False, True)
            grade['recovered'] = False
            (root/'one/grading.json').write_text(json.dumps(grade))
            _, rows, _ = collect_rows(root)
            self.assertEqual(rows[0]['correct'], 0)
            self.assertEqual(rows[0]['withheld_only_correct_secondary'], 1)

    def test_infrastructure_failure_is_refused_and_unstarted_arms_remain_counted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, grade = self.make_trace(root)
            grade['final']['withheld_result']['status'] = 'invalid_output'
            (root/'one/grading.json').write_text(json.dumps(grade))
            with self.assertRaisesRegex(ValueError, 'Infrastructure'):
                collect_rows(root)
        counts = summarize([], [{'policy': 'pomdp', 'task_id': 'a', 'status': 'error'}], {'pomdp': 5})['pomdp']
        self.assertEqual(counts['n_incomplete'], 1)
        self.assertEqual(counts['n_unstarted'], 4)


if __name__ == "__main__":
    unittest.main()

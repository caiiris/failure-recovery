"""Focused correctness-label regressions. Candidate text runs only in Docker."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from benchmark import (FINAL_GRADING_PROTOCOL, compose_final_tests,
                       final_grading_provenance, grade_available_tests)
from collect_training import collect_study, grade_study
from docker_sandbox import DockerSandbox, SandboxError
from run_real import digest, grade_submission

TASK = {'task_id': 'train/0', 'split': 'train', 'benchmark': 'fixture',
        'prompt': 'Write f(x).', 'entry_point': 'f',
        'visible_tests': ['VISIBLE_ASSERTION']}
WITHHELD = 'WITHHELD_ASSERTION'


class OutcomeSandbox:
    def __init__(self, visible=False, withheld=True):
        self.outcomes = {'VISIBLE_ASSERTION': visible, WITHHELD: withheld}
        self.calls = []

    def run(self, code, tests):
        self.calls.append((code, tests))
        return {'passed': self.outcomes[tests], 'status': 'completed',
                'feedback': 'offline component', 'seconds': .1}


class OfflineAgent:
    model = 'offline_fixture'
    temperature = .2
    max_tokens = 100

    def generate_solution(self, task, seed=None):
        return {'code': 'inert candidate text', 'model': self.model,
                'requested_model': self.model, 'decoding': {}, 'messages': []}


class FinalGradingTests(unittest.TestCase):
    def test_visible_failure_with_withheld_pass_is_incorrect_and_both_saved(self):
        sandbox = OutcomeSandbox(visible=False, withheld=True)
        result = grade_available_tests(TASK, 'inert candidate', WITHHELD, sandbox)
        self.assertFalse(result['passed'])
        self.assertFalse(result['passes_all_available_assertions'])
        self.assertFalse(result['visible_result']['passed'])
        self.assertTrue(result['withheld_result']['passed'])
        self.assertEqual([tests for _, tests in sandbox.calls], ['VISIBLE_ASSERTION', WITHHELD])
        self.assertAlmostEqual(result['seconds'], .2)

    def test_primary_requires_both_components(self):
        for visible, withheld in [(False, False), (False, True), (True, False), (True, True)]:
            with self.subTest(visible=visible, withheld=withheld):
                result = grade_available_tests(TASK, 'inert', WITHHELD,
                                               OutcomeSandbox(visible, withheld))
                self.assertEqual(result['passed'], visible and withheld)

    def test_protocol_hashes_cover_exact_visible_and_withheld_suites(self):
        provenance = final_grading_provenance(TASK, WITHHELD)
        combined = 'VISIBLE_ASSERTION\n\nWITHHELD_ASSERTION'
        self.assertEqual(compose_final_tests(TASK, WITHHELD), combined)
        self.assertEqual(provenance['label_protocol'], FINAL_GRADING_PROTOCOL)
        self.assertEqual(provenance['primary_outcome'], 'passes_all_available_assertions')
        self.assertEqual(provenance['visible_tests_sha256'], digest('VISIBLE_ASSERTION'))
        self.assertEqual(provenance['hidden_tests_sha256'], digest(WITHHELD))
        self.assertEqual(provenance['final_tests_sha256'], digest(combined))

    def test_submission_uses_union_label_and_does_not_mutate_public_trace(self):
        trace = {'status': 'submitted', 'task_id': TASK['task_id'], 'problem': TASK,
                 'versions': [{'code': 'inert code'}], 'final_version': 0}
        before = json.dumps(trace, sort_keys=True)
        with tempfile.TemporaryDirectory() as folder:
            sandbox = OutcomeSandbox()
            grade = grade_submission(trace, WITHHELD, sandbox, Path(folder))
            self.assertFalse(grade['final']['passed'])
            self.assertTrue(grade['final']['withheld_result']['passed'])
            self.assertTrue(grade['initially_incorrect'])
            self.assertFalse(grade['recovered'])
            self.assertEqual(grade['label_protocol'], FINAL_GRADING_PROTOCOL)
            self.assertEqual(len(sandbox.calls), 2)  # Same initial/final code graded once.
        self.assertEqual(json.dumps(trace, sort_keys=True), before)
        self.assertNotIn(WITHHELD, before)

    def test_training_labels_and_manifest_use_new_protocol_after_collection(self):
        with tempfile.TemporaryDirectory() as folder:
            run_dir = Path(folder) / 'study'
            hidden = Path(folder) / 'hidden.jsonl'
            hidden.write_text(json.dumps({'task_id': TASK['task_id'], 'hidden_tests': WITHHELD}) + '\n')
            sandbox = OutcomeSandbox()
            collect_study([TASK], {'train_task_ids': [TASK['task_id']], 'eval_task_ids': ['eval/0']},
                          OfflineAgent(), sandbox, run_dir, max_repairs=0, branch_checkpoints=0,
                          collection_type='fixture_collection', trace_type='fixture_trace')
            self.assertEqual(len(sandbox.calls), 1)
            self.assertNotIn(WITHHELD, (run_dir / 'trajectory000/trajectory.json').read_text())
            grade_study(run_dir, hidden, sandbox, 'fixture_collection', 'fixture_trace', 'fixture_grade')
            grade = json.loads((run_dir / 'trajectory000/grading.json').read_text())
            manifest = json.loads((run_dir / 'manifest.json').read_text())
            self.assertEqual(manifest['label_protocol'], FINAL_GRADING_PROTOCOL)
            self.assertEqual(grade['label_protocol'], FINAL_GRADING_PROTOCOL)
            self.assertFalse(grade['versions'][0]['result']['passed'])
            self.assertTrue(grade['versions'][0]['result']['withheld_result']['passed'])
            count = len(sandbox.calls)
            grade_study(run_dir, hidden, sandbox, 'fixture_collection', 'fixture_trace', 'fixture_grade')
            self.assertEqual(len(sandbox.calls), count)
            corrupted = json.loads(json.dumps(grade))
            corrupted['versions'][0]['result']['passed'] = True
            corrupted['versions'][0]['result']['passes_all_available_assertions'] = True
            (run_dir / 'trajectory000/grading.json').write_text(json.dumps(corrupted))
            with self.assertRaisesRegex(ValueError, 'Saved offline label'):
                grade_study(run_dir, hidden, sandbox, 'fixture_collection', 'fixture_trace', 'fixture_grade')
            self.assertEqual(len(sandbox.calls), count)
            grade.pop('label_protocol')
            (run_dir / 'trajectory000/grading.json').write_text(json.dumps(grade))
            with self.assertRaisesRegex(ValueError, 'Legacy hidden-only'):
                grade_study(run_dir, hidden, sandbox, 'fixture_collection', 'fixture_trace', 'fixture_grade')
            self.assertEqual(len(sandbox.calls), count)

    def test_submission_refuses_old_hidden_only_grade_before_execution(self):
        trace = {'status': 'submitted', 'task_id': TASK['task_id'], 'problem': TASK,
                 'versions': [{'code': 'inert code'}], 'final_version': 0}
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'grading.json').write_text(json.dumps({'final': {'passed': True}}))
            sandbox = OutcomeSandbox()
            with self.assertRaisesRegex(ValueError, 'Legacy hidden-only'):
                grade_submission(trace, WITHHELD, sandbox, Path(folder))
            self.assertEqual(sandbox.calls, [])

    def test_infrastructure_errors_do_not_become_bad_code_labels(self):
        class BrokenSandbox:
            def run(self, code, tests):
                raise SandboxError('container unavailable')
        with self.assertRaises(SandboxError):
            grade_available_tests(TASK, 'inert', WITHHELD, BrokenSandbox())
        class InvalidSandbox:
            def run(self, code, tests):
                return {'passed': False, 'status': 'invalid_output'}
        with self.assertRaisesRegex(ValueError, 'infrastructure'):
            grade_available_tests(TASK, 'inert', WITHHELD, InvalidSandbox())


@unittest.skipUnless(os.environ.get('RUN_DOCKER_TESTS') == '1', 'Requires live Docker')
class LiveFinalGradingTests(unittest.TestCase):
    def test_visible_failure_with_withheld_pass_stays_incorrect_in_docker(self):
        sandbox = DockerSandbox(timeout=5)
        sandbox.preflight()
        problem = {**TASK, 'visible_tests': ['assert f(1) == 2']}
        result = grade_available_tests(problem, 'def f(x): return x', 'assert f(0) == 0', sandbox)
        self.assertFalse(result['passed'])
        self.assertFalse(result['visible_result']['passed'])
        self.assertTrue(result['withheld_result']['passed'])


if __name__ == '__main__':
    unittest.main()

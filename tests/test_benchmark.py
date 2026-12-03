import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from benchmark import load_public_tasks, load_hidden_tests, validate_split_manifest
from prepare_humaneval import convert


class BenchmarkTests(unittest.TestCase):
    def test_smoke_inputs_have_disjoint_frozen_splits(self):
        fixture = ROOT / 'data/fixtures'
        tasks = load_public_tasks(fixture / 'public_tasks.jsonl')
        manifest = validate_split_manifest(tasks, fixture / 'split_manifest.json')
        self.assertEqual(len(tasks), 5)
        self.assertEqual(len(load_public_tasks(fixture / 'public_tasks.jsonl', 'eval')), 3)
        self.assertFalse(set(manifest['train_task_ids']) & set(manifest['eval_task_ids']))
        self.assertIn('NOT_HUMANEVAL', manifest['benchmark'])
        self.assertNotIn('hidden_tests', json.dumps(tasks))
        grading = load_hidden_tests(fixture / 'hidden_tests.jsonl', [tasks[0]['task_id']])
        self.assertEqual(list(grading), [tasks[0]['task_id']])

    def test_hidden_field_in_public_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'tasks.jsonl'
            for forbidden in ('hidden_tests', 'test', 'canonical_solution'):
                task = dict(load_public_tasks(ROOT / 'data/fixtures/public_tasks.jsonl')[0])
                task[forbidden] = 'secret'
                path.write_text(json.dumps(task)+'\n')
                with self.subTest(forbidden=forbidden), self.assertRaises(ValueError):
                    load_public_tasks(path)

    def test_missing_grading_task_is_an_error(self):
        with self.assertRaisesRegex(ValueError, 'Missing hidden tests'):
            load_hidden_tests(ROOT / 'data/fixtures/hidden_tests.jsonl', ['absent'])

    def test_overlap_and_metadata_mismatch_are_rejected(self):
        tasks = load_public_tasks(ROOT / 'data/fixtures/public_tasks.jsonl')
        manifest = json.loads((ROOT / 'data/fixtures/split_manifest.json').read_text())
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'split.json'
            manifest['train_task_ids'].append('smoke/2')
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'overlap'):
                validate_split_manifest(tasks, path)
            manifest['train_task_ids'].pop()
            manifest['benchmark'] = 'different'
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'disagrees'):
                validate_split_manifest(tasks, path)

    def test_duplicate_task_ids_are_rejected(self):
        task = load_public_tasks(ROOT / 'data/fixtures/public_tasks.jsonl')[0]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'duplicate.jsonl'
            path.write_text((json.dumps(task)+'\n')*2)
            with self.assertRaisesRegex(ValueError, 'unique'):
                load_public_tasks(path)

    def test_humaneval_conversion_keeps_grading_and_solution_out_of_public_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = directory / 'source.jsonl'
            visible = directory / 'visible.jsonl'
            manifest = directory / 'split.json'
            output = directory / 'converted'
            source.write_text(json.dumps({'task_id':'HumanEval/test', 'prompt':'def f():\n',
                                          'entry_point':'f', 'canonical_solution':'SECRET_SOLUTION',
                                          'test':'def check(candidate):\n    assert candidate() == "SECRET_TEST"'})+'\n')
            visible.write_text(json.dumps({'task_id':'HumanEval/test','visible_tests':['assert f() is not None']})+'\n')
            manifest.write_text(json.dumps({'benchmark':'local_HumanEval','source':'local pinned fixture','license':'MIT',
                                            'train_task_ids':[],'eval_task_ids':['HumanEval/test']}))
            self.assertEqual(convert(source,visible,manifest,output),1)
            public = (output/'public_tasks.jsonl').read_text()
            self.assertNotIn('SECRET_TEST',public)
            self.assertNotIn('SECRET_SOLUTION',public)
            grading = load_hidden_tests(output/'hidden_tests.jsonl')
            self.assertIn('SECRET_TEST',grading['HumanEval/test'])
            self.assertIn('check(f)',grading['HumanEval/test'])
            recorded = json.loads((output/'split_manifest.json').read_text())
            self.assertEqual(len(recorded['input_sha256']),64)


if __name__ == '__main__':
    unittest.main()

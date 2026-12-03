"""Converter tests use tiny made-up records, not actual model trajectories."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/prepare_mbpp.py'
spec = importlib.util.spec_from_file_location('prepare_mbpp', SCRIPT)
mbpp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mbpp)


def example(task_id):
    return {'task_id': task_id, 'prompt': 'Write increment(x) to add one.',
            'code': 'def increment(x):\n    return x + 1\n', 'test_imports': [],
            'test_list': ['assert increment(1) == 2', 'assert increment(0) == 1',
                          'assert increment(-1) == 0']}


class MbppPreparationTests(unittest.TestCase):
    def test_disjoint_upstream_splits_and_visible_test_only(self):
        records = [example(i) for i in list(range(11, 16)) + list(range(601, 606))]
        public, hidden = mbpp.build_tasks(records, 5, 5)
        self.assertEqual(len(public), 10)
        self.assertEqual(public[0]['task_id'], 'MBPP/601')
        self.assertEqual(public[-1]['task_id'], 'MBPP/15')
        self.assertEqual(public[0]['visible_tests'], ['assert increment(1) == 2'])
        self.assertNotIn('code', public[0])
        self.assertNotIn('increment(0)', json.dumps(public))
        self.assertIn('increment(0)', hidden[0]['hidden_tests'])
        self.assertNotIn('return x + 1', json.dumps(public + hidden))

    def test_never_executes_reference_or_tests(self):
        row = example(601)
        row['code'] += '\nraise RuntimeError("must never execute")\n'
        with patch('builtins.exec', side_effect=AssertionError('exec called')):
            self.assertEqual(mbpp.standalone_entry(row), 'increment')

    def test_rejects_hidden_setup_and_external_dependency(self):
        row = example(601)
        row['test_imports'] = ['import math']
        self.assertIsNone(mbpp.standalone_entry(row))
        row = example(601)
        row['code'] = 'import numpy\n' + row['code']
        self.assertIsNone(mbpp.standalone_entry(row))
        row = example(601)
        row['test_list'][1] = 'assert increment(hidden_global) == 2'
        self.assertIsNone(mbpp.standalone_entry(row))

    def test_standard_library_allowed_without_copying_imports_into_prompt(self):
        row = example(601)
        row['code'] = 'import math\n' + row['code']
        self.assertEqual(mbpp.standalone_entry(row), 'increment')
        row['test_list'][0] = 'assert helper(increment(1)) == 2'
        self.assertIsNone(mbpp.standalone_entry(row))

    def test_duplicate_ids_and_too_small_split_rejected(self):
        with self.assertRaises(ValueError):
            mbpp.build_tasks([example(11), example(11)], 5, 5)
        with self.assertRaises(ValueError):
            mbpp.build_tasks([], 4, 5)

    def test_hash_check_stops_unverified_source(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'source.json'
            source.write_text('[]')
            license_file = Path(folder) / 'LICENSE'
            license_file.write_text('unverified')
            with self.assertRaisesRegex(ValueError, 'source hash'):
                mbpp.prepare(source, license_file, Path(folder) / 'output')

    def test_writes_valid_separated_files_and_preserves_frozen_output(self):
        records = [example(i) for i in list(range(11, 16)) + list(range(601, 606))]
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'source.json'
            source.write_text(json.dumps(records))
            license_file = Path(folder) / 'LICENSE'
            license_file.write_text('test license')
            output = Path(folder) / 'output'
            with patch.object(mbpp, 'SOURCE_SHA256', mbpp.file_hash(source)), \
                    patch.object(mbpp, 'LICENSE_SHA256', mbpp.file_hash(license_file)):
                manifest = mbpp.prepare(source, license_file, output, 5, 5)
                self.assertEqual(manifest['public_sha256'], mbpp.file_hash(output / 'public_tasks.jsonl'))
                self.assertNotIn('increment(0)', (output / 'public_tasks.jsonl').read_text())
                self.assertIn('increment(0)', (output / 'hidden_tests.jsonl').read_text())
                self.assertEqual((output / 'LICENSE').read_text(), 'test license')
                with self.assertRaises(FileExistsError):
                    mbpp.prepare(source, license_file, output, 5, 5)

    def test_hints_require_explicit_public_spec_input(self):
        records = [example(i) for i in list(range(11, 16)) + list(range(601, 606))]
        public, _ = mbpp.build_tasks(records, 5, 5)
        self.assertNotIn('human_hint', public[0])
        with self.assertRaisesRegex(ValueError, 'every selected ID'):
            mbpp.build_tasks(records, 5, 5, hints={})


if __name__ == '__main__':
    unittest.main()

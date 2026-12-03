"""Manufactured schema records test counting only; they are never study results."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from fit_real_model import fit_model, load_fitted_parameters, valid_result
from benchmark import FINAL_GRADING_PROTOCOL, final_grading_provenance


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')


def call(number):
    # This production-shaped object exists only inside TemporaryDirectory.
    # No API call is performed and no file is written under results/.
    return {'requested_model': 'qwen-test-schema', 'model': 'qwen-test-schema-v1',
            'response_id': 'manufactured-response-' + str(number),
            'decoding': {'temperature': 0.2, 'max_tokens': 1024, 'seed': number}}


def version(number, code, visible, parent=None, context='standard', source_call=True):
    result = {'version': number, 'code': code, 'code_sha256': fingerprint(code),
              'parent_version': parent['version'] if parent else None,
              'parent_code_sha256': parent['code_sha256'] if parent else None,
              'action': 'debug' if parent else 'generate',
              'call': call(number) if source_call else None,
              'visible_result': {'passed': visible, 'status': 'completed'}}
    if result['call'] is not None:
        result['call']['code'] = code
    if parent:
        result['repair_context'] = context
    return result


def write_trace(root, relative, versions, labels, kind='independent', parent=None):
    path = root / relative / 'trajectory.json'
    trace = {'experiment_type': 'REAL_QWEN_TRAINING', 'trajectory_kind': kind, 'status': 'collected',
             'split': 'train', 'task_id': 'train/0', 'problem': {'prompt': 'Manufactured test record', 'visible_tests': ['assert manufactured_visible']},
             'requested_model': 'qwen-test-schema',
             'decoding': {'temperature': .2, 'max_tokens': 1024},
             'versions': versions, 'events': []}
    if parent:
        trace['parent_checkpoint'] = parent
    write_json(path, trace)
    grading = {'experiment_type': 'REAL_QWEN_TRAINING_GRADING_ONLY', 'split': 'train', 'status': 'complete',
               'task_id': 'train/0', 'trajectory_sha256': fingerprint(path.read_text()),
               **final_grading_provenance(trace['problem'], 'manufactured hidden suite'),
               'versions': [{'version': i, 'code_sha256': versions[i]['code_sha256'],
                             'result': {'passed': value, 'passes_all_available_assertions': value, 'status': 'completed',
                                        'visible_result': dict(versions[i]['visible_result']),
                                        'withheld_result': {'passed': value or not versions[i]['visible_result']['passed'], 'status': 'completed'}}}
                            for i, value in enumerate(labels)]}
    write_json(path.parent / 'grading.json', grading)
    return path


def collection(root, with_branch=True):
    manifest = {'experiment_type': 'REAL_QWEN_TRAINING_COLLECTION', 'status': 'graded',
                'collection_status': 'complete', 'grading_status': 'complete', 'label_protocol': FINAL_GRADING_PROTOCOL, 'split': 'train', 'task_ids': ['train/0'],
                'primary_target_count': 1, 'completed_primary_count': 1,
                'requested_model': 'qwen-test-schema',
                'decoding': {'temperature': 0.2, 'max_tokens': 1024},
                'split_manifest': {'train_task_ids': ['train/0'], 'eval_task_ids': ['eval/0'],
                                   'benchmark': 'manufactured unit-test schema'},
                'trajectory_paths': ['trajectory000/trajectory.json'] +
                                    (['branches/checkpoint000-branch0/trajectory.json'] if with_branch else []),
                'branch_continuations': 1,
                'selected_checkpoints': []}
    write_json(root / 'manifest.json', manifest)
    first = version(0, 'manufactured bad original', False)
    good = version(1, 'manufactured correct repair', True, first)
    bad = version(2, 'manufactured regression', True, good)
    main = write_trace(root, 'trajectory000', [first, good, bad], [False, True, False])
    if with_branch:
        restored = version(0, good['code'], True, source_call=False)
        restored['action'] = 'restore_checkpoint'
        repeated = version(1, good['code'], True, restored)
        repeated['call'] = call(10)
        repeated['call']['code'] = good['code']
        parent = {'trajectory': 'trajectory000/trajectory.json', 'task_id': 'train/0', 'version': 1,
                  'code_sha256': good['code_sha256']}
        manifest['selected_checkpoints'] = [parent]
        write_json(root / 'manifest.json', manifest)
        write_trace(root, 'branches/checkpoint000-branch0', [restored, repeated],
                    [True, True], 'checkpoint_branch', parent)
    return main


def fit_small_fixture(directories, **options):
    # Only manufactured one-task unit fixtures lower these explicit thresholds.
    # Production defaults remain five training tasks and three tasks per row.
    return fit_model(directories, min_support=1, min_training_tasks=1,
                     min_row_tasks=1, **options)


def five_distinct_task_fixtures(root):
    """Create five temporary records so default support can be checked honestly."""
    directories = []
    task_ids = [f'train/{i}' for i in range(5)]
    for index, task in enumerate(task_ids):
        folder = root / f'run{index}'
        collection(folder)
        manifest_path = folder / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['task_ids'] = [task]
        manifest['split_manifest']['train_task_ids'] = task_ids
        for parent in manifest['selected_checkpoints']:
            parent['task_id'] = task
        write_json(manifest_path, manifest)
        for relative in manifest['trajectory_paths']:
            path = folder / relative
            trace = json.loads(path.read_text())
            trace['task_id'] = task
            if trace.get('parent_checkpoint'):
                trace['parent_checkpoint']['task_id'] = task
            for saved in trace['versions']:
                if saved.get('call'):
                    saved['call']['response_id'] = f'task{index}-' + saved['call']['response_id']
            write_json(path, trace)
            grading_path = path.parent / 'grading.json'
            grading = json.loads(grading_path.read_text())
            grading.update(task_id=task, trajectory_sha256=fingerprint(path.read_text()))
            write_json(grading_path, grading)
        directories.append(folder)
    return directories


class FitRealModelTests(unittest.TestCase):
    def test_rates_count_calls_but_not_inherited_labels_or_repeated_observations(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            collection(root)
            fitted = fit_small_fixture([root])
            counts = fitted['counts']
            self.assertEqual((counts['initial_correct']['successes'], counts['initial_correct']['total']), (0, 1))
            self.assertEqual((counts['repair_success']['successes'], counts['repair_success']['total']), (1, 1))
            # The same-code actual repair counts; its inherited root is not a call.
            self.assertEqual((counts['preserve_correct']['successes'], counts['preserve_correct']['total']), (1, 2))
            self.assertEqual((counts['true_pass']['successes'], counts['true_pass']['total']), (1, 1))
            self.assertEqual((counts['false_pass']['successes'], counts['false_pass']['total']), (1, 2))
            self.assertEqual(fitted['provenance']['unique_task_code_observations'], 3)
            self.assertEqual(fitted['provenance']['actual_model_calls'], 4)
            self.assertAlmostEqual(fitted['parameters']['initial_correct'], 1 / 3)
            self.assertAlmostEqual(fitted['parameters']['repair_success'], 2 / 3)
            self.assertEqual(fitted['parameters']['preserve_correct'], .5)
            self.assertEqual(fitted['parameters']['false_pass'], .5)
            self.assertEqual(fitted['parameters']['true_pass'], 1.0)
            self.assertEqual(fitted['fit_status'], 'minimum_support_met')
            self.assertEqual(fitted['schema_version'], 2)
            self.assertEqual(counts['preserve_correct']['n_tasks'], 1)
            sources = counts['preserve_correct']['by_source']
            self.assertEqual(sources['natural_repair']['total'], 1)
            self.assertEqual(sources['checkpoint_probe_visible_pass']['total'], 1)
            self.assertTrue(fitted['warnings'])
            self.assertGreater(len(fitted['provenance']['source_sha256']), 2)

    def test_loader_checks_holdout_model_settings_and_parameter_allowlist(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            collection(root)
            model_path = root / 'model.json'
            fitted = fit_small_fixture([root])
            write_json(model_path, fitted)
            parameters, metadata = load_fitted_parameters(
                model_path, ['eval/0'], requested_model='qwen-test-schema',
                decoding={'temperature': .2, 'max_tokens': 1024})
            self.assertEqual(set(parameters), {'initial_correct', 'repair_success', 'preserve_correct', 'false_pass', 'true_pass'})
            self.assertEqual(metadata['training_task_ids'], ['train/0'])
            for evaluation in (['train/0'], ['undeclared/0']):
                with self.assertRaises(ValueError):
                    load_fitted_parameters(model_path, evaluation)
            with self.assertRaises(ValueError):
                load_fitted_parameters(model_path, ['eval/0'], requested_model='different-model')
            with self.assertRaises(ValueError):
                load_fitted_parameters(model_path, ['eval/0'], decoding={'temperature': 0, 'max_tokens': 1024})
            fitted['parameters']['human_cost'] = 0
            write_json(model_path, fitted)
            with self.assertRaises(ValueError):
                load_fitted_parameters(model_path, ['eval/0'])

    def test_no_data_and_partial_or_mock_collections_are_refused(self):
        with self.assertRaises(ValueError):
            fit_small_fixture([])
        for change in ({'experiment_type': 'MOCK_QWEN_TRAINING_COLLECTION'},
                       {'split': 'eval'}, {'collection_status': 'error'},
                       {'status': 'collection_complete'}, {'completed_primary_count': 0}):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                collection(root)
                manifest = json.loads((root / 'manifest.json').read_text())
                manifest.update(change)
                write_json(root / 'manifest.json', manifest)
                with self.assertRaises(ValueError):
                    fit_small_fixture([root])

    def test_trace_and_offline_labels_must_match_exact_saved_versions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = collection(root)
            trace = json.loads(path.read_text())
            trace['versions'][0]['code'] = 'changed after hidden grading'
            write_json(path, trace)
            with self.assertRaisesRegex(ValueError, 'changed after offline grading'):
                fit_small_fixture([root])

    def test_mock_responses_and_mixed_decoding_cannot_be_claimed_as_empirical(self):
        for change in ({'model': 'MOCK_NOT_QWEN'}, {'decoding': {'temperature': 1, 'max_tokens': 1024}}):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                path = collection(root, with_branch=False)
                trace = json.loads(path.read_text())
                trace['versions'][1]['call'].update(change)
                write_json(path, trace)
                grading_path = path.parent / 'grading.json'
                grading = json.loads(grading_path.read_text())
                grading['trajectory_sha256'] = fingerprint(path.read_text())
                write_json(grading_path, grading)
                with self.assertRaises(ValueError):
                    fit_small_fixture([root])

    def test_unsupported_hint_repairs_do_not_fill_standard_transition_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = collection(root, with_branch=False)
            trace = json.loads(path.read_text())
            trace['versions'][2]['repair_context'] = 'human_hint'
            write_json(path, trace)
            grading_path = path.parent / 'grading.json'
            grading = json.loads(grading_path.read_text())
            grading['trajectory_sha256'] = fingerprint(path.read_text())
            write_json(grading_path, grading)
            fitted = fit_small_fixture([root])
            self.assertEqual(fitted['counts']['preserve_correct']['total'], 0)
            self.assertIsNone(fitted['parameters']['preserve_correct'])
            self.assertEqual(fitted['fit_status'], 'insufficient_support')
            model_path = root / 'model.json'
            write_json(model_path, fitted)
            with self.assertRaisesRegex(ValueError, 'no observed support'):
                load_fitted_parameters(model_path, ['eval/0'])

    def test_duplicate_input_directory_does_not_double_counts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            collection(root)
            self.assertEqual(fit_small_fixture([root])['counts'], fit_small_fixture([root, root])['counts'])

    def test_invalid_smoothing_and_tampered_parameters_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            collection(root)
            for alpha in (0, -1, float('nan')):
                with self.assertRaises(ValueError):
                    fit_small_fixture([root], alpha=alpha)
            fitted = fit_small_fixture([root])
            fitted['parameters']['repair_success'] = .99
            path = root / 'model.json'
            write_json(path, fitted)
            with self.assertRaisesRegex(ValueError, 'disagrees'):
                load_fitted_parameters(path, ['eval/0'])

    def test_incomplete_grading_and_unlisted_trajectories_are_rejected(self):
        for change in ('grading_running', 'trace_error', 'unlisted_trace', 'wrong_parent_task'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                path = collection(root)
                if change == 'grading_running':
                    target = path.parent / 'grading.json'
                    value = json.loads(target.read_text())
                    value['status'] = 'running'
                    write_json(target, value)
                elif change == 'unlisted_trace':
                    target = root / 'manifest.json'
                    value = json.loads(target.read_text())
                    value['trajectory_paths'] = ['trajectory000/trajectory.json']
                    write_json(target, value)
                else:
                    target = path if change == 'trace_error' else root / 'branches/checkpoint000-branch0/trajectory.json'
                    value = json.loads(target.read_text())
                    if change == 'trace_error':
                        value['status'] = 'error'
                    else:
                        value['parent_checkpoint']['task_id'] = 'different/task'
                    write_json(target, value)
                    grade_path = target.parent / 'grading.json'
                    grading = json.loads(grade_path.read_text())
                    grading['trajectory_sha256'] = fingerprint(target.read_text())
                    write_json(grade_path, grading)
                with self.assertRaises(ValueError):
                    fit_small_fixture([root])

    def test_frozen_split_and_sandbox_metadata_survive_the_model_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            collection(root)
            manifest_path = root / 'manifest.json'
            manifest = json.loads(manifest_path.read_text())
            sandbox = {'image_id': 'sha256:manufactured-unit-test-only', 'execution_seed': 0}
            manifest['metadata'] = {'sandbox': sandbox}
            write_json(manifest_path, manifest)
            fitted = fit_small_fixture([root])
            self.assertEqual(fitted['sandbox'], sandbox)
            path = root / 'model.json'
            write_json(path, fitted)
            _, metadata = load_fitted_parameters(path, ['eval/0'])
            self.assertEqual(metadata['sandbox'], sandbox)
            self.assertEqual(metadata['split_manifest'], manifest['split_manifest'])

    def test_nonzero_rows_from_one_task_do_not_meet_default_support(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            collection(root)
            fitted = fit_model([root])
            self.assertTrue(all(row['total'] > 0 for row in fitted['counts'].values()))
            self.assertEqual(fitted['fit_status'], 'insufficient_support')
            self.assertFalse(fitted['support']['meets_thresholds'])
            path = root / 'model.json'
            write_json(path, fitted)
            with self.assertRaisesRegex(ValueError, 'Insufficient empirical support'):
                load_fitted_parameters(path, ['eval/0'])

    def test_default_support_requires_rows_from_distinct_training_tasks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fitted = fit_model(five_distinct_task_fixtures(root))
            self.assertTrue(fitted['support']['meets_thresholds'])
            self.assertEqual(fitted['support']['independent_training_tasks'], 5)
            self.assertEqual(fitted['counts']['repair_success']['total'], 5)
            self.assertEqual(fitted['counts']['repair_success']['n_tasks'], 5)
            path = root / 'model.json'
            write_json(path, fitted)
            parameters, metadata = load_fitted_parameters(path, ['eval/0'])
            self.assertEqual(parameters['true_pass'], 1.0)
            self.assertEqual(metadata['support']['thresholds']['min_tasks_per_row'], 3)

    def test_loader_recomputes_task_support_instead_of_trusting_ready_flag(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            collection(root)
            fitted = fit_small_fixture([root])
            fitted['support']['thresholds']['min_tasks_per_row'] = 3
            fitted['support']['meets_thresholds'] = True
            path = root / 'model.json'
            write_json(path, fitted)
            with self.assertRaisesRegex(ValueError, 'distinct tasks'):
                load_fitted_parameters(path, ['eval/0'])

    def test_structural_true_pass_is_not_smoothed_or_a_substitute_for_missing_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            collection(root)
            for path in root.rglob('grading.json'):
                grading = json.loads(path.read_text())
                for label in grading['versions']:
                    result = label['result']
                    result.update(passed=False, passes_all_available_assertions=False)
                    result['withheld_result']['passed'] = False
                write_json(path, grading)
            fitted = fit_small_fixture([root])
            self.assertEqual(fitted['counts']['true_pass']['total'], 0)
            self.assertEqual(fitted['parameters']['true_pass'], 1.0)
            self.assertIsNone(fitted['parameters']['preserve_correct'])
            path = root / 'model.json'
            write_json(path, fitted)
            with self.assertRaisesRegex(ValueError, 'no observed support'):
                load_fitted_parameters(path, ['eval/0'])

    def test_old_model_and_label_protocols_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            collection(root)
            fitted = fit_small_fixture([root])
            fitted['schema_version'] = 1
            path = root / 'model.json'
            write_json(path, fitted)
            with self.assertRaisesRegex(ValueError, 'v2'):
                load_fitted_parameters(path, ['eval/0'])
            grading_path = root / 'trajectory000/grading.json'
            grading = json.loads(grading_path.read_text())
            grading.pop('label_protocol')
            write_json(grading_path, grading)
            with self.assertRaisesRegex(ValueError, 'hidden-only'):
                fit_small_fixture([root])

    def test_primary_label_must_match_retained_visible_and_withheld_components(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            collection(root)
            path = root / 'trajectory000/grading.json'
            grading = json.loads(path.read_text())
            # This version failed visibly but passed the withheld-only suite.
            result = grading['versions'][0]['result']
            self.assertFalse(result['visible_result']['passed'])
            self.assertTrue(result['withheld_result']['passed'])
            result.update(passed=True, passes_all_available_assertions=True)
            write_json(path, grading)
            with self.assertRaisesRegex(ValueError, 'AND'):
                fit_small_fixture([root])

    def test_infrastructure_statuses_are_not_training_labels(self):
        for status in ('invalid_output', 'execution_error', 'docker_error'):
            with self.subTest(status=status), self.assertRaises(ValueError):
                valid_result({'passed': False, 'status': status})
        for status in ('completed', 'timeout', 'output_limit', 'memory_limit', 'cpu_limit'):
            with self.subTest(status=status):
                self.assertFalse(valid_result({'passed': False, 'status': status}))


if __name__ == '__main__':
    unittest.main()

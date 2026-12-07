"""Small temporary records for the offline export audit; no model/grader runs."""
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from repro.analysis.final_audit import audit_run, check_episodes, PROBE


def settings():
    return {'policies': ['submit_untested', 'pomdp'], 'give_up': [0, 25, 50],
            'repeats': 1, 'human_cost': 1.3, 'max_actions': 7, 'max_repairs': 3,
            'min_support': 1}


def folds():
    return {'fold_of_problem': {'problem0': 0, 'problem1': 1},
            'problem_of_task': {'task0': 'problem0', 'task1': 'problem1'},
            'public_sha256': 'a' * 64}


def rows():
    result = []
    for task in ('task0', 'task1'):
        for policy in settings()['policies']:
            for price in settings()['give_up']:
                result.append({'task_id': task, 'problem_id': task.replace('task', 'problem'),
                               'fold': int(task[-1]), 'repeat': 0, 'policy': policy,
                               'give_up_penalty': price, 'human_cost': 1.3,
                               'actions': ['submit'], 'tests_passed': [],
                               'versions': [{'kind': 'generate', 'parent': None,
                                             'correct': True, 'visible_passed': True}],
                               'final_version': 0, 'initial_correct': True,
                               'correct': True, 'submitted': True,
                               'action_cost': 0, 'utility': 50,
                               'n_test': 0, 'n_debug': 0, 'n_resample': 0,
                               'n_rollback': 0, 'n_ask': 0})
    return result


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def write_run(root):
    mapping = folds()
    fold_path = root / 'tasks/folds_fixture.json'
    write_json(fold_path, mapping)
    split_path = root / 'tasks/split_manifest_fixture.json'
    write_json(split_path, {'public_sha256': mapping['public_sha256']})
    write_json(root / 'config.json', {'id': 'UNIT_ONLY', 'git': {'commit': 'fixture'},
                                    'status': 'pilot', 'hyperparameters': settings(),
                                    'data': {'split_manifest_sha256': {
                                        'fixture': hashlib.sha256(split_path.read_bytes()).hexdigest()}}})
    path = root / 'eval/episodes_fixture.jsonl.gz'
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'wt') as handle:
        for row in rows():
            handle.write(json.dumps(row) + '\n')
    for fold in (0, 1):
        counts = {'initial_correct': [1, 1], 'plain_1': [0, 1]}
        write_json(root / f'fit_fixture/fold_{fold}.json', {
            'fold': fold, 'train_problems': [f'problem{1 - fold}'],
            'held_out_problems': [f'problem{fold}'], 'n_train_tasks': 1,
            'n_train_tasks_without_rule_episodes': 0,
            'tasks_public_sha256': mapping['public_sha256'],
            'folds_sha256': hashlib.sha256(fold_path.read_bytes()).hexdigest(),
            'counts': counts, 'rates': {'initial_correct': 2 / 3, 'plain': [1 / 3]},
            'thin_support': {}})


class FinalAuditTests(unittest.TestCase):
    def test_valid_export_has_no_failures_and_does_not_change_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_run(root)
            before = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*') if p.is_file()}
            report = audit_run(root)
            self.assertEqual(report['failed_invariants'], 0)
            self.assertFalse(report['errors'])
            self.assertEqual(report['raw_tapes']['status'], 'not_available')
            self.assertEqual(report['datasets']['fixture']['rows'], 12)
            self.assertEqual(report['datasets']['fixture']['n_problems'], 2)
            for name, contents in before.items():
                self.assertEqual((root / name).read_bytes(), contents)
                self.assertEqual(report['input_sha256'][name], hashlib.sha256(contents).hexdigest())

    def test_duplicates_and_missing_whole_policy_are_detected(self):
        duplicate = rows()
        duplicate.append(deepcopy(duplicate[0]))
        self.assertEqual(check_episodes(duplicate, folds(), settings())['checks']['duplicate_keys']['violations'], 1)
        missing = [r for r in rows() if r['policy'] != 'pomdp']
        self.assertEqual(check_episodes(missing, folds(), settings())['checks']['coverage']['violations'], 6)

    def test_pair_and_fold_errors_are_not_hidden_by_complete_counts(self):
        data = rows()
        data[0]['initial_correct'] = False
        data[1]['fold'] = 1
        checked = check_episodes(data, folds(), settings())['checks']
        self.assertGreater(checked['paired_initials']['violations'], 0)
        self.assertEqual(checked['fold_mapping']['violations'], 1)

    def test_question_call_is_priced_but_outside_code_call_budget(self):
        data = rows()
        row = data[0]
        row.update(actions=['test', 'ask', 'debug', 'debug', 'debug', 'submit'],
                   tests_passed=[True], n_test=1, n_ask=1, n_debug=3,
                   final_version=3, action_cost=26.5, utility=23.5)
        row['versions'] += [{'kind': 'repair', 'parent': i, 'correct': True, 'visible_passed': True}
                            for i in range(3)]
        checked = check_episodes(data, folds(), settings())
        self.assertEqual(checked['checks']['budgets']['violations'], 0)
        self.assertEqual(checked['checks']['costs_and_utility']['violations'], 0)
        self.assertEqual(checked['budget_definition']['rows_above_cap_if_question_calls_are_included'], 1)
        # A fourth actual repair/resample exceeds the declared code-call cap.
        row['n_debug'] = 4
        self.assertGreater(check_episodes(data, folds(), settings())['checks']['budgets']['violations'], 0)

    def test_wrong_utility_and_visible_failing_correctness_are_rejected(self):
        data = rows()
        data[0]['utility'] = 49
        data[1]['versions'][0]['visible_passed'] = False
        checked = check_episodes(data, folds(), settings())['checks']
        self.assertEqual(checked['costs_and_utility']['violations'], 1)
        self.assertEqual(checked['correctness']['violations'], 1)

    def test_fit_leakage_and_stale_source_hash_have_actionable_flags(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_run(root)
            path = root / 'fit_fixture/fold_0.json'
            model = json.loads(path.read_text())
            model['train_problems'].append('problem0')
            model['folds_sha256'] = 'b' * 64
            write_json(path, model)
            checked = audit_run(root)['datasets']['fixture']['checks']
            self.assertEqual(checked['fit_exclusion']['violations'], 1)
            self.assertEqual(checked['input_hashes']['violations'], 1)

    def test_corrupt_summary_point_mean_and_interval_are_flagged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_run(root)
            write_json(root / 'eval/summary_fixture.json', {
                'n_problems': 2, 'bootstrap': 10000, 'seed': 238,
                'settings': [{'give_up_penalty': 0, 'policies': {'pomdp': {
                    'n_episodes': 2, 'utility': {'mean': 99, 'lo': 1, 'hi': 2}}}}]})
            checked = audit_run(root)['datasets']['fixture']['checks']
            self.assertEqual(checked['summary_means']['violations'], 1)
            self.assertEqual(checked['summary_intervals']['violations'], 1)

    def test_malformed_row_cannot_appear_as_a_clean_export(self):
        data = rows()
        data[0]['correct'] = None
        checked = check_episodes(data, folds(), settings())
        self.assertEqual(checked['checks']['schema']['violations'], 1)
        self.assertGreater(checked['checks']['coverage']['violations'], 0)

    def test_missing_calibration_probe_is_not_hidden_by_complete_policy_coverage(self):
        plan = settings()
        plan['probe_repeats'] = 1
        checked = check_episodes(rows(), folds(), plan)
        self.assertGreater(checked['checks']['coverage']['violations'], 0)
        self.assertEqual(checked['probe_coverage']['expected_rows'], 6)
        self.assertEqual(checked['probe_rows'], 0)
        data = rows()
        for task in ('task0', 'task1'):
            for price in plan['give_up']:
                probe = deepcopy(next(r for r in data if r['task_id'] == task and r['give_up_penalty'] == price))
                probe['policy'] = PROBE
                data.append(probe)
        self.assertEqual(check_episodes(data, folds(), plan)['checks']['coverage']['violations'], 0)


if __name__ == '__main__':
    unittest.main()

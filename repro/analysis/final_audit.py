"""Check saved E1 exports without calling a model or executing candidate code.

Usage (from the repository root):
  python -m repro.analysis.final_audit --run-dir <R5 run> --out <new A run>/eval/audit.json

The audit checks exported labels, accounting, coverage and cross-fitting. It cannot
regrade programs or verify prompt/call ancestry when the raw tapes are unavailable.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path

POLICIES = ('submit_untested', 'test_only', 'fixed_retry', 'fixed_escalation',
            'always_ask', 'fixed_resample', 'one_step_voi', 'pomdp',
            'pomdp_no_ask', 'pomdp_no_resample', 'pomdp_no_rollback', 'pomdp_constant')
PROBE = 'probe_repair_pass'
ACTIONS = ('test', 'debug', 'resample', 'rollback', 'ask', 'submit', 'give_up')
# Published E1 costs in paper units. These are utility weights, not API invoices.
COSTS = {'reward': 100.0, 'submit': 50.0, 'test': 2.0, 'code_call': 4.5,
         'rollback': 2.75, 'question_call': 4.5, 'human_scale': 5.0}
CHECKS = ('schema', 'duplicate_keys', 'coverage', 'paired_initials', 'fold_mapping',
          'action_counts', 'budgets', 'correctness', 'costs_and_utility',
          'fit_exclusion', 'fit_counts_and_rates', 'input_hashes', 'summary_means', 'summary_intervals')


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def new_checks():
    return {name: {'status': 'pass', 'violations': 0, 'examples': []} for name in CHECKS}


def flag(checks, name, detail):
    item = checks[name]
    item['status'] = 'fail'
    item['violations'] += 1
    if len(item['examples']) < 5:
        item['examples'].append(detail)


def close(first, second, tolerance=1e-8):
    return finite_number(first) and finite_number(second) and abs(first - second) <= tolerance


def input_name(path, base):
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.name


def read_input(path, sources, base, compressed=False):
    raw = path.read_bytes()
    sources[input_name(path, base)] = hashlib.sha256(raw).hexdigest()
    if compressed:
        return [json.loads(line) for line in gzip.decompress(raw).decode('utf-8').splitlines() if line.strip()]
    return json.loads(raw)


def episode_values(row):
    return {'utility': row['utility'], 'correct_submitted': float(row['correct'] and row['submitted']),
            'submitted': float(row['submitted']), 'action_cost': row['action_cost'],
            **{f'n_{action}': row[f'n_{action}'] for action in ACTIONS[:5]}}


def check_episodes(rows, folds, settings, dataset=None):
    """Check row-level invariants and expected E1 policy/task/repeat coverage."""
    checks = new_checks()
    keys, pair_initials, coverage = set(), {}, Counter()
    policies = tuple(settings.get('policies', POLICIES))
    prices = settings['give_up']
    repeats = settings['repeats']
    human_cost = settings['human_cost']
    by_problem = defaultdict(list)
    expected_tasks = folds['problem_of_task']
    question_over = 0
    valid_rows = 0
    probe_rows = 0
    required = ('task_id', 'problem_id', 'fold', 'repeat', 'policy', 'give_up_penalty',
                'human_cost', 'actions', 'tests_passed', 'versions', 'final_version',
                'initial_correct', 'correct', 'submitted', 'action_cost', 'utility')
    for number, row in enumerate(rows):
        if not isinstance(row, dict) or any(key not in row for key in required):
            flag(checks, 'schema', {'row': number, 'reason': 'missing required fields'})
            continue
        task, policy = row['task_id'], row['policy']
        example = {'task_id': task, 'repeat': row['repeat'], 'policy': policy,
                   'give_up_penalty': row['give_up_penalty']}
        counts = [row.get(f'n_{a}') for a in ACTIONS[:5]]
        numbers = [row['give_up_penalty'], row['human_cost'], row['action_cost'], row['utility']]
        if (not isinstance(task, str) or type(row['repeat']) is not int
                or any(type(n) is not int or n < 0 for n in counts)
                or any(not finite_number(n) for n in numbers)
                or any(type(row[name]) is not bool for name in ('initial_correct', 'correct', 'submitted'))
                or not isinstance(row['actions'], list) or not row['actions']
                or any(not isinstance(a, str) or a not in ACTIONS for a in row['actions'])
                or not isinstance(row['versions'], list) or not row['versions']
                or not isinstance(row['tests_passed'], list)):
            flag(checks, 'schema', example)
            continue
        versions = row['versions']
        if any(not isinstance(v, dict) or type(v.get('correct')) is not bool
               or type(v.get('visible_passed')) is not bool for v in versions):
            flag(checks, 'schema', {**example, 'reason': 'missing explicit per-version labels'})
            continue
        valid_rows += 1
        key = (task, row['repeat'], policy, row['give_up_penalty'], row['human_cost'])
        if key in keys:
            flag(checks, 'duplicate_keys', example)
        keys.add(key)
        coverage[(policy, row['give_up_penalty'])] += 1
        if (policy not in policies + (PROBE,) or row['give_up_penalty'] not in prices
                or not close(row['human_cost'], human_cost) or task not in expected_tasks
                or not 0 <= row['repeat'] < repeats):
            flag(checks, 'coverage', {**example, 'reason': 'unexpected policy, price, task, repeat or human cost'})
        problem = expected_tasks.get(task)
        if (problem != row['problem_id'] or row['fold'] != folds['fold_of_problem'].get(problem)):
            flag(checks, 'fold_mapping', example)
        pair = (task, row['repeat'])
        initial = (row['initial_correct'], versions[0]['visible_passed'])
        if pair in pair_initials and pair_initials[pair] != initial:
            flag(checks, 'paired_initials', example)
        pair_initials[pair] = initial
        actions = Counter(row['actions'])
        final = row['actions'][-1]
        if (final not in ('submit', 'give_up') or actions['submit'] + actions['give_up'] != 1
                or row['submitted'] != (final == 'submit')
                or any(row[f'n_{a}'] != actions[a] for a in ACTIONS[:5])
                or len(row['tests_passed']) != row['n_test']
                or any(type(passed) is not bool for passed in row['tests_passed'])
                or len(versions) != 1 + row['n_debug'] + row['n_resample']):
            flag(checks, 'action_counts', example)
        if (len(row['actions']) - 1 > settings['max_actions']
                or row['n_debug'] + row['n_resample'] > settings['max_repairs']
                or row['n_ask'] > 1 or row['n_rollback'] > 1):
            flag(checks, 'budgets', example)
        if row['n_debug'] + row['n_resample'] + row['n_ask'] > settings['max_repairs']:
            question_over += 1
        final_version = row['final_version']
        if (type(final_version) is not int or not 0 <= final_version < len(versions)
                or row['initial_correct'] != versions[0]['correct']
                or any(v['correct'] and not v['visible_passed'] for v in versions)):
            flag(checks, 'correctness', example)
        elif row['correct'] != versions[final_version]['correct']:
            flag(checks, 'correctness', {**example, 'reason': 'final label differs from final version'})
        spent = (COSTS['test'] * row['n_test'] + COSTS['code_call'] * (row['n_debug'] + row['n_resample'])
                 + COSTS['rollback'] * row['n_rollback']
                 + (COSTS['human_scale'] * row['human_cost'] + COSTS['question_call']) * row['n_ask'])
        utility = (COSTS['reward'] * (row['correct'] and row['submitted'])
                   - COSTS['submit'] * row['submitted']
                   - row['give_up_penalty'] * (not row['submitted']) - spent)
        if not close(spent, row['action_cost']) or not close(utility, row['utility']):
            flag(checks, 'costs_and_utility', {**example, 'expected_cost': spent, 'expected_utility': utility})
        if policy == PROBE:
            probe_rows += 1
        else:
            by_problem[(row['give_up_penalty'], policy, row['problem_id'])].append(episode_values(row))
    # A missing whole policy must be detected, even if every remaining pair is complete.
    for task in expected_tasks:
        for repeat in range(repeats):
            for policy in policies:
                for price in prices:
                    if (task, repeat, policy, price, human_cost) not in keys:
                        flag(checks, 'coverage', {'task_id': task, 'repeat': repeat, 'policy': policy,
                                                  'give_up_penalty': price, 'reason': 'missing episode'})
    probe_repeats = settings.get('probe_repeats')
    if probe_repeats == '1 on HumanEvalComm, 3 on LCB':
        probe_repeats = 1 if dataset == 'hec' else 3 if dataset and dataset.startswith('lcb') else None
    probe_coverage = {'status': 'not_checked', 'reason': 'Probe-repeat plan is not a recognized integer or R5 declaration.'}
    if type(probe_repeats) is int and 0 <= probe_repeats <= repeats:
        for task in expected_tasks:
            for repeat in range(probe_repeats):
                for price in prices:
                    if (task, repeat, PROBE, price, human_cost) not in keys:
                        flag(checks, 'coverage', {'task_id': task, 'repeat': repeat, 'policy': PROBE,
                                                  'give_up_penalty': price, 'reason': 'missing planned probe'})
        expected = len(expected_tasks) * probe_repeats * len(prices)
        if probe_rows != expected:
            flag(checks, 'coverage', {'policy': PROBE, 'actual': probe_rows, 'expected': expected})
        probe_coverage = {'status': 'checked', 'planned_repeat_count': probe_repeats, 'expected_rows': expected}
    means = {}
    for price in prices:
        means[str(price)] = {}
        for policy in policies:
            parts = [part for (g, p, _), part in by_problem.items() if g == price and p == policy]
            if parts:
                means[str(price)][policy] = {
                    name: sum(sum(row[name] for row in part) / len(part) for part in parts) / len(parts)
                    for name in parts[0][0]}
    return {'checks': checks, 'rows': len(rows), 'valid_rows': valid_rows,
            'n_tasks': len({task for task, _ in pair_initials}),
            'n_problems': len({folds['problem_of_task'].get(task) for task, _ in pair_initials}),
            'task_repeat_pairs': len(pair_initials), 'probe_rows': probe_rows,
            'probe_coverage': probe_coverage,
            'policy_price_rows': len(rows) - probe_rows,
            'rows_by_policy_price': {f'{p}@{g:g}': n for (p, g), n in sorted(coverage.items())},
            'cost_vector': COSTS,
            'budget_definition': {'max_nonterminal_actions': settings['max_actions'],
                                  'max_code_calls_after_initial': settings['max_repairs'],
                                  'code_call_actions': ['debug', 'resample'],
                                  'ask_question_calls_consume_code_call_budget': False,
                                  'rows_above_cap_if_question_calls_are_included': question_over},
            'problem_weighted_means': means}


def check_fits(run_dir, dataset, folds, config, checks, sources, base):
    """Verify saved fold exclusions, hashes, raw support and Beta-smoothed rates."""
    split_path = run_dir / 'tasks' / f'split_manifest_{dataset}.json'
    split = read_input(split_path, sources, base)
    expected_hash = config.get('data', {}).get('split_manifest_sha256', {}).get(dataset)
    if expected_hash and sources[input_name(split_path, base)] != expected_hash:
        flag(checks, 'input_hashes', {'file': split_path.name, 'reason': 'config split hash differs'})
    if folds.get('public_sha256') != split.get('public_sha256'):
        flag(checks, 'input_hashes', {'dataset': dataset, 'reason': 'fold and split public hashes differ'})
    models = []
    for fold in sorted(set(folds['fold_of_problem'].values())):
        path = run_dir / f'fit_{dataset}' / f'fold_{fold}.json'
        fit = read_input(path, sources, base)
        train = {p for p, f in folds['fold_of_problem'].items() if f != fold}
        held = set(folds['fold_of_problem']) - train
        if (fit.get('fold') != fold or set(fit.get('train_problems', [])) != train
                or set(fit.get('held_out_problems', [])) != held):
            flag(checks, 'fit_exclusion', {'fold': fold, 'reason': 'train/held-out sets are not the fold complement'})
        task_count = sum(p in train for p in folds['problem_of_task'].values())
        if fit.get('n_train_tasks') != task_count or fit.get('n_train_tasks_without_rule_episodes') != 0:
            flag(checks, 'fit_exclusion', {'fold': fold, 'reason': 'training task coverage differs'})
        folds_key = input_name(run_dir / 'tasks' / f'folds_{dataset}.json', base)
        if fit.get('folds_sha256') != sources[folds_key] or fit.get('tasks_public_sha256') != folds.get('public_sha256'):
            flag(checks, 'input_hashes', {'fold': fold, 'reason': 'fit input hashes differ'})
        counts, rates = fit.get('counts', {}), fit.get('rates', {})
        denominators = []
        for name, pair in counts.items():
            if (not isinstance(pair, list) or len(pair) != 2 or any(type(n) is not int for n in pair)
                    or not 0 <= pair[0] <= pair[1]):
                flag(checks, 'fit_counts_and_rates', {'fold': fold, 'rate': name, 'reason': 'invalid counts'})
                continue
            if name != 'retry_unchanged':
                denominators.append(pair[1])
                if pair[1] < config['hyperparameters'].get('min_support', 30):
                    flag(checks, 'fit_counts_and_rates', {'fold': fold, 'rate': name, 'reason': 'below declared raw support'})
            if name in rates and not close(rates[name], (pair[0] + 1) / (pair[1] + 2)):
                flag(checks, 'fit_counts_and_rates', {'fold': fold, 'rate': name, 'reason': 'rate differs from counts'})
        for index, estimate in enumerate(rates.get('plain', []), 1):
            pair = counts.get(f'plain_{index}')
            if pair is None or not close(estimate, (pair[0] + 1) / (pair[1] + 2)):
                flag(checks, 'fit_counts_and_rates', {'fold': fold, 'rate': f'plain_{index}', 'reason': 'rate differs from counts'})
        if fit.get('thin_support'):
            flag(checks, 'fit_counts_and_rates', {'fold': fold, 'reason': 'fit reports thin support'})
        models.append({'fold': fold, 'training_problems': len(train), 'held_out_problems': len(held),
                       'training_tasks': task_count, 'minimum_raw_denominator': min(denominators) if denominators else None})
    return models


def check_summary(summary, report):
    """Check stored point estimates and interval structure; do not rerun bootstrap."""
    checks = report['checks']
    if summary.get('n_problems') != report['n_problems']:
        flag(checks, 'summary_means', {'reason': 'summary problem count differs'})
    for setting in summary.get('settings', []):
        price = setting['give_up_penalty']
        means = report['problem_weighted_means'].get(str(int(price)) if float(price).is_integer() else str(price), {})
        # Config may serialize prices as integers or floats; compare numerically.
        if not means:
            means = next((v for k, v in report['problem_weighted_means'].items() if float(k) == price), {})
        for policy, metrics in setting.get('policies', {}).items():
            for measure, interval in metrics.items():
                if measure == 'n_episodes':
                    expected = report['rows_by_policy_price'].get(f'{policy}@{price:g}', 0)
                    if interval != expected:
                        flag(checks, 'summary_means', {'policy': policy, 'price': price, 'reason': 'episode count differs'})
                    continue
                if measure in means.get(policy, {}) and not close(interval['mean'], means[policy][measure], 0.000051):
                    flag(checks, 'summary_means', {'policy': policy, 'price': price, 'measure': measure})
                if (not all(finite_number(interval.get(k)) for k in ('mean', 'lo', 'hi'))
                        or not interval['lo'] <= interval['mean'] <= interval['hi']):
                    flag(checks, 'summary_intervals', {'policy': policy, 'price': price, 'measure': measure})
    return {'stored_bootstrap_resamples': summary.get('bootstrap'), 'stored_seed': summary.get('seed'),
            'scope': 'Stored interval structure and exported point means checked; bootstrap draws and comparator selection not rerun.'}


def audit_run(run_dir):
    """Audit existing exports only. The returned report contains no task text/code."""
    run_dir = Path(run_dir).resolve()
    base = next((p for p in run_dir.parents if (p / 'repro' / 'analysis').is_dir()), run_dir)
    sources = {}
    config = read_input(run_dir / 'config.json', sources, base)
    report = {'kind': 'e1_export_integrity_audit_v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'run': input_name(run_dir, base), 'run_id': config.get('id'),
              'recorded_execution_commit': config.get('git', {}).get('commit'),
              'recorded_run_status': config.get('status'), 'datasets': {}, 'errors': [],
              'scope': 'Read-only saved-export checks; no model calls, grader runs, or candidate-code execution.'}
    files = sorted((run_dir / 'eval').glob('episodes_*.jsonl.gz'))
    if not files:
        report['errors'].append('No compressed episode exports were found.')
    for path in files:
        dataset = path.name[len('episodes_'):-len('.jsonl.gz')]
        try:
            rows = read_input(path, sources, base, compressed=True)
            folds = read_input(run_dir / 'tasks' / f'folds_{dataset}.json', sources, base)
            result = check_episodes(rows, folds, config['hyperparameters'], dataset)
            result['fits'] = check_fits(run_dir, dataset, folds, config, result['checks'], sources, base)
            summary_path = run_dir / 'eval' / f'summary_{dataset}.json'
            if summary_path.exists():
                result['uncertainty_check'] = check_summary(read_input(summary_path, sources, base), result)
            else:
                result['uncertainty_check'] = {'status': 'not_available', 'reason': 'No saved summary JSON.'}
            report['datasets'][dataset] = result
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            report['errors'].append(f'{dataset}: {type(error).__name__}: {error}')
    tape_dirs = [p for p in run_dir.rglob('*') if p.is_dir() and p.name in ('tape', 'tapes')]
    report['raw_tapes'] = {'status': 'not_checked' if tape_dirs else 'not_available',
                           'reason': 'This audit does not execute or regrade raw tapes.' if tape_dirs else
                           'No raw tape directories in this run snapshot; prompt/call/code ancestry and regrading need existing artifacts downloaded.'}
    report['limitations'] = [
        'Budget counts debug/resample code calls; ASK question and simulated-user calls are outside that cap.',
        'Row counts include policy reuse and repricing; they are not counts of distinct paid model calls.',
        'Raw candidate correctness, actual token/dollar expenditure, runtime commit and model weights are not independently verified here.',
        'A successful export audit is not the required independent owner sign-off or approval of modelling changes.',
    ]
    sources[input_name(Path(__file__), base)] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report['input_sha256'] = sources
    failures = sum(item['violations'] for d in report['datasets'].values() for item in d['checks'].values())
    report['failed_invariants'] = failures
    report['status'] = 'fail' if failures or report['errors'] else 'pass_with_provenance_gaps'
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new output path; audit reports are not overwritten.')
    report = audit_run(args.run_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f"{report['status']}: {len(report['datasets'])} datasets; {report['failed_invariants']} invariant failures")
    print('Raw tapes:', report['raw_tapes']['status'])
    raise SystemExit(1 if report['status'] == 'fail' else 0)


if __name__ == '__main__':
    main()

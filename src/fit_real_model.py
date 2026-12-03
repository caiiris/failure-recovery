"""Estimate recovery probabilities from completed training runs.

Uses offline grades and excludes evaluation tasks."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

from benchmark import FINAL_GRADING_PROTOCOL

ESTIMATED_FIELDS = ('initial_correct', 'repair_success', 'preserve_correct', 'false_pass')
LEARNED_FIELDS = ESTIMATED_FIELDS + ('true_pass',)
MODEL_TYPE = 'FITTED_FROM_REAL_QWEN_TRAINING'
MODEL_SCHEMA_VERSION = 2


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hash(code):
    return hashlib.sha256(code.encode()).hexdigest()


def read_json(path):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    require(isinstance(value, dict), f'Expected a JSON object: {path}')
    return value


def valid_result(result):
    require(isinstance(result, dict) and type(result.get('passed')) is bool,
            'Every visible and hidden result needs a Boolean passed label.')
    require(result.get('status') in ('completed', 'timeout', 'output_limit',
                                     'memory_limit', 'cpu_limit'),
            'Infrastructure errors and unknown execution statuses cannot be correctness labels.')
    return result['passed']


def valid_primary_result(result):
    """The primary label is the AND of two retained offline outcomes."""
    passed = valid_result(result)
    require(result['status'] == 'completed', 'The offline grading procedure did not finish.')
    visible = valid_result(result.get('visible_result'))
    withheld = valid_result(result.get('withheld_result'))
    require(passed == (visible and withheld)
            and type(result.get('passes_all_available_assertions')) is bool
            and result['passes_all_available_assertions'] == passed,
            'Primary correctness must equal visible_pass AND withheld_pass.')
    return passed


def validate_manifest(manifest):
    require(manifest.get('experiment_type') == 'REAL_QWEN_TRAINING_COLLECTION',
            'Fit only actual Qwen training collections, never mocks or simulations.')
    require(manifest.get('status') == 'graded' and manifest.get('collection_status') == 'complete'
            and manifest.get('grading_status') == 'complete',
            'Collection and offline grading must both be complete; partial studies are refused.')
    require(manifest.get('split') == 'train', 'Evaluation data cannot be fitted.')
    require(manifest.get('label_protocol') == FINAL_GRADING_PROTOCOL,
            'Old or missing grading protocol: explicitly regrade using visible and withheld tests.')
    split = manifest.get('split_manifest', {})
    train, evaluation = split.get('train_task_ids'), split.get('eval_task_ids')
    require(isinstance(train, list) and isinstance(evaluation, list),
            'A predeclared train/eval split manifest is required.')
    require(all(isinstance(item, str) for item in train + evaluation), 'Task IDs must be text.')
    require(len(train) == len(set(train)) and len(evaluation) == len(set(evaluation)),
            'Split task IDs must be unique.')
    require(not set(train) & set(evaluation), 'Train/eval task IDs overlap.')
    if split.get('public_sha256'):
        require(manifest.get('metadata', {}).get('tasks_sha256') == split['public_sha256'],
                'Collected public tasks differ from the frozen dataset fingerprint.')
    if split.get('hidden_sha256'):
        require(manifest.get('hidden_file_sha256') == split['hidden_sha256'],
                'Offline grading used a different frozen hidden-test file.')
    tasks = manifest.get('task_ids')
    require(isinstance(tasks, list) and tasks and set(tasks) <= set(train),
            'Collected task IDs must belong only to the training split.')
    require(len(tasks) == len(set(tasks)), 'Collected task IDs must be unique.')
    model = manifest.get('requested_model')
    require(isinstance(model, str) and model.strip(), 'Requested model is missing.')
    require(not any(word in model.lower() for word in ('mock', 'synthetic', 'simulation')),
            'Mock or simulation models cannot supply empirical estimates.')
    decoding = manifest.get('decoding')
    require(isinstance(decoding, dict) and {'temperature', 'max_tokens'} <= set(decoding),
            'Record decoding settings before fitting.')


def load_trajectory(path, manifest):
    trace = read_json(path)
    require(trace.get('experiment_type') == 'REAL_QWEN_TRAINING',
            'A training collection contains a mock, simulation, or nontraining trace.')
    require(trace.get('status') == 'collected', 'Every trajectory must have stopped collection successfully.')
    require(trace.get('requested_model') == manifest['requested_model']
            and trace.get('decoding') == manifest['decoding'],
            'Trajectory model and decoding must match the collection manifest.')
    task = trace.get('task_id')
    require(trace.get('split') == 'train' and task in manifest['task_ids'],
            'Every trajectory must be from a declared training task.')
    require(trace.get('trajectory_kind') in ('independent', 'checkpoint_branch'),
            'Unknown training trajectory kind.')
    grading_path = path.parent / 'grading.json'
    grading = read_json(grading_path)
    require(grading.get('experiment_type') == 'REAL_QWEN_TRAINING_GRADING_ONLY'
            and grading.get('split') == 'train' and grading.get('task_id') == task,
            'Separate, matching training-only offline labels are required.')
    require(grading.get('status') == 'complete', 'Every saved trajectory must be completely graded.')
    require(grading.get('label_protocol') == FINAL_GRADING_PROTOCOL,
            'Old hidden-only labels cannot calibrate the visible-and-withheld model.')
    require(grading.get('primary_outcome') == 'passes_all_available_assertions'
            and grading.get('correctness_definition') == 'passes_visible_and_withheld_tests',
            'Offline grading must use the predeclared primary correctness definition.')
    visible_tests = trace.get('problem', {}).get('visible_tests')
    require(isinstance(visible_tests, list) and visible_tests
            and all(isinstance(test, str) for test in visible_tests),
            'The exact public visible tests are required for grading provenance.')
    require(grading.get('visible_tests_sha256') == code_hash('\n'.join(visible_tests)),
            'Offline labels used different visible tests.')
    require(isinstance(grading.get('final_tests_sha256'), str)
            and len(grading['final_tests_sha256']) == 64, 'Combined grading-suite fingerprint is missing.')
    require(grading.get('trajectory_sha256') == file_hash(path),
            'The trajectory changed after offline grading.')
    require(isinstance(grading.get('hidden_tests_sha256'), str)
            and len(grading['hidden_tests_sha256']) == 64, 'Hidden test fingerprint is missing.')
    versions = trace.get('versions')
    labels = grading.get('versions')
    require(isinstance(versions, list) and versions and isinstance(labels, list),
            'Saved versions and their offline labels are required.')
    require([v.get('version') for v in versions] == list(range(len(versions))),
            'Versions must have unique consecutive integer IDs.')
    require(len(labels) == len(versions), 'Every saved version needs an offline label.')
    by_version = {row['version']: row for row in labels}
    require(set(by_version) == set(range(len(versions))), 'Offline version labels are incomplete.')
    for version in versions:
        require(isinstance(version.get('code'), str), 'Each version needs its actual saved code.')
        fingerprint = code_hash(version['code'])
        require(version.get('code_sha256') == fingerprint, 'Saved code fingerprint disagrees.')
        label = by_version[version['version']]
        require(label.get('code_sha256') == fingerprint, 'Offline grading used a different code version.')
        observed = valid_result(version.get('visible_result'))
        correct = valid_primary_result(label.get('result'))
        require(label['result']['visible_result']['passed'] == observed,
                'Offline visible result disagrees with collected evidence; deterministic labels are inconsistent.')
        require(not correct or observed,
                'Full-suite correct code failed its recorded visible tests; deterministic labels disagree.')
    return {'trace': trace, 'labels': by_version, 'grading': grading,
            'path': path, 'grading_path': grading_path}


def load_training_run(directory):
    root = Path(directory).resolve()
    manifest_path = root / 'manifest.json'
    manifest = read_json(manifest_path)
    validate_manifest(manifest)
    paths = sorted(root.rglob('trajectory.json'))
    require(paths, 'No actual training trajectories were found.')
    require(all(path.resolve().is_relative_to(root) for path in paths),
            'Training sources must stay inside their collection directory.')
    declared = manifest.get('trajectory_paths')
    require(isinstance(declared, list) and all(isinstance(name, str) for name in declared)
            and len(declared) == len(set(declared)), 'Declare each training trajectory exactly once.')
    require({(root / name).resolve() for name in declared} == {path.resolve() for path in paths},
            'Declared and discovered training trajectories disagree.')
    entries = [load_trajectory(path, manifest) for path in paths]
    independent = [e for e in entries if e['trace']['trajectory_kind'] == 'independent']
    target = manifest.get('primary_target_count')
    require(type(target) is int and target > 0 and target == manifest.get('completed_primary_count')
            and target == len(independent), 'Incomplete or substituted primary training tasks are refused.')
    require({e['trace']['task_id'] for e in independent} == set(manifest['task_ids']),
            'Every declared training task needs its independent initial generation.')
    selected = manifest.get('selected_checkpoints')
    continuations = manifest.get('branch_continuations')
    require(isinstance(selected, list) and type(continuations) is int and continuations > 0,
            'A predeclared checkpoint continuation plan is required.')
    parent_keys = [(p.get('trajectory'), p.get('task_id'), p.get('version'), p.get('code_sha256'))
                   for p in selected]
    require(len(parent_keys) == len(set(parent_keys)), 'Selected checkpoints must be unique.')
    branch_counts = dict.fromkeys(parent_keys, 0)
    by_path = {entry['path'].resolve(): entry for entry in entries}
    for entry in entries:
        trace = entry['trace']
        first = trace['versions'][0]
        if trace['trajectory_kind'] == 'independent':
            require(first.get('action') == 'generate' and isinstance(first.get('call'), dict),
                    'Independent roots must contain an actual initial generation.')
            continue
        parent = trace.get('parent_checkpoint', {})
        parent_key = tuple(parent.get(key) for key in ('trajectory', 'task_id', 'version', 'code_sha256'))
        require(parent_key in branch_counts, 'A branch was not in the predeclared checkpoint plan.')
        branch_counts[parent_key] += 1
        require(len(trace['versions']) >= 2, 'Every planned branch must contain an actual repair continuation.')
        parent_name = parent.get('trajectory')
        require(isinstance(parent_name, str), 'Checkpoint branches must name their actual parent trace.')
        parent_path = (root / parent_name).resolve()
        require(parent_path in by_path, 'A checkpoint parent is missing or outside this collection.')
        parent_versions = by_path[parent_path]['trace']['versions']
        require(parent.get('task_id') == trace['task_id'] == by_path[parent_path]['trace']['task_id'],
                'A checkpoint must come from the same training task.')
        number = parent.get('version')
        require(type(number) is int and 0 <= number < len(parent_versions), 'Invalid parent checkpoint.')
        expected_hash = parent_versions[number]['code_sha256']
        require(parent.get('code_sha256') == expected_hash == first['code_sha256']
                and first.get('action') == 'restore_checkpoint' and first.get('call') is None,
                'A restored parent is not a new generation or a new observed transition.')
    require(all(count == continuations for count in branch_counts.values()),
            'The complete predeclared checkpoint continuation plan was not collected.')
    sources = {str(manifest_path): file_hash(manifest_path)}
    for entry in entries:
        for name in ('path', 'grading_path'):
            sources[str(entry[name])] = file_hash(entry[name])
    return manifest, entries, sources


def add_count(counts, field, success, task, source):
    counts[field]['successes'] += int(success)
    counts[field]['total'] += 1
    counts[field]['task_ids'].add(task)
    row = counts[field]['by_source'].setdefault(source, {'successes': 0, 'total': 0, 'task_ids': set()})
    row['successes'] += int(success)
    row['total'] += 1
    row['task_ids'].add(task)


def collect_counts(runs):
    counts = {name: {'successes': 0, 'total': 0, 'task_ids': set(), 'by_source': {}}
              for name in LEARNED_FIELDS}
    observations, correctness, hidden_suites, public_inputs = {}, {}, {}, {}
    call_ids, reported_models, task_ids = {}, set(), set()
    context_counts, trajectory_counts = {}, {'independent': 0, 'checkpoint_branch': 0}
    actual_calls, independent_tasks = 0, set()
    for manifest, entries, _ in runs:
        for entry in entries:
            trace = entry['trace']
            task = trace['task_id']
            task_ids.add(task)
            kind = trace['trajectory_kind']
            trajectory_counts[kind] += 1
            if kind == 'independent':
                independent_tasks.add(task)
            suite = tuple(entry['grading'][key] for key in
                          ('hidden_tests_sha256', 'visible_tests_sha256', 'final_tests_sha256'))
            require(hidden_suites.setdefault(task, suite) == suite,
                    'A task was scored using inconsistent hidden suites.')
            public = json.dumps(trace.get('problem', {}), sort_keys=True)
            require(public_inputs.setdefault(task, public) == public,
                    'A task has inconsistent public specifications or visible tests.')
            versions = trace['versions']
            for version in versions:
                index = version['version']
                correct = valid_primary_result(entry['labels'][index]['result'])
                observed = valid_result(version['visible_result'])
                identity = (task, version['code_sha256'])
                require(correctness.setdefault(identity, correct) == correct,
                        'Identical code has conflicting hidden labels; deterministic model cannot be fitted.')
                require(observations.setdefault(identity, observed) == observed,
                        'Identical code has conflicting visible outcomes; repeated evidence cannot be pooled.')
                call = version.get('call')
                if call is None:
                    require(index == 0 and kind == 'checkpoint_branch', 'An actual generation/repair call is missing.')
                    continue
                require(isinstance(call, dict), 'Each actual generation needs API provenance.')
                require(call.get('code') == version['code'], 'Saved code disagrees with its actual model response.')
                require(call.get('requested_model') == manifest['requested_model'], 'Requested model changed within collection.')
                reported = call.get('model')
                require(isinstance(reported, str) and reported and not any(
                    word in reported.lower() for word in ('mock', 'synthetic', 'simulation')),
                    'A mock or unidentified model response cannot be fitted.')
                reported_models.add(reported)
                settings = {key: call.get('decoding', {}).get(key) for key in manifest['decoding']}
                require(settings == manifest['decoding'], 'Decoding settings changed within collection.')
                # A branch has call=None at its inherited root. Response IDs also
                # prevent accidentally fitting duplicate copies of a paid call.
                identifier = call.get('response_id')
                identity_call = ('response', reported, identifier) if identifier else (
                    'saved_call', str(entry['path']), index)
                call_fingerprint = hashlib.sha256(json.dumps(call, sort_keys=True).encode()).hexdigest()
                if identity_call in call_ids:
                    require(call_ids[identity_call] == call_fingerprint,
                            'A provider response ID was reused for different actual call records.')
                    continue
                call_ids[identity_call] = call_fingerprint
                actual_calls += 1
                if index == 0:
                    require(kind == 'independent' and version.get('action') == 'generate',
                            'Only independent actual generations estimate initial correctness.')
                    add_count(counts, 'initial_correct', correct, task, 'independent_initial')
                    continue
                require(version.get('action') == 'debug', 'Only actual debug calls estimate repair transitions.')
                parent = version.get('parent_version')
                require(type(parent) is int and 0 <= parent < index, 'Repair parent must be an earlier saved version.')
                require(version.get('parent_code_sha256') == versions[parent]['code_sha256'],
                        'Repair parent code fingerprint disagrees.')
                context = version.get('repair_context')
                require(isinstance(context, str) and context, 'Repair context must be explicit, e.g. standard.')
                context_counts[context] = context_counts.get(context, 0) + 1
                if context != 'standard':
                    continue
                before = valid_primary_result(entry['labels'][parent]['result'])
                source = 'natural_repair'
                if kind == 'checkpoint_branch':
                    parent_passed = valid_result(versions[parent]['visible_result'])
                    source = 'checkpoint_probe_visible_pass' if parent_passed else 'checkpoint_probe_visible_fail'
                add_count(counts, 'preserve_correct' if before else 'repair_success', correct, task, source)
    require(actual_calls > 0, 'No actual model calls were available; no fitted model was produced.')
    require(len(reported_models) == 1, 'Different reported models cannot be pooled into one recovery model.')
    for identity, observed in observations.items():
        add_count(counts, 'true_pass' if correctness[identity] else 'false_pass', observed,
                  identity[0], 'unique_task_code_observation')
    for row in counts.values():
        row['task_ids'] = sorted(row['task_ids'])
        row['n_tasks'] = len(row['task_ids'])
        for group in row['by_source'].values():
            group['task_ids'] = sorted(group['task_ids'])
            group['n_tasks'] = len(group['task_ids'])
    repair_sources = {}
    for name in ('repair_success', 'preserve_correct'):
        for source, row in counts[name]['by_source'].items():
            group = repair_sources.setdefault(source, {'calls': 0, 'task_ids': set()})
            group['calls'] += row['total']
            group['task_ids'].update(row['task_ids'])
    for row in repair_sources.values():
        row['task_ids'] = sorted(row['task_ids'])
        row['n_tasks'] = len(row['task_ids'])
    return counts, {'actual_model_calls': actual_calls, 'unique_task_code_observations': len(observations),
                    'repair_context_call_counts': context_counts, 'trajectory_counts': trajectory_counts,
                    'reported_models': sorted(reported_models), 'training_task_ids': sorted(task_ids),
                    'independent_training_task_ids': sorted(independent_tasks),
                    'standard_repair_sources': repair_sources}


def assess_support(counts, independent_tasks, thresholds):
    """Check a predeclared pilot minimum, not statistical precision."""
    required_keys = {'min_training_tasks', 'min_observations_per_row', 'min_tasks_per_row'}
    require(isinstance(thresholds, dict) and set(thresholds) == required_keys,
            'Explicit training-task and per-row support thresholds are required.')
    require(all(type(value) is int and value > 0 for value in thresholds.values()),
            'Support thresholds must be positive integers.')
    issues = []
    task_count = len(set(independent_tasks))
    if task_count < thresholds['min_training_tasks']:
        issues.append(f'Only {task_count} independent training tasks; need at least '
                      f"{thresholds['min_training_tasks']}.")
    for name in ESTIMATED_FIELDS:
        row = counts[name]
        if row['total'] < thresholds['min_observations_per_row']:
            issues.append(f"{name}: only {row['total']} raw observations; need at least "
                          f"{thresholds['min_observations_per_row']}.")
        if len(set(row['task_ids'])) < thresholds['min_tasks_per_row']:
            issues.append(f"{name}: only {len(set(row['task_ids']))} distinct tasks; need at least "
                          f"{thresholds['min_tasks_per_row']}.")
    return {'thresholds': thresholds, 'independent_training_tasks': task_count,
            'meets_thresholds': not issues, 'issues': issues,
            'interpretation': 'Predeclared pilot minimum only; does not establish calibrated probabilities or statistical precision.'}


def validate_counts(counts, training_tasks):
    """Check raw totals, distinct-task support, and additive source breakdowns."""
    for name, row in counts.items():
        groups = row.get('by_source')
        require(isinstance(groups, dict), 'Each rate needs natural/probe source counts.')
        for part in [row] + list(groups.values()):
            n, successes, tasks = part.get('total'), part.get('successes'), part.get('task_ids')
            require(type(n) is int and n >= 0 and type(successes) is int and 0 <= successes <= n,
                    'Raw counts must be nonnegative integers with successes no larger than total.')
            require(isinstance(tasks, list) and all(isinstance(task, str) for task in tasks)
                    and len(tasks) == len(set(tasks)) and set(tasks) <= training_tasks
                    and part.get('n_tasks') == len(tasks) <= n,
                    'Per-row task support must name distinct actual training tasks.')
        require(sum(group['total'] for group in groups.values()) == row['total']
                and sum(group['successes'] for group in groups.values()) == row['successes']
                and {task for group in groups.values() for task in group['task_ids']} == set(row['task_ids']),
                'Natural/probe source counts must add up to the reported row.')


def fit_model(run_dirs, alpha=1.0, min_support=5, min_training_tasks=5, min_row_tasks=3):
    require(math.isfinite(alpha) and alpha > 0, 'Smoothing alpha must be positive and finite.')
    thresholds = {'min_training_tasks': min_training_tasks,
                  'min_observations_per_row': min_support, 'min_tasks_per_row': min_row_tasks}
    require(all(type(value) is int and value > 0 for value in thresholds.values()),
            'Support thresholds must be positive integers.')
    directories = sorted({Path(path).resolve() for path in run_dirs})
    require(directories, 'Provide at least one actual training collection directory.')
    runs = [load_training_run(directory) for directory in directories]
    reference = runs[0][0]
    for manifest, _, _ in runs[1:]:
        for name in ('requested_model', 'decoding', 'split_manifest', 'label_protocol'):
            require(manifest[name] == reference[name], 'Training runs have incompatible ' + name + '.')
        require(manifest.get('metadata', {}).get('sandbox') == reference.get('metadata', {}).get('sandbox'),
                'Training runs used different sandbox images or execution settings.')
    counts, provenance = collect_counts(runs)
    parameters = {}
    for name, row in counts.items():
        n, successes = row['total'], row['successes']
        row['mle'] = successes / n if n else None
        if name == 'true_pass':
            require(successes == n, 'The union grading protocol requires true_pass=1 structurally.')
            parameters[name] = 1.0
        else:
            parameters[name] = (successes + alpha) / (n + 2 * alpha) if n else None
    support = assess_support(counts, provenance['independent_training_task_ids'], thresholds)
    warnings = list(support['issues']) + [
        'Counts are conditional on the predeclared collection/checkpoint selection and model settings.',
        'Checkpoint continuations and repeated calls on one task are correlated; call counts are not independent task counts.',
        'Natural retries and checkpoint probes are pooled; the binary model assumes their conditional repair rates transfer.',
        'Human-hint and distinct post-rollback dynamics are unestimated; do not replace them with fitted labels.',
        'Meeting minimum support does not establish statistical adequacy; inspect raw counts and task variation.',
    ]
    sources = {path: fingerprint for _, _, items in runs for path, fingerprint in items.items()}
    return {
        'experiment_type': MODEL_TYPE, 'schema_version': MODEL_SCHEMA_VERSION,
        'label_protocol': FINAL_GRADING_PROTOCOL,
        'correctness_definition': 'passes_visible_and_withheld_tests',
        'primary_outcome': 'passes_all_available_assertions',
        'fit_status': 'minimum_support_met' if support['meets_thresholds'] else 'insufficient_support',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'split': 'train', 'training_task_ids': provenance['training_task_ids'],
        'held_out_task_ids': sorted(reference['split_manifest']['eval_task_ids']),
        'requested_model': reference['requested_model'], 'decoding': reference['decoding'],
        'sandbox': reference.get('metadata', {}).get('sandbox'),
        'split_manifest': reference['split_manifest'], 'parameters': parameters, 'counts': counts,
        'parameter_sources': {**{name: 'beta_smoothed_training_counts' for name in ESTIMATED_FIELDS},
                              'true_pass': 'structural_visible_tests_are_part_of_final_grading'},
        'smoothing': {'method': 'symmetric Beta posterior mean', 'alpha': alpha,
                      'formula': '(successes + alpha) / (total + 2 * alpha)',
                      'estimated_fields': list(ESTIMATED_FIELDS),
                      'zero_support': 'null for estimated fields; true_pass is a structural constant'},
        'support': support, 'warnings': warnings,
        'unsupported_dynamics': ['human_hint', 'distinct_post_rollback_repair'],
        'provenance': {**provenance, 'run_directories': [str(path) for path in directories],
                       'source_sha256': sources, 'estimator_sha256': file_hash(__file__)},
    }


def load_fitted_parameters(path, eval_task_ids, requested_model=None, decoding=None):
    """Return only learned probability fields, after checking evaluation leakage."""
    model = read_json(path)
    require(model.get('experiment_type') == MODEL_TYPE and model.get('schema_version') == MODEL_SCHEMA_VERSION,
            'Expected a v2 fitted training model; older model/label protocols must be refitted.')
    require(model.get('label_protocol') == FINAL_GRADING_PROTOCOL
            and model.get('correctness_definition') == 'passes_visible_and_withheld_tests'
            and model.get('primary_outcome') == 'passes_all_available_assertions',
            'A fitted model must use visible AND withheld correctness labels.')
    require(model.get('split') == 'train', 'Only training-split estimates can be loaded.')
    training_ids = model.get('training_task_ids')
    held_out = model.get('held_out_task_ids')
    require(isinstance(training_ids, list) and isinstance(held_out, list)
            and all(isinstance(item, str) for item in training_ids + held_out),
            'Fitted model task provenance is missing.')
    training = set(training_ids)
    evaluation = set(eval_task_ids)
    require(training and evaluation and not training & evaluation, 'Training and evaluation task IDs must be disjoint.')
    require(evaluation <= set(held_out),
            'Evaluation tasks must belong to the predeclared held-out split.')
    if requested_model is not None:
        require(model.get('requested_model') == requested_model, 'Fitted and evaluation model IDs differ.')
    if decoding is not None:
        require(model.get('decoding') == decoding, 'Fitted and evaluation decoding settings differ.')
    parameters, counts = model.get('parameters', {}), model.get('counts', {})
    require(set(parameters) == set(LEARNED_FIELDS) == set(counts),
            'Only four estimated probability fields and structural true_pass may be loaded.')
    alpha = model.get('smoothing', {}).get('alpha')
    require(isinstance(alpha, (int, float)) and math.isfinite(alpha) and alpha > 0, 'Invalid smoothing provenance.')
    validate_counts(counts, training)
    for name in LEARNED_FIELDS:
        row, estimate = counts[name], parameters[name]
        n, successes = row.get('total'), row.get('successes')
        if name == 'true_pass':
            require(type(estimate) in (int, float) and estimate == 1.0 and successes == n
                    and model.get('parameter_sources', {}).get(name)
                    == 'structural_visible_tests_are_part_of_final_grading',
                    'true_pass must equal one by the union correctness definition, not by smoothing.')
            continue
        require(n > 0, name + ' has no observed support; collect more training data before fitted evaluation.')
        require(type(estimate) in (int, float) and math.isfinite(estimate) and 0 < estimate < 1,
                'Learned probabilities must lie strictly between zero and one.')
        require(abs(estimate - (successes + alpha) / (n + 2 * alpha)) < 1e-12,
                'Learned probability disagrees with its recorded counts and smoothing.')
    independent_tasks = model.get('provenance', {}).get('independent_training_task_ids')
    require(isinstance(independent_tasks, list) and set(independent_tasks) == set(counts['initial_correct']['task_ids'])
            and len(independent_tasks) == len(set(independent_tasks)),
            'Independent task support must match actual initial-generation task IDs.')
    support = assess_support(counts, independent_tasks, model.get('support', {}).get('thresholds'))
    require(support['meets_thresholds'], 'Insufficient empirical support: ' + ' '.join(support['issues']))
    metadata = {key: model.get(key) for key in ('fit_status', 'training_task_ids', 'held_out_task_ids',
                                              'requested_model', 'decoding', 'split_manifest', 'sandbox', 'warnings',
                                              'counts', 'smoothing', 'unsupported_dynamics', 'provenance')}
    metadata.update(label_protocol=FINAL_GRADING_PROTOCOL, primary_outcome='passes_all_available_assertions',
                    parameter_sources=model['parameter_sources'], support=support)
    metadata.update(model_file=str(Path(path).resolve()), model_sha256=file_hash(path))
    return dict(parameters), metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dirs', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument('--min-support', type=int, default=5, help='Minimum raw observations per estimated row')
    parser.add_argument('--min-training-tasks', type=int, default=5)
    parser.add_argument('--min-row-tasks', type=int, default=3)
    args = parser.parse_args()
    try:
        model = fit_model(args.run_dirs, args.alpha, args.min_support,
                          args.min_training_tasks, args.min_row_tasks)
    except (ValueError, KeyError, OSError, TypeError) as error:
        parser.exit(2, f'No fitted model written: {error}\n')
    if args.output.exists():
        parser.exit(2, 'Choose a new output path; existing model files are not overwritten.\n')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(model, indent=2) + '\n', encoding='utf-8')
    print('Training-only fitted parameters written to', args.output)
    if not model['support']['meets_thresholds']:
        print('Support thresholds were not met; this artifact cannot be used for fitted evaluation.')
    for warning in model['warnings']:
        print('Warning:', warning)


if __name__ == '__main__':
    main()

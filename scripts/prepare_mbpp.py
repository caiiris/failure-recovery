"""Prepare a small, frozen MBPP debugging dataset without executing Python.

The first upstream assertion is visible. Remaining upstream assertions are
project-withheld grading tests, not secret from model pretraining. Reference
solutions stay in the ignored source download and never enter public tasks.
"""
import argparse
import ast
import builtins
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from benchmark import load_public_tasks, validate_split_manifest

ROOT = Path(__file__).resolve().parents[1]
REVISION = 'f82046ba5aabbbb427dbfd38a254d26bff08b533'
REPOSITORY = 'https://github.com/google-research/google-research'
RAW_BASE = f'https://raw.githubusercontent.com/google-research/google-research/{REVISION}'
SOURCE_URL = RAW_BASE + '/mbpp/sanitized-mbpp.json'
SOURCE_SHA256 = 'ca95deaa9a01ef0a6f439f88bcf0dd3db3563d22f22aad6cae04ebb9a8d8c8e9'
LICENSE_SHA256 = 'cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30'
BENCHMARK = 'MBPP_sanitized_project_withheld_tests'


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download_source(folder):
    """Fetch only the pinned official data, README and repository license."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ['mbpp/sanitized-mbpp.json', 'mbpp/README.md', 'LICENSE']:
        path = folder / Path(name).name
        if path.exists():
            continue
        request = urllib.request.Request(RAW_BASE + '/' + name,
                                         headers={'User-Agent': 'CS238-MBPP-research-setup'})
        with urllib.request.urlopen(request, timeout=30) as response:
            content = response.read(4_000_001)
        if len(content) > 4_000_000:
            raise ValueError('The source download exceeded the expected size limit.')
        path.write_bytes(content)
    return folder / 'sanitized-mbpp.json', folder / 'LICENSE'


def standalone_entry(task):
    """Infer the entry point from public test 1; AST inspection never runs code.

    We select a deliberately narrow subset: assertions need no setup imports or
    helper globals, and the reference uses only Python's standard library.
    Reference ASTs are used to reject dependencies, not to derive hints/prompts.
    """
    tests = task.get('test_list')
    if (task.get('test_imports') or not isinstance(tests, list) or len(tests) < 2
            or any(not isinstance(test, str) or not test.strip() for test in tests)):
        return None
    try:
        first = ast.parse(tests[0])
        names = {node.func.id for node in ast.walk(first)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                 and node.func.id not in vars(builtins)}
        if len(names) != 1:
            return None
        entry = names.pop()
        allowed_names = set(vars(builtins)) | {entry}
        for test in tests:
            tree = ast.parse(test)
            if not tree.body or any(not isinstance(node, ast.Assert) for node in tree.body):
                return None
            if any(isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
                   and node.id not in allowed_names for node in ast.walk(tree)):
                return None
        reference = ast.parse(task['code'])
        functions = {node.name for node in reference.body if isinstance(node, ast.FunctionDef)}
        if entry not in functions:
            return None
        for node in ast.walk(reference):
            modules = []
            if isinstance(node, ast.Import):
                modules = [alias.name.split('.')[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level or not node.module:
                    return None
                modules = [node.module.split('.')[0]]
            if any(module not in sys.stdlib_module_names for module in modules):
                return None
    except (SyntaxError, KeyError, TypeError):
        return None
    return entry


def build_tasks(records, train_count=20, eval_count=20, hints=None):
    """Select within upstream split ranges by ID, never by model outcome.

    The pinned README reserves 11-510 for evaluation and places 511-1000
    in training/prompting. We take a narrower training subrange, 601-974.
    """
    if train_count < 5 or eval_count < 5:
        raise ValueError('Reserve at least five training and five evaluation tasks.')
    ids = [task.get('task_id') for task in records]
    if any(type(task_id) is not int for task_id in ids) or len(ids) != len(set(ids)):
        raise ValueError('MBPP source task IDs must be unique integers.')
    selected = {'train': [], 'eval': []}
    limits = {'train': train_count, 'eval': eval_count}
    for task in sorted(records, key=lambda row: row['task_id']):
        task_id = task['task_id']
        if 601 <= task_id <= 974:
            split = 'train'
        elif 11 <= task_id <= 510:
            split = 'eval'
        else:
            continue  # Exclude upstream prompting and validation IDs.
        if len(selected[split]) >= limits[split]:
            continue
        entry = standalone_entry(task)
        if entry is not None and isinstance(task.get('prompt'), str) and task['prompt'].strip():
            selected[split].append((task, entry))
    if any(len(selected[split]) != limits[split] for split in limits):
        raise ValueError('Not enough standalone source tasks for the requested split sizes.')
    public, hidden = [], []
    for split in ['train', 'eval']:
        for task, entry in selected[split]:
            task_id = f'MBPP/{task["task_id"]}'
            row = {'task_id': task_id, 'prompt': task['prompt'], 'entry_point': entry,
                   'visible_tests': [task['test_list'][0]], 'split': split,
                   'benchmark': BENCHMARK, 'source': SOURCE_URL}
            if hints is not None:
                hint = hints.get(task_id)
                if (not isinstance(hint, dict) or set(hint) != {'human_hint', 'distractor_hint'}
                        or any(not isinstance(value, str) or not value.strip() for value in hint.values())):
                    raise ValueError('Supply public-spec human_hint and distractor_hint for every selected ID.')
                row.update(hint)
            public.append(row)
            hidden.append({'task_id': task_id, 'hidden_tests': '\n'.join(task['test_list'][1:]) + '\n'})
    return public, hidden


def prepare(source, license_file, output_dir, train_count=20, eval_count=20, hints_path=None):
    if file_hash(source) != SOURCE_SHA256:
        raise ValueError('Input does not match the pinned official sanitized MBPP source hash.')
    if file_hash(license_file) != LICENSE_SHA256:
        raise ValueError('License does not match the pinned upstream Apache-2.0 license.')
    records = json.loads(Path(source).read_text(encoding='utf-8'))
    hints = json.loads(Path(hints_path).read_text()) if hints_path else None
    public, hidden = build_tasks(records, train_count, eval_count, hints)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)  # Preserve a previously frozen split.
    for filename, rows in [('public_tasks.jsonl', public), ('hidden_tests.jsonl', hidden)]:
        (output / filename).write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    shutil.copyfile(license_file, output / 'LICENSE')
    manifest = {
        'benchmark': BENCHMARK, 'source': SOURCE_URL, 'license': 'Apache-2.0',
        'repository': REPOSITORY, 'revision': REVISION, 'input_sha256': file_hash(source),
        'license_sha256': file_hash(license_file),
        'train_task_ids': [task['task_id'] for task in public if task['split'] == 'train'],
        'eval_task_ids': [task['task_id'] for task in public if task['split'] == 'eval'],
        'upstream_splits': 'Pinned upstream README: evaluation IDs 11-510; training/prompting IDs 1-10 and 511-1000. Project training subrange 601-974; IDs 1-10 and 511-600 excluded.',
        'selection': 'First eligible IDs in increasing order in project training subrange 601-974 and upstream evaluation range 11-510; no model outcomes used.',
        'eligibility': 'At least two assertions, no test imports/helper globals, one entry point inferred from first visible test; reference imports limited to standard library by AST inspection.',
        'visible_protocol': 'Only the first upstream assertion is visible; all remaining upstream assertions grade after stopping.',
        'grading_limitations': 'These project-withheld tests are publicly available upstream and may occur in model pretraining; this is not official MBPP scoring or contamination-free evaluation.',
        'reference_solution_handling': 'Reference AST inspected only to validate entry point and dependencies; no reference code executed or included in public/hidden derived task files.',
        'hints': 'No hints supplied; ASK policies require separately authored public-spec hints.' if hints_path is None else 'Separately authored public-spec hints supplied in conversion input.',
        'public_sha256': file_hash(output / 'public_tasks.jsonl'),
        'hidden_sha256': file_hash(output / 'hidden_tests.jsonl'),
    }
    if hints_path:
        manifest['hints_sha256'] = file_hash(hints_path)
    path = output / 'split_manifest.json'
    path.write_text(json.dumps(manifest, indent=2) + '\n')
    tasks = load_public_tasks(output / 'public_tasks.jsonl')
    validate_split_manifest(tasks, path)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true', help='Download pinned official source and license first')
    parser.add_argument('--input', type=Path, default=ROOT / 'data/local/mbpp_source/sanitized-mbpp.json')
    parser.add_argument('--license-file', type=Path, default=ROOT / 'data/local/mbpp_source/LICENSE')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'data/local/mbpp')
    parser.add_argument('--train-count', type=int, default=20)
    parser.add_argument('--eval-count', type=int, default=20)
    parser.add_argument('--hints', type=Path, help='JSON mapping task IDs to separately authored public-spec hints')
    args = parser.parse_args()
    try:
        if args.download:
            download_source(args.input.parent)
        manifest = prepare(args.input, args.license_file, args.output_dir,
                           args.train_count, args.eval_count, args.hints)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'MBPP preparation failed: {error}\n')
    print(f'Prepared {len(manifest["train_task_ids"])} train and {len(manifest["eval_task_ids"])} eval tasks.')
    print('No benchmark or generated code was executed. Retain LICENSE and split_manifest.json.')
    print('Use public_tasks.jsonl for agents; hidden_tests.jsonl only for offline grading.')


if __name__ == '__main__':
    main()

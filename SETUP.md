# Qwen experiment setup

No real model results are included yet. Agree on a call budget before running
inference; the one-task smoke test uses at most two Qwen requests.

## 1. Configure the model

```bash
cp -n .env.example .env
chmod 600 .env
```

Edit `.env` locally with the provider's API base URL, exact model ID, and private
inference key. The base URL must not end in `/chat/completions`. Use a pinned
model version where available. Do not commit the key.

```bash
python src/qwen_agent.py --env-file .env
```

This checks local configuration without sending a request. The optional
`--ping` flag makes a billable request; it is not needed for preflight.

## 2. Prepare Docker and MBPP

```bash
docker build -t cs238-python-sandbox:1 sandbox
RUN_DOCKER_TESTS=1 python -m unittest discover -s tests -v
python scripts/prepare_mbpp.py --download
```

Preparation downloads a pinned official sanitized MBPP revision and its license,
checks hashes, and writes 20 training and 20 evaluation tasks to `data/local/mbpp/`.
The first assertion is visible; the rest stay separate for offline grading.
Reference solutions never enter public task files or execute on the host.
The license and provenance are saved with the dataset. Existing frozen output
is not overwritten.

## 3. Check one task without inference

```bash
python src/collect_training.py \
  --tasks data/local/mbpp/public_tasks.jsonl \
  --hidden-tests data/local/mbpp/hidden_tests.jsonl \
  --split-manifest data/local/mbpp/split_manifest.json \
  --env-file .env --trajectories 1 --max-repairs 1 \
  --branch-checkpoints 0 --seed 238 --preflight
```

This checks configuration, data hashes and Docker. It makes no model request.

## 4. Run the smoke test

The same command without `--preflight` is billable:

```bash
python src/collect_training.py \
  --tasks data/local/mbpp/public_tasks.jsonl \
  --hidden-tests data/local/mbpp/hidden_tests.jsonl \
  --split-manifest data/local/mbpp/split_manifest.json \
  --env-file .env --trajectories 1 --max-repairs 1 \
  --branch-checkpoints 0 --seed 238
```

It saves one initial solution and repairs it only if visible tests fail. Both
versions are graded offline after model calls stop. Primary correctness is
visible AND withheld success; both raw outcomes are retained. Logs go to a new
directory under `results/real_qwen_training/`. Inspect them before scaling.

## 5. Collect and fit training data

```bash
python src/collect_training.py \
  --tasks data/local/mbpp/public_tasks.jsonl \
  --hidden-tests data/local/mbpp/hidden_tests.jsonl \
  --split-manifest data/local/mbpp/split_manifest.json \
  --trajectories 5 --max-repairs 3 --branch-checkpoints 0 --seed 238
python src/summarize_training.py results/real_qwen_training/RUN_ID
python src/fit_real_model.py results/real_qwen_training/RUN_ID \
  --output results/learned_models/mbpp.json
```

Replace `RUN_ID` with the printed directory name. Checkpoint probes can be
predeclared using `--branch-checkpoints 5 --branch-continuations 2`; these make
extra calls. Passing-code probes measure whether repairs introduce errors.
They are not additional independent tasks and must be reported separately.

The fitter estimates four rates from training counts with Beta smoothing.
`P(visible pass | fully correct)=1` follows from the grading definition.
By default, fitted evaluation requires five independent training tasks and,
for each estimated rate, five observations from at least three tasks. These
are pilot minimums, not a precision guarantee. Expand training within the
frozen training set if support is insufficient; do not use held-out tasks.

## 6. Compare policies

```bash
python src/run_real.py \
  --tasks data/local/mbpp/public_tasks.jsonl \
  --hidden-tests data/local/mbpp/hidden_tests.jsonl \
  --split-manifest data/local/mbpp/split_manifest.json \
  --split eval --limit 5 --policies fixed_retry one_step_voi pomdp \
  --fitted-model results/learned_models/mbpp.json \
  --max-actions 7 --max-repairs 3 --seed 1238
python src/summarize_real.py results/real_qwen/RUN_ID
```

Freeze the model, costs, task IDs and inference settings before evaluation.
Policies share actual initial code and common action/repair caps. Order rotates
across tasks. Report correctness, recovery, actual calls/tokens/latency, estimated
dollars, and incomplete/unstarted arms. Repeat with repair caps 1, 2 and 3 for
a budget sweep. Equal caps do not imply equal realized spending.

Model/decoding, dataset and sandbox settings must match training. Unknown prices
stay unknown. Failed requests are not retried automatically. Confirmed candidate
resource limits are failures; Docker startup, grader, daemon and cleanup errors
remain incomplete runs.

HumanEval preparation is also available:

```bash
python scripts/prepare_humaneval.py --input /path/HumanEval.jsonl.gz \
  --visible /path/visible.jsonl --split-manifest /path/split.json \
  --output-dir data/local/humaneval
```

See `data/fixtures/README.md` for that input schema. Both benchmarks are public
and may occur in model pretraining; project splits do not remove contamination.

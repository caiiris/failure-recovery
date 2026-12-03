# Best practices for runs and results

The goal: anyone on the team can open a run folder, see what was run and why, rerun
it, and check every number without asking the person who ran it. Several people run
different parts of the project at the same time (baseline replication, Tara's POMDP
controllers, the adapter between them, and more later), so the rules below are what
keeps those results comparable.

`.venv/bin/python -m repro.new_experiment --check` checks the mechanical rules;
`pytest repro/tests` runs the same check, so a broken run folder fails the tests.

## 1. One run = one dated folder

```
repro/experiments/YYYY-MM-DD_<ID>_<slug>/
```

- `YYYY-MM-DD`: the day the run started.
- `<ID>`: a component letter plus the next unused number for that letter, e.g. `R3`
  (see the component table in section 6). IDs are never reused, including for failed
  runs. The same ID is used in `EXPERIMENT_LOG.md`, in `results.md`, and in talk.
- `<slug>`: short lowercase description, e.g. `lcb_post_32b`, `heuristics_strict`.

Create it with the helper, which fills in the date, git commit, uncommitted changes
and package versions:

```bash
.venv/bin/python -m repro.new_experiment --id R3 --slug lcb_post_32b --component recovery \
    --owner iris --question "Do fitted controllers beat fixed retry on the 26 held-out problems?"
```

A rerun, a fix, or a bigger version of a run is a new folder with a new ID, never an
overwrite. If a new run replaces an old one, set `"status": "superseded"` and
`"superseded_by"` in the old run's `config.json`, and `"supersedes"` in the new one.
Failed or invalid runs stay, with `"status": "invalid"` and the reason in
`results.md` (e.g. S1, invalidated by the harness bug that led to D3).

## 2. What goes in the folder

Required:

| File | Contents |
|---|---|
| `results.md` | The human summary (template below). The first thing a reviewer reads |
| `config.json` | Machine-readable setup: who, when, question, git commit, exact commands, model and snapshot, every hyperparameter, dataset and split, outputs, link to the log entry |
| `code.diff` | Only if the run used uncommitted code (the helper writes it). Final runs must use committed code |

Standard subfolders (create the ones the run needs):

| Folder | Contents |
|---|---|
| `tasks/` | Input task files the run generated (e.g. `prepare` output) |
| `train/` | Training or calibration data: collection trajectories, graded records, candidate records |
| `fit/` | Fitted parameters, e.g. `fitted_model.json` |
| `eval/` | Evaluation outputs: per-task trajectories, `metrics.csv`, `summary.json`, heuristics JSON |
| `plots/` | Figures (`.png`; add `.pdf` for anything going in the paper) |
| `logs/` | stdout, `vllm.log`, regrade logs |

Point each stage's `--out` at the right subfolder when you launch it. Do not move files
around inside a run folder afterwards: Tara's manifests and fitted models record paths
and SHA-256 hashes, and moving files breaks the audit trail.

How the existing tools map onto this:

| Tool | Where its outputs go |
|---|---|
| Recovery adapter, local (`python -m repro.adapters.run`) | `prepare --out <run>/tasks`, `collect --out <run>/train`, `fit <run>/train --output <run>/fit/fitted_model.json`, `evaluate --out <run>/eval`, then `python src/summarize_real.py <run>/eval/<timestamp>` |
| Recovery on Modal (`repro/modal/recovery.py`) | Writes `tasks/ train/ fit/ eval/ logs/` itself; download the whole output folder into the run folder |
| Baseline pipeline (`repro/run/lcb_pipeline.sh`, Modal `lcb_baseline.py`, FarmShare sbatch) | Fixed layout: `<OUT>/<model key>/critic_results*.jsonl` (records), `heuristics*.json`, `*.png`, `<OUT>/*.log`. Download `<OUT>` unchanged into the run folder and map files in the `results.md` Files table |

Never commit: model weights, the Hugging Face cache, the LiveCodeBench download,
`wandb/` directories, `.env` files, API keys, or files over 50 MB. Raw model responses
and trajectories should be committed: they let anyone redo every step after generation
without a GPU. Use paths relative to the repository root; the check rejects home
directory paths and tokens.

## 3. `results.md` template

The helper writes this template. Sections:

1. **Header table**: date, owner, component, status, log entry, code commit.
2. **What and why** (2 to 4 sentences): what the run is and the question it answers.
   **What it checks**: which claim, number or pipeline step it tests, and what
   result would count as a failure.
3. **Setup**: model, data, split, hyperparameters (full list in `config.json`), and
   every difference from the shared setup in `PROJECT_PLAN.md`.
4. **Command**: exact commands from the repository root, in order, copy-pasteable.
   Include the analysis commands (heuristics, summarize, plots), not only generation.
5. **Results**: numbers with n, cohort (all problems or held-out), label (hidden-only
   or strict), cost regime, and a 95% CI on every estimate that is compared with
   anything (section 7, "Always check the significance bars"). Every number names
   the file it comes from.
6. **Checks**: sanity checks run and their outcome (record counts, failed requests,
   regrade differences, agreement with earlier runs or the paper).
7. **Caveats**: what the run does not show.
8. **Files**: table of what each file or folder is.
9. **Audit**: sign-off by whoever checks the numbers (section 5).

Keep numbers in `results.md` and narrative in `EXPERIMENT_LOG.md` consistent: the log
entry summarizes and links to the run folder; the run folder has the full detail.

## 4. `config.json` fields

The helper writes the skeleton. Required keys (checked):

| Key | What |
|---|---|
| `id`, `title`, `date`, `owner`, `component`, `status` | Status is one of `running`, `smoke`, `pilot`, `final`, `invalid`, `superseded` |
| `question`, `checks` | Same as "What and why" / "What it checks" in `results.md`, one or two sentences each |
| `git` | `commit`, `branch`, `dirty`, `diff_file` (auto) |
| `command` | List of the exact commands |
| `model` | `name`, `snapshot` (HF revision), `serving` (e.g. "vLLM 0.34.0 bf16, 1x A100-80GB" or "Ollama Q4_K_M") |
| `hyperparameters` | Everything that changes behavior: temperature, max tokens, candidates per problem, max repairs, policies, costs, seeds, timeouts, harness, label, workers |
| `data` | `dataset`, `selection` (difficulty, release cutoff), `n_problems`, `split` (rule and train/eval counts), `split_manifest_sha256` or train/test ids |
| `outputs` | Map of the main output files and what they are |
| `log_entry` | Thread and entry title in `EXPERIMENT_LOG.md` |

Optional: `compute` (where, hardware, Modal app or Slurm job id, wall time),
`environment` (auto), `wandb` (run URL), `supersedes`, `superseded_by`, `comparable_with`.

## 5. Auditing each other's runs

Every run with status `final`, and every run whose numbers go in the paper, needs a
sign-off from someone other than the owner that its reported numbers are accurate.
This is a check of the saved outputs, not a rerun: never rerun generation or
collection to audit (those runs cost GPU time).

Required:

1. The headline numbers in `results.md` match the files in the folder: open the
   output files they cite, or rerun the offline analysis commands in `results.md`
   (heuristics, fit, plots; no GPU, seconds to minutes).
2. Counts look right: problems, candidates or trajectories, failed requests, graded
   vs collected tasks.
3. A row in the Audit table: name, date, what was checked, outcome.

Optional, when there is reason to doubt the run: `python -m repro.new_experiment
--check`, the commit in `config.json` is on GitHub, "comparable with" claims against
section 7.

If something is wrong, the owner fixes `results.md` (or marks the run invalid); the
auditor does not edit someone else's results.

## 6. Components, owners, threads

Each moving part of the project is a component with an owner, a home for its code, a
thread in `EXPERIMENT_LOG.md`, and run ID letters.

| Component (`component`) | Owner | Code | Log thread | Run IDs |
|---|---|---|---|---|
| `environment` | Iris | `repro/modal/`, `repro/slurm/`, `repro/requirements.txt` | 1 | `E` |
| `baseline`: Papamarkou et al. replication | Iris | `repro/lcb/`, `repro/baselines/`, `repro/run/`, `repro/paper_code/` (verbatim paper code) | 2 (generation), 3 (heuristics) | `S` smoke generation, `F` full generation, `H` heuristics-only, `P` plots-only |
| `recovery`: Tara's controllers on our benchmark via the adapter | Iris (adapter), Tara (controllers) | `repro/adapters/`, `repro/modal/recovery.py`; calls `src/` | 4 | `R` |
| `pomdp`: Tara's simulator, controllers and fitter | Tara | `src/`, `tests/`, `scripts/`, `sandbox/` | 5 | `T` |
| `analysis`: cross-component tables and figures | anyone | `repro/analysis/` | 6 | `A` |
| `ask`: human help (ASK, E6): hint sources, simulated user, hint dynamics | Iris | `repro/ask/` | 7 | `Q` |

Rules between components:

- Edit only your own component's code. A change to someone else's code goes in a pull
  request that the owner reviews. In particular `src/` is Tara's: the adapter wraps it
  and never patches it.
- Shared code that several components depend on (the adapter's sandbox and agent
  interfaces, `repro/paper_code/`) changes only with a test in `repro/tests/` that
  shows old behavior is preserved, or a log entry saying why it changed.
- Analysis that combines runs from several components (the joint table) is its own
  `A` run whose `config.json` lists the input run IDs.

Adding a new moving part (e.g. restart schedules, ASK, a new benchmark, a new model):

1. Add a row to the table above: component name, owner, code location, a new log
   thread, an unused run letter. Add the component name to `COMPONENTS` in
   `repro/new_experiment.py`.
2. Put the code in its own module. If it plugs into the recovery loop, implement the
   existing interfaces instead of editing callers: a sandbox has `preflight()` and
   `run(code, tests)` returning Tara's result dict; an agent has `generate(problem)`
   and `repair(...)` (see `repro/adapters/sandboxes.py` and `agent.py`). A new
   benchmark is a `prepare --dataset` choice writing Tara's three task files.
3. Add tests in `repro/tests/`.
4. Do a `smoke` run (small model or `--limit`) before any full run.
5. Write the thread header in `EXPERIMENT_LOG.md` saying what the component is for.

## 7. What makes two runs comparable

Runs can share a table or a Δ only if all of these match. `results.md` says which
runs a run is comparable with; mismatches are stated next to the number.

| Field | Where it is recorded |
|---|---|
| Problem set and split (same train and held-out ids) | `data` in `config.json`; `split_manifest.json` SHA-256 for adapter runs; `split.train_ids`/`test_ids` in heuristics JSON |
| Model and weights | `model.name`, `model.snapshot`, `model.serving` (bf16 vs quantized matters) |
| Decoding | temperature, max tokens |
| Prompts | first-generation prompt (paper's `build_prompt`) and repair prompt |
| Grader | `grader` field (`lcb_args_file_v1`, D5; records without it used the OS-dependent argv runner and must be regraded), harness (`lcb_prelude` vs `repo`), timeout, hidden-test cap |
| Correctness label | `hidden` (paper) vs `strict` (public and hidden) |
| Cost vector | fast or slow oracle, or the exact costs |

The shared setup in `PROJECT_PLAN.md` is the default for all of these. Changing it is
a team decision: add a row to Global decisions in `EXPERIMENT_LOG.md`, update the
matching row in `INTEGRATION.md` if it concerns how the two code bases fit together,
and expect older runs to stop being comparable.

### Always check the significance bars

Every comparison needs a 95% CI, and every claim of "better", "worse", "matches" or
"differs" has to follow from it. This holds for two policies, two runs, and our run
vs the paper.

- Resample problems, not candidates or trajectories: a problem's candidates are
  correlated. `heuristics.py` already does this: paired bootstrap CIs for Δ between
  policies, `calibration_ci95` for prior, P(pass | Y) and γ (B = 1000, seed 42).
  New analysis code does the same.
- When two methods run on the same problems, use a paired CI on the difference, not
  two separate CIs.
- "Matches the paper" means the paper's value is inside our CI; outside means it
  differs, and that goes in the log even when the headline result still holds.
  Example: F1's p1 (0.991 [0.980, 0.996]) differs from the paper's 0.956, while
  γ_test (0.826 [0.764, 0.891]) matches 0.766.
- A difference whose CI includes 0 is "not resolved", not a win. With 26 or 52
  held-out problems most CIs are wide; say so instead of ranking methods by point
  estimate.
- With many comparisons, about 1 in 20 will exclude 0 by chance. Report all of
  them, not only the ones that came out significant.
- Counts and setup facts (records, failed requests, problem ids) need no CI.

## 8. Git

- Commit code before a final run so the run records a real commit; push it before
  asking for an audit.
- Commit code changes and run folders separately (`run R3: ...` as the message for a
  run folder), so a run folder can be reviewed on its own.
- Run `pytest repro/tests` before pushing; it includes the run folder check.
- Never rewrite or delete someone else's run folder or log entries. Corrections are
  new entries, Audit rows, or superseding runs.

## 9. `EXPERIMENT_LOG.md`

- Add entries to your component's thread, newest at the bottom of the thread, with a
  bold header `**YYYY-MM-DD HH:MM: <ID>, <what>**`.
- One entry per run (what, why, key numbers, link to the run folder) and one per
  decision or code change that affects results.
- Deviations from the paper get a `D<n>` row; team-wide choices go in Global
  decisions.
- Say what failed as plainly as what worked.

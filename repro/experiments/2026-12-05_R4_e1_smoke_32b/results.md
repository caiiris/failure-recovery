# R4: E1 smoke: all actions, cross-fitted, HumanEvalComm and LiveCodeBench

| | |
|---|---|
| Date | 2026-12-05 |
| Owner | iris |
| Component | recovery |
| Status | smoke |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 4, entry "2026-12-05 16:16" |
| Code | `9e13d1e` plus uncommitted changes in `code.diff`, plus the new files `repro/adapters/{tape,all_actions,e1}.py`, `repro/modal/e1.py` |

**Smoke. Not for conclusions about policies.** 40 tasks per dataset (the first 40, not a random
sample), 2 repeats, rates fitted on a handful of observations. The policy means in
`eval/episodes_*.jsonl.gz` must not be quoted.

## What and why

Does the E1 pipeline (rules, grade, fit, plan, export; `repro/adapters/e1.py`) run end to end on
Modal, and what does it cost in model calls? A failure would be a stage that crashes, a task
error, a planner that sees rates fitted on its own problem, or policies that do not share
their model calls.

## Setup

Qwen2.5-Coder-32B-Instruct, T = 0.7, 4,000 tokens, vLLM on one A100-80GB per stage. Six rules and
a probe, then six planners at give-up prices G = 0, 25, 50, human cost 1.3; 7 actions, 3 model
calls after the first. Ask is available on HumanEvalComm only (this differs from the 14:53
decision in thread 4, which the code does not implement yet). Full details in `config.json`.

## Command

In `config.json` (`command`), in order. Run from the repository root with `MODAL_PROFILE=caiiris`.

## Results

Pipeline:

| Stage | HumanEvalComm | LiveCodeBench |
|---|---|---|
| rules + grading | 40/40 tasks, 0 errors | 40/40 tasks, 0 errors |
| fit | 5 fold files | 5 fold files |
| planners | **killed at 15:25** (workspace out of credits): 79 of 80 episode files written, final grading not run, 136 episodes ungraded | 40/40 tasks, 0 errors |
| export | 2,846 rows (run locally) | 2,280 rows (run locally) |

Model calls (`eval/tape_stats_*.json`; an ask is two requests):

| | HumanEvalComm | LiveCodeBench |
|---|---|---|
| (task, repeat) units | 80 | 80 |
| distinct calls, rules stage | 244 (3.05 per unit) | 147 (1.84 per unit) |
| distinct calls added by the planners at three G | 92 (1.15 per unit) | 37 (0.46 per unit) |
| calls reused from the tape, planner stage | not recorded (killed) | 1,650 |
| prompt / completion tokens per repair, mean | 640 / 348 | 783 / 253 |
| prompt / completion tokens per first attempt, mean | 344 / 116 | 523 / 145 |
| repairs cut off at 4,000 tokens | 4 of 191 | 0 of 88 |

Serving (`eval/vllm_usage.json`, from the vLLM logs in `logs/`):

| Stage | requests | serving min | startup s | container s per request |
|---|---|---|---|---|
| rules, HumanEvalComm | 263 | 10.3 | 148 | 2.36 |
| rules, LiveCodeBench | 147 | 3.3 | 216 | 1.36 |
| planners, HumanEvalComm | 102 | 2.7 | 158 | 1.57 |
| planners, LiveCodeBench | 37 | 1.8 | 166 | 2.97 |

Seconds per request are high for a run this small: the last few long requests hold the server
while nothing else is queued (one HumanEvalComm repair took 187 s). Q13 measured 0.6 to 0.9 s
per request on HumanEvalComm at 32 workers.

A repair often returns its input unchanged (distinct repair calls, `eval/tape_stats_*.json`):

| Repair of | HumanEvalComm | LiveCodeBench |
|---|---|---|
| failing code, first try, no answer | 9 of 28 | 2 of 21 |
| failing code, first try, with the user's answer | 13 of 44 | (no ask) |
| passing code, first try | 25 of 58 | 29 of 50 |
| the same code again after an unchanged result | 49 of 59 | 14 of 17 |

The model's reply in these cases says no change is needed (read by hand, 2 cases). A second try
at the same code and prompt returns it unchanged again in 63 of 76 cases, which is why the
planners no longer take that action (decided after this run; see Caveats).

Rates, pooled over the 80 units of each dataset (successes / n; `fit_recount/`, each task counted
once; far too few for use):

| Rate | HumanEvalComm | LiveCodeBench |
|---|---|---|
| first attempt correct | 49/80 | 63/80 |
| wrong first attempt passes visible tests | 17/31 | 7/17 |
| first repair fixes failing code (plain) | 0/14 | 5/10 |
| first repair after the ask fixes it | 3/19 | - |
| fresh attempt after a failure is correct | 1/36 | 7/15 |
| repair keeps correct code correct | 23/25 | 28/32 |
| repair fixes wrong code that passed | 4/9 | 3/3 |
| retry of unchanged code fixes it (planners do not read this) | 1/21 | 1/3 |

## Checks

On every episode and call of both datasets (1,942 + 1,560 episodes, 336 + 184 calls), no
violation of any of:

- every policy starts from the same first attempt of a (task, repeat);
- two episodes with the same actions and test results hold the same code at every step;
- every version's digest matches the tape entry that made it; the seed in each call record is
  the tape's;
- every planner episode's problem is in its fold's held-out list and not in its training list,
  and its priors and give-up value are that fold's;
- at most 7 actions, 3 model calls after the first, one ask, one rollback; no ask on LiveCodeBench;
- the exported utility equals an independent recomputation from the actions.

`pytest repro/tests`: 359 pass (after the changes listed under Caveats).

## Caveats

- Smoke: first 40 tasks, 2 repeats, thin rates (`--allow-thin`). No policy comparison.
- The HumanEvalComm planner stage is incomplete (credits).
- **Code changed after this run**, so it does not test: the planners' block on repairing code
  whose repair came back unchanged; repair rates counted on first tries only (`fit_recount/` is
  the new counting applied to this run's tape, `fit_at_run/` what the planners used); pooling of
  thin later rounds; the probe on every repeat on LiveCodeBench; the one-step planner's
  look-ahead after a simulated pass (fixed before the run).
- Ask on LiveCodeBench (thread 4, 14:53) is not implemented.
- `logs/calls_*.json` hold the Modal call ids; the tape (model code and replies) is on the
  `fr-results` volume and in `repro/scratch/e1_smoke/`, not in this folder.

## Files

| Path | What |
|---|---|
| `config.json` | setup, hyperparameters, commands |
| `tasks/folds_*.json`, `tasks/split_manifest_*.json` | fold of every problem; task-file hashes (no task text) |
| `eval/tape_stats_*.json` | calls by stage and kind, tokens, latency, unchanged repairs, actions by policy |
| `eval/vllm_usage.json` | requests, serving time, startup per stage |
| `eval/episodes_*.jsonl.gz` | one row per episode and setting, no task text (smoke only) |
| `fit_at_run/`, `fit_recount/` | per-fold rates the planners used; the same tape with the later counting |
| `manifests_*/` | stage manifests (settings, hashes, call counts, errors) |
| `logs/` | Modal call ids, vLLM logs |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

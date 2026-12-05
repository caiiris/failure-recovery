# Q11: E6 pipeline smoke on the HumanEvalComm eval split (12 tasks, 32B, Modal)

| | |
|---|---|
| Date | 2026-12-04 |
| Owner | iris |
| Component | ask |
| Status | smoke |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 7, entry "2026-12-04 21:35" |
| Code | `2d67377` plus uncommitted changes in `code.diff` (committed afterwards as `4b8d7da`) |

## What and why

A pipeline check before the full E6 run (Q12). It runs `evaluate` on the first 12 eval tasks
(3 problems) at two human costs, with the realistic user and, for the first time, controllers
given rates measured on the train split (`--measured-priors`, from Q9). **12 tasks from 3
problems: no number here says anything about the policies.**

What it checks: both runs complete without task errors; the trajectories record the measured
priors; an ask is taken, answered by the simulated user, and priced; the planners' ask
decisions match the offline prediction; the analysis script runs on the output. Any of these
failing would block Q12.

## Setup

- `fit/measured_priors.json` (`repro/ask/hec_priors.py`, Q9 train, damaged descriptions, Beta(1,1)): first-try correct 0.557 (940 / 1,686), false pass 0.281 (209 / 746), plain repair 0.178 (95 / 537). `preserve_correct` 0.95 is Tara's default (unmeasured). Rate after asking 0.354 (`--ask-success`, Q9 `ask_q`).
- Tara's column (the only one where the live runner has ASK), 7 actions, 3 repairs, 1 repeat. Human costs 1.3 and 3.0 in her units; an ask costs 5 × that plus 4.5 (the question call) in paper units.
- Policies: fixed retry (never ask), fixed escalation, always ask, one-step VoI, POMDP.
- Model, decoding, prompts and grader as Q9. The Modal image was rebuilt today (same vLLM 0.34.0; other packages unpinned).

## Command

See `config.json` (`command`). The raw output stays on the Modal volume (`fr-results`, `e6_hec_eval_smoke_q11/`): the trajectories contain HumanEvalComm's descriptions, which we do not redistribute. `eval/episodes.jsonl.gz` is the extract without task text.

## Results

All from `eval/e6_live.txt` and `eval/runs.json`.

- Both runs `complete`, 12 / 12 tasks, 0 task errors, 120 episodes, all `priors_source` `TRAIN_MEASURED`.
- 2 of 12 first attempts failed their visible tests (both on problem 104). On those:
  - human cost 1.3 (ask price 11.0): one-step VoI and the POMDP both ask straight after the failure, as always-ask does;
  - human cost 3.0 (ask price 19.5): the POMDP asks, one-step VoI repairs without asking.
  This is what the offline calculation with these priors predicted, and what A11's thresholds give (one-step stops at 2.6, the POMDP at about 4.0).
- Nobody asks after a visible pass, and nobody asks on the intact descriptions (none of them failed).
- The ask was answered by the simulated user and recorded (questions, answers, quality rating).

## Checks

- **Generation is not reproducible across the two runs.** Same seeds, but only 83% of first attempts are the same code in both runs (10 of 12), so fixed retry's episodes are identical in 83% of cases. Within a run, policies share one first attempt, so within-run paired differences are properly paired. Comparisons across human-cost runs are paired by problem only.
- Throughput: the first run (60 episodes) started 2.8 min before the second, so one 12-task run takes under 3 min after vLLM is up (280 s here).

## Caveats

- 3 problems. Nothing here is a result.
- Sandbox Python on Modal is 3.12; local is 3.11. Q9 also ran on Modal.

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `fit/measured_priors.json` | train-measured rates given to the controllers, with counts and task ids |
| `eval/episodes.jsonl.gz` | one row per episode, without task text |
| `eval/runs.json` | the two `evaluate` manifests, without task text |
| `eval/e6_live.{txt,json,png}` | summary from `repro.analysis.e6_live` |
| `logs/` | `vllm.log`, `modal_launch.log` |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

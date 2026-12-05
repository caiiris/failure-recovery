# Q12: E6 live on the HumanEvalComm eval split (219 tasks, 32B, Modal)

| | |
|---|---|
| Date | 2026-12-04 |
| Owner | iris |
| Component | ask |
| Status | running |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 7, entry "2026-12-04 21:40" |
| Code | `4b8d7da` (`code.diff` holds other sessions' uncommitted files, none used by this run, plus `repro/analysis/e6_live.py`, which only reads the output) |

**Running. Launched 2026-12-04 21:30 PST; no results yet.**

## What and why

E6 on the HumanEvalComm eval split (39 problems, 219 tasks, live). The controllers plan with
rates measured on the train split (Q9) and the realistic simulated user. Questions: when does
each controller ask as the human cost rises (0.5, 1.3, 3, 5 in Tara's units), and how do fixed
retry, fixed escalation, always ask, one-step VoI and the POMDP compare in correctness and
utility?

What it checks, decided before the run:

- When each controller asks. Prediction from the priors and A11: after a visible failure both
  planners ask at 0.5 and 1.3; at 3 the POMDP asks and one-step VoI does not; at 5 neither asks.
- Paired differences in correctness and utility, 95% bootstrap over problems. A difference
  counts only if its interval excludes 0. Utility differences between policies are expected to
  be unresolved with 39 problems (thread 7, 17:19).
- Pipeline failure: a run not `complete`, task errors, or `priors_source` not `TRAIN_MEASURED`.

## Setup

As Q11 (the smoke), with all 219 eval tasks, 3 repeats, four human costs and 32 workers. See
`config.json`.

## Command

See `config.json` (`command`). Raw output: Modal volume `fr-results`, `e6_hec_eval_q12_32b/`.

## Results

None yet.

## To finish

    modal volume get fr-results e6_hec_eval_q12_32b/eval <download>/
    modal volume get fr-results e6_hec_eval_q12_32b/logs <download>/
    .venv/bin/python -m repro.analysis.e6_live extract --raw <download>/eval --out repro/experiments/2026-12-04_Q12_e6_hec_eval_32b/eval/episodes.jsonl.gz
    .venv/bin/python -m repro.analysis.e6_live summarize --episodes repro/experiments/2026-12-04_Q12_e6_hec_eval_32b/eval/episodes.jsonl.gz --out repro/experiments/2026-12-04_Q12_e6_hec_eval_32b/eval

Keep `<download>` outside the repository: the raw trajectories contain HumanEvalComm's
descriptions.

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `fit/measured_priors.json` | train-measured rates given to the controllers |
| `logs/modal_launch.log` | launcher output |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

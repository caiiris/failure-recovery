# Q9: Q9: Q8 rerun at T = 0.7 with a realistic user

| | |
|---|---|
| Date | 2026-12-04 |
| Owner | iris |
| Component | ask |
| Status | running |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread ?, entry "2026-12-04 ..." |
| Code | `25cd7d3` plus uncommitted changes in `code.diff` |

## What and why

Q8 at the decoding of the LCB runs and Q2-Q7 (T = 0.7, 4000 tokens), plus a realistic user who answers only the agent's questions (ask_q). Does ask_q raise repair success on failed damaged-description attempts by more than 6.5 points over a plain repair, and how much of the full-description gain (ask) survives?

What it checks: (which claim, number or pipeline step this run tests, and what result
would count as a failure)

## Setup

Model, data, split and hyperparameters are in `config.json`. Differences from the
shared setup in `repro/PROJECT_PLAN.md`: (none / list)

## Command

Run from the repository root:

```bash
(exact commands, in order)
```

## Results

(Numbers with n and confidence intervals. Each number names the file it comes from.)

## Checks

(Sanity checks run and their outcome: record counts, regrade differences, comparison
with an earlier run or the paper.)

## Caveats

(Anything that limits what this run shows.)

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

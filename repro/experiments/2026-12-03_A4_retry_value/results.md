# A4: Is another attempt worth it after a failed first answer?

| | |
|---|---|
| Date | 2026-12-03 |
| Owner | iris |
| Component | analysis |
| Status | running |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, entry "2026-12-03 21:25: A4, is another attempt worth it after a failed first answer?" |
| Code | `0531116` plus uncommitted changes in `code.diff` |

## What and why

Under the controller's reward (+10/-10) and action costs, what is the net value of repairing, re-sampling or asking after Qwen2.5-Coder-32B's first answer fails the public tests, on post- and pre-release LCB medium?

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

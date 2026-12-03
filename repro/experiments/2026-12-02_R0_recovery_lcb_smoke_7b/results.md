# R0: Recovery pipeline smoke on LCB-medium via the adapter, Qwen-7B

| | |
|---|---|
| Date | 2026-12-02 |
| Owner | iris |
| Component | recovery |
| Status | smoke |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 4, "Run R0, local smoke" |
| Code | `a67f4d4` plus untracked `repro/` (back-filled) |

## What and why

First run of Tara's generate → test → repair collection, fitter and controllers on
LCB-medium through the adapter, with a local 4-bit Qwen-7B and the harness test runner.

What it checks: the pipeline runs unchanged (no edits to `src/`), her fitter's
integrity checks accept the collections, and all three controllers finish.

## Setup

5 training tasks, 3 eval tasks of the 207-problem split; 1 checkpoint probe × 2
continuations per training task; fit thresholds lowered for the smoke. Full list in
`config.json`. Differences from the shared setup: 7B 4-bit model, 8 problems, the
207-problem set (the recovery set is now the 103 post-release problems, see R2).

## Command

See `config.json` (`command`): prepare, collect, fit, evaluate, summarize.

## Results

- Collection: 5/5 graded, 0 errors. 2754 failed all 3 repairs; 2779 passed public
  tests but failed hidden ones (a false pass). (`smoke_ollama/training/`)
- Fitted, smoothed (`smoke_ollama/fitted_model.json`): initial_correct 0.57,
  repair_success 0.11, preserve_correct 0.88, false_pass 0.25, from tiny counts.
- Evaluation (`smoke_ollama/eval/.../analysis/metrics.csv`): 2792 and 2802 solved by all
  three policies on the first try; 2730 solved by none after 3 repairs.

## Checks

First attempt failed in the fitter ("provider response ID was reused": Ollama reuses
3-digit ids). Fixed in the adapter by suffixing a unique id; this run is after the fix.

## Caveats

Graded before D5 with the paper's argv runner, which fails tests whose inputs exceed the
OS argument limit (`EXPERIMENT_LOG.md` thread 3, 20:40); regrade before reusing numbers.
Pipeline check only: 7B, 4-bit, 8 problems.

## Files

| Path | What |
|---|---|
| `tasks/` | task files for the 207 LCB-medium problems |
| `smoke_ollama/training/<qid>/` | per-task collections (trajectories, grading) |
| `smoke_ollama/fitted_model.json` | fitted rates |
| `smoke_ollama/eval/20261203T033951.355157Z/` | evaluation manifest, trajectories, `analysis/` |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

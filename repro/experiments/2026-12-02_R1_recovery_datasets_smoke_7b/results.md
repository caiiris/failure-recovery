# R1: Recovery pipeline smoke on Tara's datasets (fixtures, MBPP), Qwen-7B

| | |
|---|---|
| Date | 2026-12-02 |
| Owner | iris |
| Component | recovery |
| Status | smoke |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 4, "2026-12-02 19:55: Dataset choice in the adapter" |
| Code | `a67f4d4` plus untracked `repro/` (back-filled) |

## What and why

Checks the adapter's dataset choices: Tara's smoke fixtures and her MBPP subset, run
with her prompts and decoding through the subprocess version of her test runner, plus
a regenerated LCB task set.

What it checks: task files pass her validators, LCB task generation is deterministic,
and collect / evaluate / summarize work on her datasets.

## Setup

Local Ollama Qwen-7B, T = 0.2, 1024 max tokens (her defaults), up to 3 repairs,
assumed priors (no fit). Collect `--limit 5`, evaluate `--limit 3`.

## Command

See `config.json` (`command`).

## Results

- Fixtures: 2/2 training tasks graded (the fixture split has 2), 3/3 eval tasks solved
  by all three policies.
- MBPP: 5/5 training tasks graded, 3/3 eval tasks solved by all three policies.
- `lcb/tasks/public_tasks.jsonl` is byte-identical to R0's.

## Checks

`summarize_real.py` runs on the MBPP evaluation output.

## Caveats

Pipeline check only. MBPP is old and easy for a 32B model and its tests are public, so
it is a secondary dataset.

## Files

| Path | What |
|---|---|
| `fixtures/tasks/`, `fixtures/smoke/` | fixture tasks; collect (`training/`) and eval output |
| `mbpp/mbpp_source/` | pinned sanitized MBPP and its license |
| `mbpp/tasks/`, `mbpp/smoke/` | MBPP 20 / 20 task files; collect and eval output |
| `lcb/tasks/` | LCB-medium task files (determinism check) |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

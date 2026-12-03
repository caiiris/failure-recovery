# S1: LCB generation smoke, Qwen-7B, 5 problems

| | |
|---|---|
| Date | 2026-11-16 |
| Owner | iris |
| Component | baseline |
| Status | invalid (harness artifact; superseded by S2) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 2, "2026-11-16: Run S1" |
| Code | before `repro/` was in git (back-filled) |

## What and why

First end-to-end check of candidate generation and scoring on LCB-medium with a local
4-bit Qwen-7B, using the paper's loader, prompt, extraction and critics.

What it checks: that records come out in the paper's schema with plausible rates.
It failed that check, which is why it is kept.

## Setup

Ollama `qwen2.5-coder:7b-instruct` (Q4_K_M), T = 0.7, 4000 max tokens, 3 candidates,
seed 42, paper's unmodified test runner (`--harness repo`). Problems 2833, 2916, 3200,
3492, 3794. Differences from the shared setup: 7B 4-bit model (D2), 5 problems.

## Command

```bash
.venv/bin/python -m repro.lcb.generate --n-instances 5 --out repro/experiments/2026-11-16_S1_lcb_smoke_7b --harness repo
```

## Results

From `qwen25_7b_ollama/critic_results.jsonl`: Y = 1 on 0/15 candidates, syntax pass
14/15, public tests pass 0/15.

## Checks

Every candidate crashed with `NameError: name 'List' is not defined` before any test
ran: the paper's test driver imports only `sys, json`. Regrading the saved responses
with the LiveCodeBench import header gives Y = 1 on 1/15 (2916 p2). This led to
decision D3.

## Caveats

Invalid as a measurement. Kept as the evidence for D3.

## Files

| Path | What |
|---|---|
| `qwen25_7b_ollama/critic_results.jsonl` | records |
| `qwen25_7b_ollama/critic_results.regraded.jsonl` | regrade with `repro/` code, paper harness (0 differences) |
| `qwen25_7b_ollama/raw_responses/` | raw model outputs |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

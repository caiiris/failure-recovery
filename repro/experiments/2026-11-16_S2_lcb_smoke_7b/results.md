# S2: LCB generation smoke, Qwen-7B, 20 problems (with heuristics H1 and plots P1)

| | |
|---|---|
| Date | 2026-11-16 |
| Owner | iris |
| Component | baseline |
| Status | smoke |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 2 "Run S2"; thread 3 "Run H1", "Plots P1" |
| Code | before `repro/` was in git (back-filled); later regrades with current code give 0 differences |

## What and why

Pipeline check for the baseline after fixing the test harness (D3): generate 3
candidates for 20 LCB-medium problems with a local 4-bit Qwen-7B, score them, replay the
heuristic policies and plot. Also the fixture several tests use (`repro/tests/`).

What it checks: plausible rates; our heuristics reproduce the paper's own policy code
on real pools; the qualitative regime results of the paper (always-verify wins when
verification is cheap, public-test gating wins when it is expensive).

## Setup

Ollama `qwen2.5-coder:7b-instruct` (Q4_K_M), T = 0.7, 4000 max tokens, 3 candidates,
seed 42, harness `lcb_prelude`. Hidden-only label. Differences from the shared setup:
7B 4-bit model (D2), 20 problems.

## Command

See `config.json` (`command`), in order: generate, regrade, heuristics, plots.

## Results

From `qwen25_7b_ollama/critic_results.jsonl` and `heuristics.json` (`cohorts.all`, 60
candidates):

- Y = 1 on 15/60, prior 0.258; syntax passes 60/60 (γ_syn −0.038); public tests
  TP 12, FP 11, FN 3, TN 34, γ_test +0.509 (paper's 32B: 0.766).
- Fast oracle: always_verify 20.0 is best; gate_syn 19.0 (−1, exactly C_syn).
- Slow oracle: gate_test_repo −37.6, Δ +27.4 [+10.7, +43.2] vs always_verify −65.0.

## Checks

- Regrade: 0 field differences.
- `always_verify`, `best_of_3_repo`, `gate_syn`, `gate_test_repo`: same mean utility,
  Δ and CI as the paper's `simulate_policy` on these pools; prior and γ identical to the
  paper's `compute_likelihoods`.

## Caveats

Graded before D5 with the paper's argv runner, which fails tests whose inputs exceed the
OS argument limit (`EXPERIMENT_LOG.md` thread 3, 20:40); regrade before reusing numbers.
7B, 4-bit, 20 problems: not comparable to paper numbers. 3 candidates fail a public
example but pass all hidden tests (D4, motivation for the strict label).

## Files

| Path | What |
|---|---|
| `qwen25_7b_ollama/critic_results.jsonl` | candidate records |
| `qwen25_7b_ollama/critic_results.regraded.jsonl` | regrade |
| `qwen25_7b_ollama/raw_responses/` | raw model outputs |
| `qwen25_7b_ollama/heuristics.json` | H1 |
| `qwen25_7b_ollama/delta.png`, `cver_sweep.png` | P1 |
| `run.log` | generation log |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

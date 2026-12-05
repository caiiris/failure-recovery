# F1: Baseline replication, LCB-medium, 207 problems, Qwen2.5-Coder-32B bf16 (Modal)

| | |
|---|---|
| Date | 2026-12-02 |
| Owner | iris |
| Component | baseline |
| Status | audited (Megha Prasad, 12-03); E0 done (12-04). `config.json` keeps `pilot` because generation ran from uncommitted code, which `new_experiment --check` does not allow for `final` |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 3: "20:30: F1 results", "20:40: prior gap explained", "21:15: F1 regraded with the shared grader; γ_test discrepancy" |
| Code | `a67f4d4` plus untracked `repro/` at 19:41 (see `config.json` git note); regrade at 20:43 with `repro/lcb/grader.py` |

> **Grading note (read first).** The paper's test runner passes each test's
> arguments as one command-line argument. Linux rejects one argument over 128 KB,
> macOS over ~1 MB, and the runner counts the error as a failed test (100 of the 207
> problems have a hidden test over 128 KB). Generation on Modal graded this way and
> got prior 0.24. Every number below comes from a regrade of the same saved responses
> with the shared grader `repro/lcb/grader.py` (D5: arguments via a temp file),
> which reproduces the paper's prior exactly. The original Linux-graded files are
> kept with the suffix `.argv_linux`; do not use them for results.

## What and why

The main baseline run: the paper's LCB-medium setting with the model the paper used.
3 candidates per problem for all 207 problems, scored with the paper's critics and
verifier, then every heuristic policy replayed under the fast and slow oracle costs.

What it checks: whether we reproduce the paper's calibration for this cell (Table 5
prior 0.484 [0.44, 0.53]; Table 6 γ_test 0.766) and its heuristic deltas (Table 7,
LCB-medium, which are fast-oracle numbers: best-of-3 −21.9, syntax gate −1.0,
public-test gate −4.3). A prior well outside the paper's CI means some part of the
setup differs from theirs.

## Setup

Shared setup (`repro/PROJECT_PLAN.md`): Qwen2.5-Coder-32B-Instruct bf16 on vLLM 0.34.0,
paper prompt, T = 0.7, 4000 max tokens. Grader: `repro/lcb/grader.py` (paper's runner,
arguments via file, D5) with the LiveCodeBench import header (D3), first 12 hidden
tests, 5 s per test; regraded on macOS with 6 workers. Also graded without the import
header (`--harness repo`). Full list in `config.json`.

## Command

See `config.json` (`command`). Everything after generation reruns without a GPU from
`raw_responses/`.

## Results

Generation: 621/621 candidates, 0 failed requests, all `finish_reason = stop`.
Grading (`qwen25_32b/critic_results.jsonl`): syntax passes 621/621, public tests
352/621, hidden tests 303/621. ≥1 correct candidate on 121/207 problems; first
candidate correct on 98/207.

All intervals are 95% bootstrap CIs resampling problems (B = 1000, seed 42).

Calibration on the paper's 155 train problems (`heuristics.json`,
`cohorts.heldout.calibration` and `calibration_ci95`), hidden-only label:

| | Ours | 95% CI | Paper | Paper inside our CI? |
|---|---|---|---|---|
| Correct candidates | 225/465 | | 225/465 (from its prior) | |
| Prior | 0.4839 | [0.413, 0.552] | 0.4839 (Table 5: 0.484 [0.44, 0.53]) | yes |
| γ_syn | −0.000 | | −0.000 | yes |
| P(public pass \| correct), p1 | 0.991 | [0.980, 0.996] | 0.956 | **no** |
| P(public pass \| wrong), p0 | 0.165 | [0.100, 0.229] | 0.190 | yes |
| γ_test = p1 − p0 | 0.826 | [0.764, 0.891] | 0.766 (Table 6) | yes, at the edge |

The paper's counts are recovered from its Beta(1,1) estimates: prior 226/467,
p1 217/227 (216 of 225 correct candidates pass public tests), p0 46/242 (45 of 240
wrong ones). Ours: 224 of 225 and 39 of 240.

Δ vs always-verify, held-out 52 problems, fast oracle, paired bootstrap 95% CI:

| Policy | Ours, hidden-only (`heuristics.json`) | Ours, strict (`heuristics_strict.json`) | No import header (`heuristics_repo_harness.json`) | Paper Table 7 |
|---|---|---|---|---|
| best_of_3_repo | −20.0 [−31.5, −8.5] | −20.0 [−29.7, −8.5] | −21.9 [−33.5, −10.4] | −21.9 |
| gate_syn | −1.0 | −1.0 | −1.0 | −1.0 |
| gate_test (= gate_test_repo in this regime) | −4.9 [−14.4, +4.5] | −1.1 [−7.7, +6.4] | −4.9 [−14.4, +4.5] | −4.3 |
| fixed_pipeline (ours: syntax AND public tests) | −6.8 [−16.4, +2.6] | −2.9 [−9.7, +4.5] | −6.8 [−16.4, +2.6] | not comparable |

All three comparable Table 7 values lie inside our CIs.

Slow oracle, held-out, hidden-only (`heuristics.json`): public-test gating beats
always-verify, gate_test_repo +21.2 [+10.3, +32.0], gate_test +19.4 [+8.7, +30.0]. The
paper does not report slow-oracle LCB numbers.

All 207 problems, hidden-only: prior 0.488 [0.429, 0.546], γ_test 0.796
[0.724, 0.857].

Post-release subset, 45 problems dated after 2024-11-12
(`heuristics_post_release_hidden.json`): 15/135 correct, prior 0.117 [0.051, 0.204];
the 162 earlier problems: 288/486, prior 0.592. Fast-oracle Δ on all 45:
best_of_3_repo −20.0 [−28.9, −11.1], gate_test −12.8 [−20.3, −4.7].

## Checks

- Shared-grader regrade vs the diagnostic no-argv-limit regrade (20:40): 0 differences
  in Y, syntax, public tests, pass rates, code length on 621 records.
- Shared grader vs original Linux grading: 156 candidates 0 → 1, none 1 → 0; public
  test results identical (public tests are small).
- Generation fields (tokens, finish_reason, request seed) copied into the regrade for
  621/621 records. All records carry `grader: lcb_args_file_v1`.
- Earlier regrade with 8 workers and no GPU load: 0 differences (timeouts were not an
  issue).
- The import header matters little for the 32B model (303 vs 299 correct).

## Caveats

- **p1 does not match the paper** (0.991 [0.980, 0.996] vs 0.956): the paper has 9 of
  225 correct candidates failing a public test, we have 1. γ_test and p0 are within
  our CIs. Not the import header (no-header grading: p1 0.991) and not grading load
  (0 regrade differences). Their per-candidate records are in a private wandb
  project, so the cause cannot be checked. Possible causes: public-test timeouts in
  their grading, a different LiveCodeBench snapshot (ours is pinned at `0fe84c39`),
  sampling. Effect on Table 7 is small (public-test gate −4.9 vs −4.3). Log thread 3,
  21:15.
- The prior match is the strong evidence. The Table 7 match is weaker: best-of-3's Δ
  is close to −2·C_gen whatever the prior, and gate_syn is exactly −C_syn.
- Contamination: the post-release prior (0.12) is far below the pre-release one
  (0.59). Older problems may be in the training data, or newer ones are harder; the
  recovery runs on post-release problems will see few first-try successes.
- 52 held-out problems: wide CIs; 11 held-out post-release problems: very wide.
- A FarmShare submission of the same run (job 2060084, thread 2) was also called F1;
  this Modal run is the one that completed.

## Files

| Path | What |
|---|---|
| `qwen25_32b/critic_results.jsonl` | candidate records, shared grader with import header (use this) |
| `qwen25_32b/critic_results.repo_harness.jsonl` | shared grader, no import header |
| `qwen25_32b/heuristics.json`, `heuristics_strict.json`, `heuristics_repo_harness.json` | policies, Δ, CIs, prior, γ with CIs; all and held-out cohorts |
| `qwen25_32b/heuristics_post_release_{hidden,strict}.json` | 45 post-release problems |
| `qwen25_32b/delta.png`, `cver_sweep.png` | plots from `critic_results.jsonl` |
| `qwen25_32b/raw_responses/` | raw model outputs (621) |
| `qwen25_32b/*.argv_linux.*` | original Linux (argv) grading as generated on Modal, its regrade, heuristics and plots; superseded |
| `qwen25_32b/critic_results.regraded_macos.jsonl`, `heuristics_macos_grading.json` | diagnostic: argv grading on macOS |
| `qwen25_32b/critic_results.regraded_no_arg_limit.jsonl`, `heuristics_no_arg_limit{,_strict}.json` | diagnostic regrade from 20:40; identical to `critic_results.jsonl` |
| `run.log`, `regrade*.log`, `vllm.log` | logs from Modal |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|
| Megha Prasad | 2026-12-03 | Recounted counts, calibration (prior, p0, p1, γ_test), fast-oracle held-out deltas and regrade differences from `qwen25_32b/critic_results.jsonl`; checked post-release and strict numbers against the saved JSONs. Not checked: paper Table 5, 6 and 7 values, release dates of the 45 post-release problems, that the recorded commit reproduces the files. | Numbers match `results.md` |

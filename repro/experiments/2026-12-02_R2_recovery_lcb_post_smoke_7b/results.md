# R2: Recovery pipeline smoke on the 103 post-release LeetCode problems, Qwen-7B

| | |
|---|---|
| Date | 2026-12-02 |
| Owner | iris |
| Component | recovery |
| Status | smoke |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 4, "2026-12-02 20:10: Post-release problem set" |
| Code | `a67f4d4` plus untracked `repro/` (back-filled) |

## What and why

The recovery experiments moved to LeetCode problems released after Qwen2.5-Coder-32B
(2024-11-12), all difficulties, to avoid training-data contamination. This run checks
the new problem set end to end with a local model.

What it checks: the selection (103 problems, 77 / 26, all after the cutoff), and that
collect, evaluate and summarize work on it.

## Setup

Local Ollama Qwen-7B, T = 0.7, 1500 max tokens (lowered for speed), up to 3 repairs,
assumed priors. 4 training tasks, 2 eval tasks, fixed_retry and pomdp only.

## Command

See `config.json` (`command`).

## Results

- Collection: 4/4 graded, 0 errors (`smoke_ollama/train/`).
- Evaluation (`smoke_ollama/eval/20261203T040559.473025Z/analysis/metrics.csv`): 3613
  and 3616 unsolved by both policies after 3 repairs.
- Benchmark name recorded as `livecodebench_leetcode_all_v1-v6_after_2024-11-12`.

## Checks

`pytest repro/tests`: 40 pass, including `test_post_release_selection`.

## Caveats

Pipeline check only. Graded before D5, with the paper's argv runner, which fails tests
whose inputs exceed the OS argument limit (`EXPERIMENT_LOG.md` thread 3, 20:40);
regrade before using any number. Post-release problems are much harder for the model:
in F1 (32B, shared grader) the prior on the 45 post-release medium problems is 0.117
[0.051, 0.204] vs 0.592 on the 162 earlier ones, so expect few first-try successes in
the full recovery run.

## Files

| Path | What |
|---|---|
| `tasks/` | task files for the 103 problems |
| `smoke_ollama/train/<qid>/` | per-task collections |
| `smoke_ollama/eval/20261203T040559.473025Z/` | evaluation manifest, trajectories, `analysis/` |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

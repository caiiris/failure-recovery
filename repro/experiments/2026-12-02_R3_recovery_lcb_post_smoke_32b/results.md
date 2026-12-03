# R3: E1 smoke on Modal: collect + fit, 20 post-release train problems, Qwen-32B

| | |
|---|---|
| Date | 2026-12-02 |
| Owner | iris |
| Component | recovery |
| Status | smoke |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 4, "2026-12-02 21:55: R3, E1 smoke on Modal (collect + fit)" |
| Code | `a1d629d` plus uncommitted changes in `code.diff` |

## What and why

First run of the recovery job on Modal (`repro/modal/recovery.py`) with the 32B model,
collection and fit only (no evaluation, so no cost column is involved).

What it checks: the job starts, serves the model, collects and grades training
trajectories without errors, and Tara's fitter accepts 20 post-release training
problems. Failure would be a crash, collection or grading errors, or a refused fit.

## Setup

Qwen2.5-Coder-32B-Instruct bf16 on vLLM 0.34.0 (1x A100-80GB), T = 0.7, 4000 max
tokens, up to 3 repairs, one checkpoint probe per task with 2 continuations. Shared
grader (D5) with the import header, first 12 hidden tests, 5 s per test. Label: strict
(public AND hidden). First 20 of the 77 training problems of the post-release set (all
difficulties). Differences from the shared setup: 20 of 77 training problems; no
evaluation. Full list in `config.json`.

## Command

```bash
modal run --detach repro/modal/recovery.py::run --stage collect,fit --n-train 20 --out /results/recovery_lcb_post_smoke_32b
cd /tmp && modal volume get fr-results recovery_lcb_post_smoke_32b
cp -R /tmp/recovery_lcb_post_smoke_32b/* repro/experiments/2026-12-02_R3_recovery_lcb_post_smoke_32b/
```

Inside the container the job runs `repro.adapters.run prepare`, `collect` (twice, the
second pass only redoes ungraded tasks) and `fit`; see `repro/modal/recovery.py`.

## Results

Pipeline: vLLM up after 170 s; 20/20 tasks collected and graded, 0 collection errors,
0 grading errors; fit status `minimum_support_met`, no support issues
(`fit/fitted_model.json`). Modal app lifetime 13 min (21:37–21:50), including image build.

Fitted rates (`fit/fitted_model.json`, `parameters` and `counts`; Beta(1,1) smoothing):

| Rate | Raw count | Fitted | Meaning |
|---|---|---|---|
| initial_correct | 6/20 problems | 0.318 | first sample correct (strict) |
| repair_success | 2/58 repairs on wrong code | 0.050 | a repair makes wrong code correct |
| preserve_correct | 9/12 repairs on correct code | 0.714 | a repair keeps correct code correct |
| false_pass | 8/54 wrong code versions | 0.161 | wrong code passes the public tests |
| true_pass | structural | 1.0 | correct (strict) code passes public tests by definition |

No confidence intervals: this is a pipeline check on 20 problems, and the
observations within a problem (natural repairs, checkpoint probes) are correlated. Do
not compare these rates with other runs.

Public-test results along each problem's main trajectory (passed/total, first sample
then after each repair; `train/<qid>/trajectory000/trajectory.json`): 8 problems pass
at once; 3 go to a full public pass after one repair (3562, 3651, 3657); the other 9
stay failing through 3 repairs.

## Checks

- Repairs are real model output: 30 repair calls on main trajectories, all non-empty
  code, 29 `finish_reason = stop`, 1 `length`. 10 of 30 returned code identical to
  the code they were asked to fix.
- The repair prompt contains the problem and the first failing public test (checked
  on 3562).
- Second collection pass: 0 tasks to redo.

## Caveats

- **Repairs almost never produce correct code** (2/58). Several repairs make the
  public examples pass without passing the hidden tests, and a third return the code
  unchanged. If this holds on the full 77, debugging will rarely pay in any cost
  column, and E1 will mostly be about when to test, submit or give up. It is also the
  question E3 asks (repair success by attempt).
- Why repairs fail (main trajectories, 30 repairs on 12 failing problems; offline
  look at `trajectory.json` and `grading.json`): all hidden failures are wrong
  answers, no timeouts or crashes. Repairs are small local edits (an index, a `<` to
  `<=`, an unpacking fix) on code whose approach is wrong, so the hidden pass count
  rarely moves (3621 stays 5/12, 3649 10/12, 3655 7/12 across all repairs). The
  feedback is one failing example out of 2–3, and fixing that example is not
  enough (3562 0/12 to 7/12 hidden, 3657 4/12 to 3/12). The repair prompt asks for
  code only and shows only the latest code, so once a repair returns the same code
  the next prompt is the same and the model repeats it (10/30 identical, 5
  problems). No hard-coding of expected outputs seen.
- Repairs break correct code 3 times in 12; with false_pass 0.16, testing after a
  repair matters.
- 20 problems, first 20 of the training split by order, not a random subset.
- `initial_correct` here (6/20, all difficulties) is not comparable with F1's
  post-release prior (0.117, medium only, hidden-only label).

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `tasks/` | task files for the 103 problems |
| `train/<qid>/` | per-task collection: `trajectory000/` (main trajectory), `branches/` (checkpoint probes), grading |
| `fit/fitted_model.json` | fitted rates, raw counts, support |
| `logs/vllm.log` | vLLM server log |
| `code.diff` | uncommitted code at launch |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

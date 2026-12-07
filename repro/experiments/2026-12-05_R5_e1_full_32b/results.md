# R5: E1 full run: all actions, cross-fitted, HumanEvalComm and LiveCodeBench (user set)

| | |
|---|---|
| Date | 2026-12-05 |
| Owner | iris |
| Component | recovery |
| Status | pilot (the full run, every task; `final` once audited and Tara has confirmed the planner changes) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 4, entry "2026-12-05 21:10" |
| Code | `94af90d` |

## What and why

With every action available and rates fitted on other folds, does the POMDP planner beat the best fixed rule on utility at give-up prices 0, 25 and 50?

What it checks: E1, the one live protocol per task set with every action (submit, give up, test,
repair, rollback, fresh attempt, ask). Primary comparison, fixed before the run in
`repro/analysis/e1_summary.py`: `pomdp` minus the best rule chosen on the other folds, utility, at
each give-up price (three per task set). An interval that includes or lies below zero means the
planner does not beat the best fixed rule there.

## Setup

Model, data, split and hyperparameters are in `config.json`. Task sets: HumanEvalComm
(899 tasks, 157 problems) and `lcb_user` (265 LiveCodeBench problems whose simulated user answers
from up to 5 ungraded hidden tests). `lcb_no_user` (179 problems) is not part of this run. No live
check preceded the run (Iris: "no just full run"); the code is the one smoked in R4 plus the
changes in log entries 16:16 and 16:48, which had only unit tests and a canned-model dry run.

## Command

Run from the repository root:

```bash
MODAL_PROFILE=iriscai ~/.cache/fr-modal-client/bin/python repro/experiments/2026-12-05_R5_e1_full_32b/driver.py \
    --name hec --tasks repro/data/e1/hec --shards "0,1,2,3,4"
MODAL_PROFILE=iriscai ~/.cache/fr-modal-client/bin/python repro/experiments/2026-12-05_R5_e1_full_32b/driver.py \
    --name lcb_user --tasks repro/data/e1/lcb_user --shards "0 1 2,3 4"
# the drivers stopped at 17:52 with the rules calls still running and were started again at 18:10 with --attach
# lcb_user rules, first pass: 28 of 265 tasks failed on a request timeout (300 s, the agent's maximum; 32 parallel
# requests at about 13 tokens/s each). Run again for those tasks only with --extra "--workers 8": all finished.
# (An attempt with --extra "--timeout 1200" stopped at start-up: src/qwen_agent.py allows at most 300.)
.venv/bin/python -m repro.analysis.e1_summary --episodes <run>/eval/episodes_hec.jsonl.gz --dataset humanevalcomm --out <run>/eval/summary_hec
.venv/bin/python -m repro.analysis.e1_summary --episodes <run>/eval/episodes_lcb_user.jsonl.gz --dataset lcb_user --out <run>/eval/summary_lcb_user
```

## Results

Unit: problem. Means over problems, 95% bootstrap over problems (B = 10,000), paired by (task, repeat).
Utility in paper units; human cost 1.3. Source: `eval/summary_hec.txt`, `eval/summary_lcb_user.txt`.

**Primary: `pomdp` minus the best rule chosen on the other folds, utility**

| Task set | G | `pomdp` | best rule (chosen on other folds) | difference |
|---|---|---|---|---|
| HumanEvalComm (157 problems, 2,697 episodes per policy) | 0 | 22.5 [19.0, 26.0] | `test_only`, all folds | 0.0 [0.0, 0.0] |
| | 25 | 17.8 [13.1, 22.5] | `always_ask` (3 folds), `fixed_escalation` (2) | 1.7 [0.9, 2.5] |
| | 50 | 14.7 [9.4, 19.8] | `always_ask` (3 folds), `fixed_escalation` (2) | 0.8 [-0.1, 1.7] |
| `lcb_user` (265 problems, 795 episodes per policy) | 0 | 9.5 [5.8, 13.2] | `test_only`, all folds | 0.0 [0.0, 0.0] |
| | 25 | -2.9 [-7.3, 1.6] | `test_only`, all folds | 0.0 [0.0, 0.0] |
| | 50 | -13.3 [-18.7, -7.6] | `submit_untested`, all folds | 0.0 [0.0, 0.0] |

- HumanEvalComm: the planner equals `test_only` at G = 0, beats the best rule at G = 25, and is not
  distinguishable from it at G = 50. At G = 25 it submits correct code as often as the ask rules
  (0.716 against 0.727 for `always_ask`) with fewer asks (0.20 against 0.28 per episode).
- `lcb_user`: the planner takes no recovery action at any price. It is `test_only` at G = 0 and 25
  and `submit_untested` at G = 50, action for action, so every difference is exactly zero. The
  fitted rates explain it: a first plain repair fixes 5% of wrong code, a repair after asking 6%
  (fold 0: 16 of 314, 29 of 535; `fit_lcb_user/`). Every rule that repairs or asks has lower
  utility than `test_only` at every price.

**Secondary (uncorrected), HumanEvalComm, `pomdp` minus the other policy, utility**

| | G = 25 | G = 50 |
|---|---|---|
| `one_step_voi` | 2.2 [0.6, 3.8] | -0.3 [-1.4, 0.7] |
| `pomdp_no_ask` | 0.6 [-0.4, 1.6] | 3.5 [2.1, 5.0] |
| `pomdp_no_resample` | 0.0 [0.0, 0.0] | -0.0 [-0.1, -0.0] |
| `pomdp_no_rollback` | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| `pomdp_constant` (constant repair rates) | 3.1 [1.8, 4.5] | 2.0 [0.9, 3.1] |

On `lcb_user` the only non-zero planner difference is `pomdp` minus `pomdp_constant` at G = 0: 1.0 [0.1, 1.9].

**Wrong first attempts that pass the visible tests** (`eval/false_pass.json`; first attempts are the
same under every policy; intervals: bootstrap over problems, B = 2,000)

| Task set | first attempts | wrong | wrong and pass visible tests | share of wrong | share of all |
|---|---|---|---|---|---|
| HumanEvalComm | 2,697 | 1,047 | 314 | 0.300 [0.231, 0.370] | 0.116 [0.086, 0.152] |
| `lcb_user` | 795 | 503 | 109 | 0.217 [0.165, 0.267] | 0.137 [0.102, 0.171] |

No rule and no planner except one ablation ends with correct code in any of these episodes: 0 of
314 and 0 of 109 at every price. (Corrected 12-07 03:19: this said "every planner". `pomdp_constant`
on `lcb_user` at G = 0 repairs the passing code in 20 of the 109 episodes and fixes 1; every other
policy submits at once in all of them. No policy asks after a pass, so asking after a pass is
untested. The probe rule, not a compared policy, fixes 9 of 108 and 4 of 109.) The rules submit as
soon as the visible tests pass. The other planners may repair passing code and never do, because the measured repair of wrong code that passes fixes it
rarely (fold 0 training data: 8 of 93 on HumanEvalComm, 4 of 97 on `lcb_user`) and a repair of
correct code breaks it in 4% and 14% of cases. Of what `test_only` submits, 16% (314 of 1,964) is
wrong on HumanEvalComm and 27% (109 of 401) on `lcb_user`. By HumanEvalComm category the share of
wrong first attempts that pass ranges from 0.19 (`2cp`, `3acp`) to 0.51 (`original`, 31 of 61).

## Checks

- Completeness: every (task, repeat) has every policy at every price: 2,697 pairs on HumanEvalComm
  (36 rows each, 39 on the probe repeat), 795 on `lcb_user` (39 each). 0 episodes without grades.
- Same first attempt (correctness and visible result) under every policy of a (task, repeat): 0 differ.
- Budget: at most 7 actions before the final submit or give-up, at most 3 model calls after the first: 0 over.
- Folds: 0 tasks in two folds, 0 problems in two folds; `fit` passed its minimum support of 30 for
  every rate on both sets.
- Not repeated here from R4: the recomputation of utility from the actions and the check that the
  same actions give the same code.

## Caveats

- One model (Qwen2.5-Coder-32B), simulated users, 3 repeats.
- No live check before the run. The planner changes made after the R4 smoke (log 16:16, 16:48) ran
  live here for the first time; Tara has not yet confirmed them.
- 28 `lcb_user` tasks were finished in a second pass with 8 parallel requests instead of 32. A
  call's seed and prompt do not depend on the load, so the results should not; this is not tested.
- HumanEvalComm `original` tasks have no user; rates pool damaged and original descriptions.
- Secondary differences and per-category numbers are uncorrected.
- `lcb_no_user` (179 problems) was not run.
- GPU time, from the call times: about 8 A100-hours. The workspace's bill was not read.

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `driver.py` | runs the stages of one task set in order on Modal |
| `logs/calls_*.json`, `logs/driver_*.log` | Modal call ids and stage progress |
| `tasks/` | folds and split manifests (no task text) |
| `eval/episodes_<set>.jsonl.gz` | one row per episode and price, no task text |
| `eval/summary_<set>.txt`, `.json` | tables from `repro/analysis/e1_summary.py` |
| `eval/false_pass.json` | wrong first attempts that pass the visible tests, overall and by stratum |
| `fit_<set>/`, `manifests_<set>/` | rates per fold with counts; stage manifests |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

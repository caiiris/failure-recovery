# A20: Evaluation of the saved Qwen experiments

| | |
|---|---|
| Date | 2026-12-06 |
| Owner | Tara |
| Component | analysis |
| Status | pilot: offline calculations completed; full code-level audit unavailable |
| Sources | R5 primary; Q13 and A19 supplemental |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, A20 |
| Code | Analysis revision and source hashes are recorded in `config.json` |

## What and why

Evaluate the actual Qwen runs saved in GitHub: check exported scores, reproduce
policy comparisons, examine repair behavior, and change the cost weights of
recorded fixed rules. No model calls or candidate execution occur. The original
run files are unchanged.

What it checks: whether POMDP improves utility or correctness over the fixed
rules and one-step VoI. The primary comparison remains R5's: POMDP minus the
fixed rule chosen using other folds, at each dataset and give-up penalty.

## Setup

R5 records Qwen2.5-Coder-32B-Instruct, bfloat16, temperature 0.7 and at most
4,000 output tokens. HumanEvalComm has 899 task variants of 157 problems;
the LiveCodeBench user subset has 265 problems. Both use three repeats and
five problem-level folds. No tasks, folds or fitted rates are changed.

Each problem has equal weight, averaging its variants and repeats first.
Intervals use 10,000 bootstrap resamples of problems, seed 238. The six primary
utility comparisons also receive Bonferroni-adjusted percentile intervals.
Model fits and rule choices are fixed during bootstrapping; uncertainty from
refitting the models is not included.

Costs are abstract points: reward 100, submission 50, test 2, repair or fresh
attempt 4.5, rollback 2.75, and ASK 11 (human price 6.5 plus the agent's question
call 4.5). Initial generation is free under every policy's scoring convention.
These weights are preferences, not measured dollars or human time.

## Commands

Run from the repository root. `repro/EVALUATION.md` has copyable commands;
`config.json` records the exact commands and analysis environment. The helpers
read saved data only; the cost sweep never runs a planner at new prices.

## Results

POMDP minus the fixed rule selected on other folds, in utility points per problem.
Source: `eval/evaluation.json` and `eval/tables.md`.

| Dataset | Give-up penalty | Difference | Marginal 95% interval | Six-comparison adjusted interval |
|---|---:|---:|---:|---:|
| HumanEvalComm | 0 | 0.00 | [0.00, 0.00] | [0.00, 0.00] |
| HumanEvalComm | 25 | 1.67 | [0.86, 2.50] | [0.61, 2.81] |
| HumanEvalComm | 50 | 0.78 | [-0.07, 1.65] | [-0.33, 1.96] |
| LiveCodeBench user subset | 0 | 0.00 | [0.00, 0.00] | [0.00, 0.00] |
| LiveCodeBench user subset | 25 | 0.00 | [0.00, 0.00] | [0.00, 0.00] |
| LiveCodeBench user subset | 50 | 0.00 | [0.00, 0.00] | [0.00, 0.00] |

At HumanEvalComm penalty 25 the utility gain is supported, but the correctness
difference is -0.41 percentage points, with a marginal interval of approximately
[-1.20, 0.39]. This does not establish a correctness gain. At penalty 50 the
utility difference is unresolved. On LiveCodeBench the policies take the same
actions as the selected rule, giving exact zero differences on these episodes.

At penalty 25 on HumanEvalComm, POMDP submits correct code in 71.6% of episodes,
against 72.7% for always-ask, while requesting less help (0.20 versus 0.28 asks
per episode). This describes a cost/correctness tradeoff. All twelve policies,
three penalties and paired intervals appear in the full tables.

The measured cost sweep has 60 cells per dataset, 120 total: submission costs
5, 25, 50, 75 and 90; model-call costs 1, 4.5, 10 and 20; give-up penalties
0, 25 and 50. Test, human and rollback prices remain fixed. ASK's question call
changes with the model-call price. This exactly reprices six recorded fixed
rules, deduplicating copies across original price settings. Grid rankings are
exploratory; anchor cells have paired problem-bootstrap intervals. This is not
an optimized POMDP regime map. Source: `eval/cost_sweep/`.

Repair-by-round analysis was rerun from R5's saved version labels. On
HumanEvalComm, pooled plain-repair success is 18.0%, 5.0% and 2.9% across rounds;
after asking it is 37.9%, 6.5% and 2.6%. Later rounds reach selected problems
whose earlier attempts failed. The decline alone does not prove repetition
causes worse repairs. Matched-problem checks and intervals are in `eval/recovery/`.

Q13 remains separate and exploratory: 17,235 of 18,396 planned episodes finished;
the balanced cohort has 175 variants of 36 problems. Credit exhaustion makes
completion selective. Its corrected POMDP has no resolved utility advantage
over always-ask across the saved prices. A19 contains eight actual CPU PPO
runs in an older fitted simulator; its convergence check failed. Those returns
are not an E1-based or live-Qwen PPO comparison. Source: `eval/supplemental_pilots.*`.

## Checks

- The export audit covers 130,794 rows, including 5,082 calibration-probe rows.
  Zero invariant failures: coverage, duplicates, paired starts, fold exclusions,
  fit counts, hashes, action counts, budgets, costs, utility and saved means.
- Bootstrap intervals and rule selection were independently recomputed. Small
  endpoint changes from the old summary reflect a different bootstrap draw order.
- The cap on three repair/fresh calls excludes ASK's question call; the cost
  ledger includes that call. It is not a cap on every model call.
- Reproduction tests: 348 passed, 16 skipped. Original suite: 136 discovered,
  126 passed and 10 Docker checks skipped. Logs are saved under `logs/`.
- Raw tapes, code and grade caches are absent from GitHub. The audit reports
  `pass_with_provenance_gaps`, not independent code regrading or prompt verification.

## Caveats

- Strict correctness means passing finite recorded public and withheld tests.
  LiveCodeBench uses only the recorded private-test subset.
- Assistance is a model acting as a user, not a human study. LiveCodeBench users
  know up to five separate ungraded examples after the graded twelve. The user
  subset excludes 179 problems without those extra examples.
- R5 used the Modal subprocess harness, not the original restricted Docker
  backend. This evaluation does not execute either harness.
- LiveCodeBench contains older and post-release problems. Separate recorded
  release-stratum tables are provided. Date filtering does not prove absence
  of pretraining exposure.
- Fitted binary dynamics and restored beliefs for repeated code remain
  approximations. Accounting checks do not validate all modelling assumptions.
- The common-protocol table of twelve recorded policies is complete. Adding
  the paper's Bayesian controllers needs missing hidden-only components and
  supported call paths; this part of E2 remains unavailable.
- The fixed-rule cost sweep is complete. A reoptimized POMDP map and fair
  E1-based PPO comparison need unrecorded outcomes. None have been invented.
- A19's cold/warm timing measurements use different scopes. They do not support
  an equal-work inference-speed claim. Its configuration and report also name
  different source commits; both are preserved rather than silently resolved.
- Without raw tapes, dollar spending, tokens and API timing cannot be audited.
  Abstract action costs must not be called measured compute savings.

## Files

| File | Contents |
|---|---|
| `config.json` | setup, exact commands and source hashes |
| `eval/tables.md` | all policy tables and primary comparisons |
| `eval/policy_metrics.csv`, `paired_comparisons.csv` | estimates and paired intervals |
| `eval/evaluation.json` | complete estimates, source hashes and limitations |
| `eval/release_strata.csv` | LiveCodeBench results by recorded release stratum |
| `eval/r5_integrity.json` | export audit and explicit provenance gaps |
| `eval/cost_sweep/` | recorded fixed-rule cost grid and anchor intervals |
| `eval/recovery/` | repair-by-round and matched-problem analyses |
| `eval/supplemental_pilots.*` | partial Q13 and fitted-model A19 results |
| `plots/` | PNG/PDF figures, plotting data and captions |
| `logs/` | test logs and environment snapshot |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|
| Team review pending | | Export-level automated checks are recorded above | Raw-code audit unavailable |

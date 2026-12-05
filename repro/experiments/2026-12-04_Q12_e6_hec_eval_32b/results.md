# Q12: E6 live on the HumanEvalComm eval split (219 tasks, 32B, Modal)

| | |
|---|---|
| Date | 2026-12-04 to 2026-12-05 |
| Owner | iris |
| Component | ask |
| Status | pilot |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 7, entries "2026-12-04 21:40" and "2026-12-05 01:20" |
| Code | `4b8d7da` for the run (`code.diff` holds other sessions' uncommitted files, none used by it); analysis `repro/analysis/e6_live.py` as of the 01:20 entry |

## Summary

- **The planners ask exactly when the model predicted:** after a visible failure, both ask at human cost 0.5 and 1.3; at 3 the POMDP asks and one-step VoI does not; at 5 neither asks. They never ask after a visible pass.
- **Asking helps:** asking at the first visible failure raises correctness by 4 to 5 points over never asking at every cost, and utility at costs 0.5 and 1.3.
- **The POMDP beats one-step VoI only at cost 3,** where it still asks: +4.5 [1.7, 7.8] points of correctness; the utility difference includes 0.
- **Neither planner beats the simple rule "ask at the first failure".** At cost 0.5 the POMDP is -1.7 [-3.4, -0.4] in utility against it, and one-step VoI about the same. Cause found in the episodes: after a repair passes the visible tests, the planners always repair again (417 of 417 such episodes) and the fixed rules never do. Those extra repairs cost 4.5 each and do not raise correctness.
- **Two problems with the run:** 11 to 19 tasks per cost stopped on an error in the runner, and they are the hard ones (more than half of all visible failures are in them); and the last human cost was rerun separately after the first job was cancelled.

## What and why

E6 on the HumanEvalComm eval split (39 problems, 219 tasks, live). The controllers plan with
rates measured on the train split (Q9) and the realistic simulated user. Questions: when does
each controller ask as the human cost rises (0.5, 1.3, 3, 5 in Tara's units), and how do fixed
retry, fixed escalation, always ask, one-step VoI and the POMDP compare in correctness and
utility?

What it checks, decided before the run:

- When each controller asks. Prediction from the priors and A11: after a visible failure both
  planners ask at 0.5 and 1.3; at 3 the POMDP asks and one-step VoI does not; at 5 neither asks.
- Paired differences in correctness and utility, 95% bootstrap over problems. A difference
  counts only if its interval excludes 0. Utility differences between policies were expected
  to be unresolved with 39 problems (thread 7, 17:19).
- Pipeline failure: a run not `complete`, task errors, or `priors_source` not `TRAIN_MEASURED`.
  **This check failed on task errors**; see "What went wrong".

## Setup

As Q11 (the smoke), with all 219 eval tasks, 3 repeats, four human costs and 32 workers. See
`config.json`. An ask costs 5 × the human cost plus 4.5 (the agent's question call) in paper
units: 7.0, 11.0, 19.5 and 29.5.

## Command

See `config.json` (`command`). Raw output: Modal volume `fr-results`, `e6_hec_eval_q12_32b/`
(costs 0.5, 1.3, 3, and a partial cost 5 that is not used) and `e6_hec_eval_q12b_32b/` (cost 5).
The raw trajectories contain HumanEvalComm's descriptions and are not in the repository;
`eval/episodes.jsonl.gz` is the extract without task text.

## What went wrong

**1. Tasks stopped by an error in the runner.** 19, 18, 19 and 11 of 219 tasks (costs
0.5, 1.3, 3, 5) stopped with `Repair revisited a non-original version; unsupported belief
history`. Tara's runner, and our copy with the realistic user, raise when a repair returns
code that an earlier repair already produced, because the belief update does not cover that
case. `evaluate` then drops the rest of that task: the episode that raised and the episodes
after it. The episodes before it are kept. The error came from every policy
(always_ask 14, fixed_escalation 3, fixed_retry 13, one_step_voi 22, pomdp 15 across the four runs).

The loss is not random. An episode can only raise after two repairs, so the stopped tasks are
the ones where the first attempt fails and repair struggles:

- 183 of 219 tasks have every episode at every cost; the 36 others are in 20 of the 39 problems.
- At cost 0.5, never-ask has a visible failure in 59 of 549 episodes (11%) on the complete tasks, and in 122 of 618 (20%) over all finished episodes. More than half of the visible failures are in the stopped tasks.

So two summaries are reported. **Main: complete tasks** (`eval/e6_live.*`), the same 183 tasks
for every policy and cost: comparisons are fair, but on an easier set than the eval split.
**Sensitivity: every finished episode** (`eval/e6_live_all_episodes.*`): closer to the eval
split, but each policy is missing different episodes. Signs agree between the two unless noted.
The smoke (Q11) did not catch this: none of its 12 tasks raised.

**2. The first job was cancelled during the last human cost.** At 23:54 the local launcher lost
its network connection and Modal cancelled the function (`modal run --detach` did not protect
it). Costs 0.5, 1.3 and 3 had finished. Cost 5 was rerun alone with the same code, priors and
arguments, as a deployed function (`modal deploy`, then `spawn`), into
`e6_hec_eval_q12b_32b/`. It is a separate vLLM server start, so its generations differ from
the other runs as much as those differ from each other (next section).

## Results

All numbers from `eval/e6_live.txt` (complete tasks: 10,980 episodes, 183 tasks, 39 problems)
unless marked. Intervals are 95% bootstrap over problems. Utility is in paper units (Tara's
column, R = 100).

### When each policy asks (share of episodes with a visible failure; all finished episodes)

| Policy | cost 0.5 | cost 1.3 | cost 3.0 | cost 5.0 |
|---|---|---|---|---|
| never ask (`fixed_retry`) | 0% of 122 | 0% of 122 | 0% of 121 | 0% of 138 |
| ask after a failed repair (`fixed_escalation`) | 83% of 126 | 78% of 126 | 84% of 128 | 78% of 139 |
| ask at the first failure (`always_ask`) | 100% of 128 | 100% of 124 | 100% of 128 | 100% of 139 |
| one-step VoI | 100% of 125 | 100% of 125 | 0% of 124 | 0% of 135 |
| POMDP | 100% of 124 | 100% of 124 | 100% of 122 | 0% of 138 |

No policy asks without a visible failure (0 of 12,503 episodes). The planners always ask before
the first repair. This is the prediction, and A11's thresholds (one-step stops at 2.6, the POMDP
at about 4.0).

### Correctness / utility per episode (complete tasks)

| Policy | cost 0.5 | cost 1.3 | cost 3.0 | cost 5.0 |
|---|---|---|---|---|
| never ask (`fixed_retry`) | 71.1% / 17.1 | 71.1% / 17.2 | 71.0% / 16.9 | 71.0% / 16.9 |
| ask after a failed repair (`fixed_escalation`) | 74.4% / 19.7 | 75.0% / 20.1 | 73.6% / 17.3 | 74.9% / 17.6 |
| ask at the first failure (`always_ask`) | 75.6% / 21.1 | 75.3% / 20.4 | 75.0% / 18.8 | 75.0% / 17.5 |
| one-step VoI | 74.4% / 19.4 | 73.9% / 18.4 | 70.6% / 16.4 | 71.0% / 16.9 |
| POMDP | 74.4% / 19.3 | 74.9% / 19.5 | 75.0% / 18.2 | 70.7% / 16.6 |

### Paired differences (complete tasks, all descriptions)

| Difference | cost 0.5 | cost 1.3 | cost 3.0 | cost 5.0 |
|---|---|---|---|---|
| ask at first failure − never ask, correct, points | +4.5 [1.8, 7.6] | +4.2 [1.7, 6.9] | +4.1 [1.7, 6.9] | +4.1 [1.6, 7.1] |
| ask at first failure − never ask, utility | +4.0 [1.3, 7.0] | +3.2 [0.9, 5.8] | +1.9 [-0.4, 4.6] | +0.5 [-2.2, 3.1] |
| POMDP − never ask, correct, points | +3.3 [1.3, 5.5] | +3.8 [1.5, 6.4] | +4.1 [1.6, 7.3] | -0.2 [-0.6, 0.0] |
| POMDP − never ask, utility | +2.2 [0.4, 4.2] | +2.3 [0.3, 4.7] | +1.3 [-1.0, 4.2] | -0.3 [-0.9, 0.0] |
| one-step VoI − never ask, correct, points | +3.3 [1.2, 5.8] | +2.7 [1.0, 4.8] | -0.4 [-1.0, 0.0] | +0.0 [0.0, 0.0] |
| one-step VoI − never ask, utility | +2.3 [0.3, 4.6] | +1.2 [-0.3, 2.9] | -0.4 [-1.1, 0.0] | -0.1 [-0.2, 0.0] |
| POMDP − one-step VoI, correct, points | -0.0 [-1.1, 1.1] | +1.1 [-0.1, 2.6] | +4.5 [1.7, 7.8] | -0.2 [-0.6, 0.0] |
| POMDP − one-step VoI, utility | -0.0 [-1.1, 1.1] | +1.1 [-0.1, 2.6] | +1.8 [-0.7, 4.8] | -0.2 [-0.7, 0.0] |
| POMDP − ask at first failure, correct, points | -1.2 [-2.7, 0.0] | -0.4 [-1.7, 0.9] | -0.0 [-2.1, 1.9] | -4.3 [-7.4, -1.7] |
| POMDP − ask at first failure, utility | -1.7 [-3.4, -0.4] | -0.9 [-2.3, 0.4] | -0.5 [-2.8, 1.3] | -0.9 [-3.6, 1.9] |
| one-step VoI − ask at first failure, correct, points | -1.2 [-2.7, 0.2] | -1.4 [-3.4, -0.1] | -4.5 [-7.4, -2.0] | -4.1 [-7.1, -1.6] |
| one-step VoI − ask at first failure, utility | -1.7 [-3.4, -0.3] | -2.0 [-4.2, -0.4] | -2.3 [-5.1, 0.1] | -0.6 [-3.2, 2.1] |

- Asking at the first failure beats never asking in correctness at every cost, and in utility at 0.5 and 1.3. At 3 and 5 the price cancels the gain.
- POMDP − one-step VoI: the only resolved difference is correctness at cost 3. At 0.5 and 1.3 they make the same choices; at 5 neither asks.
- Neither planner beats asking at the first failure anywhere. The POMDP is below it in utility at 0.5; one-step VoI at 0.5 and 1.3, and in correctness at 1.3 and at 3 and 5, where it does not ask.
- At cost 5 the planners are right not to ask in utility terms (ask at first failure − never ask: +0.5 [-2.2, 3.1]), though asking still raises correctness.

### Same differences over every finished episode (sensitivity)

| Difference | cost 0.5 | cost 1.3 | cost 3.0 | cost 5.0 |
|---|---|---|---|---|
| ask at first failure − never ask, correct, points | +5.9 [3.0, 9.3] | +5.4 [2.8, 8.6] | +5.9 [3.1, 9.3] | +5.9 [3.3, 9.4] |
| ask at first failure − never ask, utility | +5.1 [2.1, 8.4] | +3.7 [1.1, 6.8] | +2.5 [-0.2, 5.4] | -0.2 [-3.3, 2.9] |
| POMDP − never ask, correct, points | +4.8 [2.1, 7.6] | +4.5 [1.9, 7.6] | +6.0 [3.0, 9.4] | -1.2 [-2.6, -0.1] |
| POMDP − never ask, utility | +3.0 [0.5, 5.7] | +2.0 [-0.5, 4.7] | +1.7 [-1.0, 4.8] | -1.5 [-3.0, -0.3] |
| one-step VoI − never ask, correct, points | +4.8 [2.3, 7.9] | +3.4 [1.4, 5.6] | -0.7 [-1.6, 0.2] | -0.8 [-2.1, 0.0] |
| one-step VoI − never ask, utility | +3.1 [0.6, 6.1] | +0.9 [-1.1, 2.9] | -0.8 [-1.9, 0.1] | -1.0 [-2.3, -0.1] |
| POMDP − one-step VoI, correct, points | +0.0 [-1.0, 1.1] | +1.1 [-0.2, 2.6] | +6.7 [3.7, 10.1] | -0.2 [-0.6, 0.0] |
| POMDP − one-step VoI, utility | +0.0 [-1.0, 1.1] | +1.2 [-0.2, 2.7] | +2.6 [-0.2, 5.6] | -0.3 [-0.7, -0.0] |
| POMDP − ask at first failure, correct, points | -1.2 [-2.6, 0.0] | -0.9 [-2.1, 0.1] | +0.1 [-1.6, 1.7] | -7.1 [-11.0, -4.0] |
| POMDP − ask at first failure, utility | -2.1 [-3.7, -0.7] | -1.7 [-3.1, -0.6] | -0.8 [-2.6, 0.9] | -1.3 [-4.9, 2.2] |
| one-step VoI − ask at first failure, correct, points | -1.2 [-2.8, 0.3] | -2.0 [-3.6, -0.6] | -6.6 [-9.8, -3.9] | -6.8 [-10.6, -3.8] |
| one-step VoI − ask at first failure, utility | -2.0 [-3.8, -0.5] | -2.9 [-4.7, -1.3] | -3.3 [-6.1, -0.7] | -0.9 [-4.4, 2.5] |

Same signs. The planners look worse here: POMDP − ask at first failure is below 0 at 0.5 and
1.3, and at cost 5 both planners are slightly below never asking in utility.

### Damaged descriptions only (complete tasks)

| Difference | cost 0.5 | cost 1.3 | cost 3.0 | cost 5.0 |
|---|---|---|---|---|
| ask at first failure − never ask, correct, points | +5.2 [1.8, 9.3] | +4.3 [1.6, 7.5] | +4.1 [1.5, 7.5] | +4.7 [1.6, 8.6] |
| ask at first failure − never ask, utility | +4.8 [1.3, 8.8] | +3.2 [0.7, 6.1] | +1.7 [-0.7, 4.6] | +0.9 [-2.1, 4.0] |
| POMDP − never ask, correct, points | +3.7 [1.2, 6.5] | +4.3 [1.4, 7.8] | +5.2 [2.0, 9.4] | -0.3 [-0.9, 0.0] |
| POMDP − never ask, utility | +2.5 [0.4, 5.0] | +2.7 [0.2, 5.8] | +2.3 [-0.6, 5.8] | -0.4 [-1.1, 0.1] |
| POMDP − one-step VoI, correct, points | -0.6 [-1.8, 0.4] | +0.8 [-0.3, 2.4] | +5.7 [2.1, 10.1] | -0.3 [-0.9, 0.0] |
| POMDP − one-step VoI, utility | -0.6 [-1.8, 0.4] | +0.8 [-0.3, 2.4] | +2.8 [-0.3, 6.4] | -0.3 [-0.9, 0.0] |
| POMDP − ask at first failure, correct, points | -1.6 [-3.6, 0.0] | +0.1 [-1.2, 1.5] | +1.1 [-0.1, 2.6] | -5.0 [-8.9, -1.8] |
| POMDP − ask at first failure, utility | -2.2 [-4.4, -0.4] | -0.5 [-1.8, 1.0] | +0.6 [-0.7, 1.9] | -1.3 [-4.6, 1.9] |

### Intact descriptions (placebo)

114 episodes per policy and cost, 7 with a visible failure. The policies ask there as on damaged
descriptions (they cannot tell them apart). Too few failures to say whether asking helps or
hurts on intact descriptions; all differences include 0 (`eval/e6_live.txt`, stratum `original`).

### Why the planners lose to "ask at the first failure"

From `eval/episodes.jsonl.gz`, all finished episodes, all costs. Episodes where the first
test fails and a later test passes:

| Policy | Such episodes | Repairs again after the pass | Correct at the end |
|---|---|---|---|
| never ask (`fixed_retry`) | 134 | 0 (0%) | 81 (60%) |
| ask after a failed repair (`fixed_escalation`) | 260 | 0 (0%) | 189 (73%) |
| ask at the first failure (`always_ask`) | 271 | 0 (0%) | 224 (83%) |
| one-step VoI | 180 | 180 (100%) | 117 (65%) |
| POMDP | 237 | 237 (100%) | 167 (70%) |

The fixed rules submit when a repair passes the visible tests. The planners never do: the most
common planner episode after an ask is test (fail), ask, repair, test (pass), repair, repair,
submit. Each extra repair costs 4.5.

Why the planner does this: it applies the train false-pass rate (0.281) to the repaired code,
so after fail, repair, pass it believes the code is correct with probability about 0.44
(0.66 after an ask), and it believes another repair fixes wrong code at the first-repair rate
(0.178, or 0.354 after an ask) while keeping correct code 95% of the time. Under those numbers
another repair is worth more than its cost. The data does not support them: episodes that stop
at the pass end correct at least as often as those that repair again (the rows are different
policies and episodes, so this is a comparison of groups, not a paired estimate). Both rates
were measured on first attempts that failed, not on repaired code that passes.

This is a finding about the model the planner is given, not about planning: with these rates
the planner does what its model says.

## Checks

- All four manifests: `priors_source` `TRAIN_MEASURED`, realistic user, the same priors and seeds. Status `error` in all four because of the task errors above.
- **Generation is not reproducible across runs with the same seeds.** On complete tasks, 86% of first attempts are the same code in all four runs, and 79% of never-ask episodes are identical; correctness agrees in 99.5%. Differences between policies are paired within a run (same first attempt). Do not difference a policy across human costs by episode.
- Never-ask does not depend on the human cost; its correctness is 71.0 to 71.1% in all four runs, which is the run-to-run noise at this size.

## Caveats

- 39 problems. Utility intervals for single policies are about ±11.
- The complete-task set is easier than the eval split (see "What went wrong"); the all-episodes summary is not paired evenly across policies. Neither is the clean estimate; that needs a rerun without the error.
- Simulated user (the same model at T = 1.0).
- The planners' model is wrong after a visible pass (above), so "the planner loses to a fixed rule" holds for this model, not for planning in general.
- Cost 5 is a separate job from the other three.
- Not `final`: no audit, and the pipeline check on task errors failed.

## Next

1. Give the planner rates that depend on what it has seen: the false-pass rate and repair rate for repaired code that passes, and per-round rates after an ask (Q10 measured later rounds on the train split). Check offline on these episodes whether the extra repairs go away before any new live run.
2. Stop the runner from dropping a task when a repair returns an earlier version (our copy, `repro/adapters/realistic_user.py`; how the belief should update is a modelling choice to agree with Tara), then rerun.
3. Team: whether the report uses this run, the threshold curve (A5, A11) or both; whether to run the ceiling user. `paper/report.tex` has not been changed.

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `fit/measured_priors.json` | train-measured rates given to the controllers |
| `eval/episodes.jsonl.gz` | 12,503 finished episodes, one row each, without task text |
| `eval/runs.json` | the four `evaluate` manifests without task text, with task errors and unfinished episodes |
| `eval/e6_live.{txt,json,png}` | summary on complete tasks (main) |
| `eval/e6_live_all_episodes.{txt,json,png}` | summary on every finished episode (sensitivity) |
| `logs/modal_launch.log` | launcher output of the first job, up to the cancellation |
| `logs/vllm.log`, `logs/vllm_cost5_rerun.log` | vLLM server logs of the two jobs |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

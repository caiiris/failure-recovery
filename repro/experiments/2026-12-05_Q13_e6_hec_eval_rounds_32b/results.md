# Q13: E6 live on the HumanEvalComm eval split with round-indexed planners (32B, Modal)

| | |
|---|---|
| Date | 2026-12-05 |
| Owner | iris |
| Component | ask |
| Status | pilot |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 7, entries "2026-12-05 01:50", "13:30" and "13:38" |
| Code | `e356695` plus uncommitted changes in `code.diff`, plus the new file `repro/modal/e6_spawn.py` |

## Summary

- **The runs were stopped at 02:32, 44 minutes in, when the Modal workspace ran out of credits** ($30.00 of credits used; `modal billing summary`). 4,096 to 4,478 of 4,599 episodes per human cost had finished. 175 of 219 tasks (36 of 39 problems) have every episode at every cost; the main numbers use those.
- **The repeated-repair error is gone:** 0 task errors; 98 repairs returned an earlier version and the episodes continued.
- **The corrected planners behave as designed.** They never repair code that passed its visible tests (0 of 76 for the corrected POMDP, against 211 of 211 for Q12's). The corrected POMDP repairs first and asks only after a failed repair at costs 0.5, 1.3 and 3, and not at 5. They make about a third fewer repairs than Q12's planners (the corrected one-step VoI less than half).
- **They do not beat the fixed rules.** Corrected POMDP minus "ask at the first failure" in utility: -0.8 [-2.7, 1.2], -1.2 [-3.0, 0.4], -0.2 [-2.2, 1.8], +1.5 [-1.1, 4.5] at costs 0.5, 1.3, 3, 5. No interval excludes 0. Against "ask after a failed repair" it is lower in correctness at 0.5 and 1.3.
- **Where the correction pays:** at cost 5, where nobody should ask, the corrected planners beat Q12's planners (+1.1 [0.2, 2.2] for the POMDP) and never-ask (+0.7 [0.0, 1.7]), by making one repair and stopping. At cost 3 the corrected one-step VoI beats Q12's (+1.8 [0.6, 3.2]).
- **Planning depth still shows nothing in utility:** corrected POMDP minus corrected one-step VoI includes 0 at every cost.

## What and why

Q12 found that Tara's planners, given train-measured first-attempt rates, ask when predicted
but lose to the fixed rule "ask at the first failure", because they repair code that already
passes its visible tests. A14 traced this to two model inputs: one success rate for every
repair after an ask, and the first-attempt false-pass rate applied to repaired code. This run
tests the corrected planners live: `pomdp_rounds` and `one_step_voi_rounds`
(`repro/adapters/ask_rates.py`), next to Q12's five policies in the same runs, so every
comparison is paired on the same first attempts.

It also removes Q12's task errors: a repair that returns an earlier version of the code now
restores that version's belief instead of raising (`repro/adapters/realistic_user.py`), for
every policy.

## Checks, written before any result

1. **Behaviour** (predicted offline by walking each planner with these priors and rates):
   - `pomdp_rounds` never repairs code that passed its visible tests. After a visible failure it
     repairs once and tests; on a pass it submits; on a second failure it asks at human costs
     0.5, 1.3 and 3 (then one repair and submit), and submits at 5.
   - `one_step_voi_rounds` asks at the first failure at 0.5 and 1.3, not at 3 and 5; then one
     repair and submit.
   - Q12's five policies behave as in Q12.
2. **Outcome.** Paired differences in utility and correctness, 95% bootstrap over the 39
   problems. Primary: `pomdp_rounds` minus the better of `always_ask` and `fixed_escalation` at
   each cost, and `pomdp_rounds` minus `pomdp`. A difference counts only if its interval
   excludes 0. Expected size: about one saved repair on episodes with a visible failure, so 1 to
   2 utility points at most. It may not be resolved, and Q12's `fixed_escalation`, which the new
   planner resembles, was slightly below `always_ask` at cost 0.5.
3. **Pipeline.** Every run `complete` with 0 task errors; `priors_source` `TRAIN_MEASURED`; ask
   rates recorded in the manifests.

How they came out: 1 held, with one deviation (below). 2: the primary differences are not
resolved; the planner is not better than the fixed rules. 3 failed on `complete` (credits ran
out); 0 task errors and the recorded priors and rates held.

## Setup

As Q12 (219 eval tasks, 39 problems, 3 repeats, human costs 0.5, 1.3, 3, 5, realistic user,
train-measured priors, 32 workers), with seven policies. Each human cost is its own
deployed-function call with its own GPU and vLLM server, launched with
`repro/modal/e6_spawn.py`. See `config.json`. A smoke (12 tasks, cost 1.3, 84 episodes)
completed with 0 task errors before the full launch; its output is on the volume
(`e6_hec_eval_q13_smoke/`) and not in this folder.

## Command

See `config.json` (`command`). Raw output: Modal volume `fr-results`,
`e6_hec_eval_q13_32b/cost_<c>/`. It contains HumanEvalComm's descriptions and is not in the
repository.

## What went wrong

All four calls were interrupted at 02:32 PST, 44 minutes after launch (a `KeyboardInterrupt`
inside `evaluate`, `logs/modal_app_tail.log`). The workspace's credits were used up: `modal
billing summary` shows $30.86 metered against $30.00 of credits, $12.42 of it this run. The
output written so far was saved to the volume. Finished episodes per human cost: 4,291 (0.5), 4,370 (1.3), 4,096 (3.0), 4,478 (5.0) of 4,599.
The manifests say `running` because `evaluate` never reached its last line.

Which tasks are missing is mostly a matter of queue position and speed: a task's 21 episodes
run one after another, and the tasks still open at 02:32 lost their remaining episodes. Slow
tasks are the ones with more repairs, so the loss is again not random, though less selected
than Q12's (there the hardest tasks were dropped by an error). As in Q12, two summaries:
**complete tasks** (175 tasks, 14,700 episodes, main) and **every finished episode**
(17,235, sensitivity).

Finishing the run needs credits or a payment method on the workspace; `evaluate` cannot
resume, so it would be a full rerun (about 4 GPU-hours, about $13 to $15 at this run's rate).

## Results

Intervals are 95% bootstrap over problems; utility in paper units (Tara's column, R = 100).

### When each policy asks (share of episodes with a visible failure; every finished episode)

| Policy | cost 0.5 | cost 1.3 | cost 3.0 | cost 5.0 |
|---|---|---|---|---|
| never ask (`fixed_retry`) | 0% of 117 | 0% of 133 | 0% of 115 | 0% of 145 |
| ask after a failed repair (`fixed_escalation`) | 78% of 116 | 78% of 128 | 83% of 112 | 77% of 143 |
| ask at the first failure (`always_ask`) | 100% of 117 | 100% of 126 | 100% of 112 | 100% of 145 |
| one-step VoI, Q12's (`one_step_voi`) | 100% of 116 | 100% of 124 | 0% of 112 | 0% of 143 |
| POMDP, Q12's (`pomdp`) | 100% of 116 | 100% of 127 | 100% of 115 | 0% of 143 |
| one-step VoI, corrected (`one_step_voi_rounds`) | 100% of 116 | 100% of 130 | 22% of 116 | 0% of 144 |
| POMDP, corrected (`pomdp_rounds`) | 76% of 114 | 78% of 130 | 82% of 118 | 0% of 143 |

No policy asks without a visible failure. The corrected POMDP never asks before the first
repair; its share is the share of visible failures whose first repair did not pass.

**Deviation from the prediction:** the corrected one-step VoI was predicted not to ask at cost
3; it asks in 22% of visible failures there. These are episodes where the first repair returned
the same code, so the code is known to fail without a new test, and the one-step rule then
asks. The offline walk only covered repairs that change the code.

### Repairs after a visible pass (every finished episode; first test failed, a later one passed)

| Policy | Such episodes | Repairs again after the pass |
|---|---|---|
| never ask (`fixed_retry`) | 143 | 0 |
| ask after a failed repair (`fixed_escalation`) | 266 | 0 |
| ask at the first failure (`always_ask`) | 245 | 0 |
| one-step VoI, Q12's (`one_step_voi`) | 178 | 178 |
| POMDP, Q12's (`pomdp`) | 211 | 211 |
| one-step VoI, corrected (`one_step_voi_rounds`) | 0 | 0 |
| POMDP, corrected (`pomdp_rounds`) | 76 | 0 |

The corrected one-step VoI never tests after a repair, so it has no such episodes: after the
first visible failure it makes one repair (after asking, at low cost) and submits untested.

### Correct / utility / repairs per episode (complete tasks)

| Policy | cost 0.5 | cost 1.3 | cost 3.0 | cost 5.0 |
|---|---|---|---|---|
| never ask (`fixed_retry`) | 71.5% / 17.7 / 0.31 | 71.5% / 17.7 / 0.31 | 71.0% / 17.2 / 0.31 | 71.6% / 17.9 / 0.30 |
| ask after a failed repair (`fixed_escalation`) | 74.3% / 20.0 / 0.26 | 74.1% / 19.4 / 0.28 | 74.2% / 18.6 / 0.28 | 73.3% / 16.9 / 0.27 |
| ask at the first failure (`always_ask`) | 73.9% / 19.6 / 0.25 | 74.4% / 19.6 / 0.25 | 74.1% / 18.4 / 0.25 | 74.1% / 17.1 / 0.25 |
| one-step VoI, Q12's (`one_step_voi`) | 73.7% / 19.0 / 0.35 | 74.2% / 19.0 / 0.36 | 71.2% / 17.3 / 0.35 | 71.1% / 17.2 / 0.35 |
| POMDP, Q12's (`pomdp`) | 73.5% / 18.8 / 0.35 | 73.5% / 18.3 / 0.35 | 74.0% / 17.8 / 0.35 | 71.4% / 17.5 / 0.35 |
| one-step VoI, corrected (`one_step_voi_rounds`) | 72.9% / 19.5 / 0.14 | 73.4% / 19.5 / 0.13 | 72.4% / 19.1 / 0.16 | 71.1% / 18.5 / 0.15 |
| POMDP, corrected (`pomdp_rounds`) | 72.7% / 18.8 / 0.24 | 72.7% / 18.4 / 0.23 | 73.3% / 18.2 / 0.24 | 71.3% / 18.6 / 0.15 |

### Paired differences (complete tasks)

| Difference | cost 0.5 | cost 1.3 | cost 3.0 | cost 5.0 |
|---|---|---|---|---|
| corrected POMDP − ask at first failure, utility | -0.8 [-2.7, 1.2] | -1.2 [-3.0, 0.4] | -0.2 [-2.2, 1.8] | +1.5 [-1.1, 4.5] |
| corrected POMDP − ask at first failure, correct (points) | -1.1 [-2.9, 0.8] | -1.7 [-3.5, -0.1] | -0.8 [-2.8, 1.0] | -2.8 [-4.9, -0.8] |
| corrected POMDP − ask after a failed repair, utility | -1.2 [-2.6, 0.2] | -1.0 [-2.4, 0.2] | -0.5 [-1.9, 0.9] | +1.8 [-0.4, 4.4] |
| corrected POMDP − ask after a failed repair, correct (points) | -1.5 [-3.0, -0.2] | -1.4 [-2.9, -0.2] | -0.9 [-2.2, 0.5] | -2.0 [-3.7, -0.6] |
| corrected POMDP − Q12's POMDP, utility | +0.0 [-1.9, 2.1] | +0.1 [-2.2, 2.2] | +0.4 [-1.4, 2.3] | +1.1 [0.2, 2.2] |
| corrected POMDP − Q12's POMDP, correct (points) | -0.8 [-2.6, 1.2] | -0.8 [-3.1, 1.1] | -0.7 [-2.6, 1.1] | -0.1 [-0.8, 0.6] |
| corrected one-step − Q12's one-step, utility | +0.5 [-0.6, 1.6] | +0.5 [-0.8, 1.8] | +1.8 [0.6, 3.2] | +1.2 [0.5, 2.1] |
| corrected one-step − Q12's one-step, correct (points) | -0.8 [-1.8, 0.1] | -0.8 [-2.3, 0.3] | +1.2 [0.0, 2.6] | +0.0 [-0.5, 0.5] |
| corrected POMDP − corrected one-step, utility | -0.6 [-3.0, 1.5] | -1.1 [-3.2, 0.7] | -0.9 [-2.7, 0.9] | +0.1 [-0.0, 0.5] |
| corrected POMDP − corrected one-step, correct (points) | -0.2 [-2.5, 1.8] | -0.7 [-2.8, 1.0] | +0.8 [-0.6, 2.9] | +0.2 [0.0, 0.5] |
| corrected POMDP − never ask, utility | +1.1 [0.0, 2.6] | +0.7 [-0.1, 1.6] | +1.0 [-0.7, 3.2] | +0.7 [0.0, 1.7] |
| corrected POMDP − never ask, correct (points) | +1.3 [0.2, 2.8] | +1.2 [0.3, 2.2] | +2.3 [0.6, 4.8] | -0.3 [-0.9, 0.0] |
| corrected one-step − never ask, utility | +1.8 [0.1, 3.7] | +1.8 [-0.1, 4.1] | +1.9 [0.8, 3.3] | +0.6 [-0.2, 1.5] |
| corrected one-step − never ask, correct (points) | +1.5 [-0.2, 3.5] | +2.0 [-0.0, 4.3] | +1.5 [0.4, 2.8] | -0.5 [-1.2, 0.0] |
| Q12's POMDP − ask at first failure, utility | -0.8 [-1.6, -0.2] | -1.3 [-2.7, -0.2] | -0.6 [-1.5, 0.3] | +0.4 [-1.8, 2.9] |
| Q12's POMDP − ask at first failure, correct (points) | -0.3 [-1.0, 0.3] | -0.9 [-2.2, 0.2] | -0.1 [-0.9, 0.8] | -2.7 [-4.8, -0.7] |
| ask at first failure − never ask, utility | +1.9 [0.3, 3.7] | +1.9 [-0.1, 4.0] | +1.2 [-1.1, 3.3] | -0.8 [-3.3, 1.6] |
| ask at first failure − never ask, correct (points) | +2.4 [0.8, 4.3] | +2.9 [1.0, 5.2] | +3.2 [1.0, 5.5] | +2.5 [0.5, 4.5] |

### Same differences over every finished episode (sensitivity)

| Difference | cost 0.5 | cost 1.3 | cost 3.0 | cost 5.0 |
|---|---|---|---|---|
| corrected POMDP − ask at first failure, utility | -1.3 [-3.7, 1.1] | -0.9 [-3.1, 1.1] | +0.0 [-2.1, 2.1] | +2.1 [-1.1, 6.3] |
| corrected POMDP − ask at first failure, correct (points) | -1.9 [-4.2, 0.3] | -1.8 [-3.9, 0.1] | -0.9 [-2.9, 1.0] | -6.0 [-9.1, -3.0] |
| corrected POMDP − ask after a failed repair, utility | -1.8 [-3.4, -0.4] | -0.5 [-2.8, 1.8] | +0.1 [-1.5, 1.7] | +2.0 [-1.1, 5.6] |
| corrected POMDP − ask after a failed repair, correct (points) | -2.3 [-3.9, -0.9] | -1.1 [-3.4, 1.2] | -0.5 [-2.1, 0.9] | -4.8 [-7.6, -2.5] |
| corrected POMDP − Q12's POMDP, utility | +0.6 [-1.4, 2.7] | -0.1 [-2.5, 2.3] | +0.6 [-1.5, 2.8] | +2.3 [1.1, 3.6] |
| corrected POMDP − Q12's POMDP, correct (points) | -0.7 [-2.8, 1.1] | -1.8 [-4.2, 0.4] | -1.0 [-3.1, 0.9] | -0.0 [-1.0, 0.9] |
| corrected one-step − Q12's one-step, utility | +1.5 [0.2, 2.8] | +0.6 [-1.1, 2.4] | +2.2 [0.8, 3.7] | +2.4 [0.9, 3.9] |
| corrected one-step − Q12's one-step, correct (points) | -0.6 [-1.7, 0.5] | -1.5 [-3.4, 0.3] | +1.0 [-0.4, 2.5] | -0.0 [-1.3, 1.3] |
| corrected POMDP − corrected one-step, utility | -1.3 [-3.7, 0.7] | -0.8 [-3.2, 1.4] | -0.9 [-3.1, 1.2] | -0.2 [-0.8, 0.3] |
| corrected POMDP − corrected one-step, correct (points) | -0.6 [-2.8, 1.3] | -0.2 [-2.5, 1.9] | +2.5 [0.3, 5.3] | -0.2 [-0.8, 0.3] |
| corrected POMDP − never ask, utility | +2.6 [0.8, 4.7] | +1.5 [0.3, 2.8] | +1.5 [-0.5, 3.8] | +1.2 [0.1, 2.5] |
| corrected POMDP − never ask, correct (points) | +2.9 [1.1, 5.0] | +2.4 [1.2, 3.8] | +3.8 [1.7, 6.5] | -0.9 [-1.9, -0.2] |
| corrected one-step − never ask, utility | +3.4 [1.4, 5.9] | +2.1 [-0.2, 4.5] | +2.5 [1.3, 3.8] | +1.4 [0.2, 2.7] |
| corrected one-step − never ask, correct (points) | +3.0 [1.0, 5.3] | +2.4 [0.2, 4.9] | +1.4 [0.3, 2.6] | -0.7 [-1.6, 0.2] |
| Q12's POMDP − ask at first failure, utility | -1.7 [-2.9, -0.6] | -1.5 [-3.1, -0.2] | -0.6 [-1.8, 0.5] | -0.4 [-3.4, 2.8] |
| Q12's POMDP − ask at first failure, correct (points) | -0.9 [-1.9, 0.0] | -0.7 [-2.2, 0.7] | +0.2 [-0.9, 1.3] | -6.3 [-9.6, -3.4] |
| ask at first failure − never ask, utility | +3.8 [1.0, 6.9] | +2.2 [-0.0, 4.8] | +1.4 [-1.1, 3.9] | -0.9 [-4.2, 1.9] |
| ask at first failure − never ask, correct (points) | +4.6 [1.9, 7.8] | +4.0 [1.8, 6.6] | +4.5 [1.8, 7.3] | +5.2 [2.4, 8.3] |

Reading:

- **Primary, corrected POMDP against the fixed rules:** not better at any cost in either summary. In utility the intervals include 0 (except against ask-after-a-failed-repair at cost 0.5 in the all-episodes summary, where it is lower). In correctness it is lower than ask-after-a-failed-repair at 0.5 and 1.3, and lower than both fixed ask rules at cost 5, where it does not ask.
- **Primary, corrected POMDP against Q12's POMDP:** no difference at 0.5, 1.3 and 3; better at cost 5 in both summaries. The correction removes the wasted repairs (0.24 against 0.35 repairs per episode) but the corrected planner also stops after one repair past the ask and submits it untested, and it ends correct slightly less often. The two effects cancel.
- **Never-ask is the reference for cost 5.** There the corrected planners make one repair and submit, and beat never-ask's three repairs with tests by about 1 utility point (interval just above 0 for the POMDP; above 0 for both in the all-episodes summary).
- **Asking still helps correctness** (ask at first failure minus never ask: +2.4 to +3.2 points on complete tasks, +4.0 to +5.2 over all episodes), as in Q12. The utility gain is smaller here than in Q12 on the complete tasks.
- **All seven policies are within about 2 utility points of each other** at each cost on complete tasks, and single-policy intervals are about ±12. This benchmark at this size does not separate them.

## Checks

- All four manifests: `priors_source` `TRAIN_MEASURED`, realistic user, the same priors, seeds and ask rates; 0 task errors.
- Repairs that returned an earlier version (handled, not dropped): pomdp 31, one_step_voi 30, fixed_retry 17, always_ask 17, fixed_escalation 2, pomdp_rounds 1. They are concentrated in Q12's planners, which repair the most.
- Q12's five policies behave as in Q12 (asks at the same costs; planners repair after every pass).
- First attempts identical across the four runs on complete tasks: 85%. Policies are paired within a run only.

## Caveats

- Interrupted run: 89 to 97% of episodes; complete tasks cover 36 of 39 problems and are easier than the eval split (never-ask sees a visible failure in 12% of episodes on them, 19% over all finished episodes).
- 39 problems, simulated user (same model at T = 1.0).
- The restored belief after a repeated repair is an approximation, not yet confirmed with Tara.
- The corrected planners' rates come from repairs of failing code; nothing measures repairs of passing code (they no longer make any).
- Tara's column has no give-up, so a planner that expects its code to be wrong still submits it.
- Not `final`: interrupted, uncommitted code, no audit.

## What this says for the project

On HumanEvalComm with this model and user, correcting the planner's inputs fixes its visible
mistake but does not make planning beat a one-line rule. The rule "repair, test, ask if it
still fails" (or "ask at the first failure") captures nearly all the value. The planner's
advantage is knowing when not to ask or repair as the price rises (cost 3 for one-step VoI,
cost 5 for both), which a fixed rule cannot do without being told the price.

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `fit/measured_priors.json` | train-measured rates given to every controller (Q9) |
| `fit/ask_rates.json` | rates by round and since the ask, and the false-pass rate of repaired code (Q9 + Q10 train, from A14) |
| `eval/episodes.jsonl.gz` | 17,235 finished episodes, without task text |
| `eval/runs.json` | the four `evaluate` manifests without task text, with unfinished episodes |
| `eval/e6_live.{txt,json,png}` | summary on complete tasks (main) |
| `eval/e6_live_all_episodes.{txt,json,png}` | summary on every finished episode (sensitivity) |
| `logs/modal_calls*.json` | Modal call ids |
| `logs/modal_app_tail.log` | last lines of the app log, with the interruption |
| `logs/vllm_cost_*.log` | vLLM server logs |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

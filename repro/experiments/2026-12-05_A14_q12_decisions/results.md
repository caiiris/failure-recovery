# A14: Q12's live episodes, decision by decision, under rates by round and since the ask

| | |
|---|---|
| Date | 2026-12-05 |
| Owner | iris |
| Component | analysis |
| Status | pilot (uncommitted code) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, entries "2026-12-05 01:21" and "2026-12-05 01:32" |
| Code | `8bbe5db` plus uncommitted `repro/analysis/q12_decisions.py`, `repro/adapters/ask_rates.py`, the E6 wiring (`ask_policies.py`, `realistic_user.py`, `run.py`) |

## Question

In Q12 the planners lose to "ask at the first failure". Two possible causes:
- they repeat repairs on failing code after an answer, because her model gives every repair after an ask the first-repair rate 0.354;
- they repair code that already passed its visible tests.

Which is it? Would the planner with Q10's rates by round and since the ask (`repro/adapters/ask_rates.py`) decide differently on these episodes? A live rerun is only worth it if decisions change.

## Method

`repro/analysis/q12_decisions.py`:
- Every one-step VoI and POMDP episode in `Q12/eval/episodes.jsonl.gz` is walked event by event.
- At each decision, the state her runner had is rebuilt. Her controller with Q12's priors must reproduce the recorded action; that checks the rebuild.
- The round-indexed controller is asked at the same state, with its own belief. The first decision where it differs is recorded; after that the recording no longer follows it.
- Separately, at each state where her planner repaired code that had passed its visible tests, the round-indexed controller's choice is recorded.
- And, along every Q12 episode of every policy, its choice at each state where the current code has passed its visible tests (this covers states the planners' own paths never reach, such as a pass right after a plain repair).

Rates come from Q9 + Q10 train, realistic user, Beta(1,1): plain 0.178, 0.056, 0.024; first repair after the ask 0.334; later repairs after it 0.052. A visible test of code a repair changed uses a false-pass rate of 0.068 (2,840 wrong repair outputs, of which 6.8% pass their visible tests); the first attempt keeps Q12's 0.281 (train measures 0.280). The other priors are Q12's. No model calls. Rates are in `eval/ask_rates_train.json`.

## Results

`eval/q12_decisions.txt`. Her controller reproduces every recorded decision (0 mismatches in 4,995 planner episodes).

**Where the extra repairs are** (repairs per episode, all finished episodes, human cost 0.5; costs 1.3 and 3 are the same to within 0.02):

| Policy | failing code, 1st after ask | failing code, later after ask | code that passed its visible tests |
|---|---|---|---|
| always ask | 0.205 | 0.213 | 0 |
| POMDP | 0.200 | 0.210 | 0.176 |
| one-step VoI | 0.201 | 0.229 | 0.161 |

- Repairs on failing code after an answer are the same as always-ask's.
- The planners' whole excess is repairs of code that passed. Each of those followed an ask and a repair, with the code then passing.
- Counted per code version tested (a repair that returns the same code keeps its test result).

**Decisions under round-indexed rates:**
- POMDP at human cost 0.5, 1.3 and 3: in every episode whose first test fails (124, 124, 122), it repairs first instead of asking at once. Every other episode is unchanged.
- At every state where her POMDP repaired passing code (109, 114, 122), it submits instead.
- One-step VoI at 0.5 and 1.3: after ask and repair it submits without testing (113 + 3, 118 + 4 episodes). The later rate (0.052) makes another repair not worth its cost, and her column has no give-up, so a test has no use. At passing states it submits (100, 99).
- At cost 5, neither planner asks; after one plain repair both submit untested (POMDP 116 of 138 failed attempts) or stop after the second (22–23).

## Reading

- The over-repair is real, but it isn't repeated repairs of failing code after an answer. It is repairing code that passed. The constant rate is still why: with 0.354 for every repair after an ask, repairing a 0.66-likely-correct pass looks worth 0.9. With 0.052 it does not.
- The round-indexed rates remove those repairs. They also move the ask after one failed repair, which is `fixed_escalation`'s behaviour.
- In Q12, `fixed_escalation` was slightly below always-ask at cost 0.5 (74.4% vs 75.6% correct; 19.7 vs 21.1 utility; not tested as a pair here). On the train replay (A13) it was above. So a live rerun would test both changes together. It is not guaranteed to beat always-ask.

## The false-pass rate of repaired code

The first version of this check used her false-pass rate (0.281) for every test. Wiring the planner into the E6 runner, a unit test showed the problem: after a failed first attempt and one plain repair that passes, it asks and repairs again. The first-divergence walk missed this because the planners' recorded paths ask before that state is reached.

Under one false-pass rate for all code, a pass after one plain repair is believed correct with probability 0.435. On train, a wrong repair output passes its visible tests 6.8% of the time, not 28%, which puts that belief at 0.76. In Q12, the `fixed_escalation` and `fixed_retry` episodes that reach this state (21–28 per run) and submit were correct 60–68% of the time.

At visible passes on repaired code, before any ask, across all Q12 paths (`eval/q12_decisions.txt`, POMDP):

| Human cost | with 0.281 for repaired code | with 0.068 |
|---|---|---|
| 0.5 | ask 54, submit 4 | submit 54, ask 4 |
| 1.3 | repair 55, ask 6, submit 3 | submit 64 |
| 3 | submit 89, ask 11 | submit 100 |

So without the second rate, the corrected planner would mostly have moved its over-repair from after the ask to before it. With it, the planner submits at nearly every visible pass. The 4 asks left at cost 0.5 follow two plain repairs, where the low second-repair rate (0.056) makes a pass less likely correct. Everything else in Results is unchanged by this rate.

## Wiring (no live run yet)

`run.py evaluate --policies pomdp_rounds one_step_voi_rounds --ask-rates repro/experiments/2026-12-05_A14_q12_decisions/eval/ask_rates_train.json` runs her planners with these rates in the E6 runner. The rates go in the manifest and in every trajectory. Tests (`repro/tests/test_ask_rates.py`):
- With constant rates (and the repaired false-pass rate unset or equal to hers), the E6 trajectories are identical to her `pomdp` and `one_step_voi`.
- With Q10's rates on a fake sandbox, the planner repairs first and submits on a pass. Without the repaired false-pass rate it asks and repairs again, which is the gap above.
- `--ask-rates` is required for, and only allowed with, the `_rounds` policies.

A live rerun on Q12's split would use Q12's command with these policies added; it needs GPU time and has not been run.

## Caveats

- 0.068 comes from repairs that the Q10 tree recorded, which are all repairs of failing code; it is applied to every changed version. Repairs of passing code are not measured, and the planner now rarely makes them.

- Only the first changed decision per episode is checked. What the new planner would do afterwards, and how those episodes end, needs a live run.
- Q12's task errors (11–19 tasks per cost stopped) apply here too: only finished episodes are in the file.
- The submit-untested choices come from her column having no give-up; with give-up (fast, slow) the planner would test.

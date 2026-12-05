# A15: E6 with a give-up action, offline from Q12 and Q13

| | |
|---|---|
| Date | 2026-12-05 |
| Owner | iris |
| Component | analysis |
| Status | pilot (uncommitted code) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, entry "2026-12-05 13:58" |
| Code | `3bbcb19` plus untracked `repro/analysis/e6_give_up.py`, `repro/tests/test_e6_give_up.py` |

## Question

Q12 and Q13 ran in her cost column, which has no give-up: every submission pays C_ver (50 paper units) and only a correct one earns R (100). The paper columns allow give-up (value 0; `INTEGRATION.md` section 3). Does E6's comparison of the planners against the fixed rules hold once give-up is allowed?

## Method

`repro/analysis/e6_give_up.py`. No model calls.
- Each policy gets give-up in her column. In her units, submitting is worth 20 · P(correct) − 10 and giving up is worth 0. Fixed rules keep their rule and give up instead of submitting code without a visible pass (`costs.GiveUpController`).
- Each recorded episode is walked step by step. The same controller without give-up must reproduce every recorded action; it does, with 0 mismatches in both runs.
- The give-up controller is asked at each state. Where it agrees, the episode follows the recording. Where it gives up, the episode ends there and scores minus the paper price of the actions so far. This is exact. Where it chooses anything else, the episode leaves the recording and is not scored; the policy is then reported as not scoreable.
- Tasks complete at every cost, damaged descriptions only. 95% bootstrap over problems; differences paired by (task, repeat) within a run.

## Results

`eval/give_up_Q13.txt` (main) and `eval/give_up_Q12.txt` (same picture).

**What the planners do with give-up.** Her one-step VoI and POMDP, and `one_step_voi_rounds`, give up right after the first visible failure in every such episode at human costs 1.3, 3 and 5 (62 of 62 at 1.3 in Q13). One-step VoI does so at 0.5 too. Her POMDP at 0.5 still asks and repairs as recorded, and gives up at the end instead of submitting a failure. A few of those episodes leave the recording (9 in Q13, 5 in Q12), so it is not scored at 0.5. `pomdp_rounds` is not scoreable at any cost; see below.

**Utility with give-up, Q13** (paper units; "planner" = the planners that quit at the first failure):

| Human cost | always ask | fixed escalation | fixed retry (never ask) | planner |
|---|---|---|---|---|
| 0.5 | 19.80 | 18.47 | 19.42 | 21.46 (one-step VoI) |
| 1.3 | 19.22 | 18.66 | 19.41 | 21.55 |
| 3 | 17.88 | 17.49 | 18.96 | 21.43 |
| 5 | 15.95 | 15.40 | 19.71 | 21.46 |

Paired differences, planner minus each rule (Q13):

| Human cost | − always ask | − fixed escalation | − fixed retry |
|---|---|---|---|
| 0.5 | +1.66 [−0.44, +4.21] | +2.98 [+0.03, +6.88] | +2.03 [+0.48, +3.82] |
| 1.3 | +2.33 [−0.54, +5.70] | +2.89 [+0.04, +6.17] | +2.14 [+0.55, +4.06] |
| 3 | +3.56 [+0.51, +7.22] | +3.95 [+0.88, +7.99] | +2.47 [+0.80, +4.36] |
| 5 | +5.51 [+1.19, +10.56] | +6.06 [+1.74, +11.05] | +1.75 [+0.29, +3.39] |

- Give-up raises every fixed rule. Fixed retry gains most (+5.2 to +5.4), since it ends on a visible failure most often. Always ask gains +2.3 to +3.2 and fixed escalation +1.3 to +2.3.
- Among the fixed rules, asking no longer beats never asking. Always ask − fixed retry: +0.38 [−1.62, +2.09] at 0.5 and −3.76 [−7.79, −0.18] at 5 (Q12 at 0.5: +1.11 [−1.36, +3.96]).
- Q12 agrees. One-step VoI − fixed retry is +2.24 [+0.84, +3.88] at 0.5, and the planner minus always ask is +1.13 to +4.88 in point estimate, resolved at 3 and 5.

**`pomdp_rounds` is not scoreable.** At a first attempt that passed (P(correct) 0.818), it values repairing at 6.69 against 6.36 for submitting. Its model gives any repaired version the 0.068 false-pass rate, so "repair, then test" looks like a cleaner test followed by an exit if it fails. That rate was measured on repairs of failing code only (A14). Applied to a repair of passing code, it is an artifact. It needs fixing before `pomdp_rounds` is run with give-up.

## Reading

- With give-up in her column, the planners reduce to a fixed rule, "test once, submit on a pass, give up on a failure", at every human cost from 1.3 up. On these episodes that rule beats every ask and repair rule, resolved against fixed escalation and fixed retry at every cost, and against always ask from cost 3 up.
- The reason is in the costs. After a visible failure, asking and repairing rescues about a third of attempts, costs 15–20 units, and risks false passes at −50. With an exit worth 0, quitting is better. Without give-up, the alternative to trying is a sure −50 submission, and that is what made asking pay in Q12 and Q13.
- So in her column, the value of asking on HumanEvalComm comes from having no way to stop. In A13's fast column (C_ver 5, give-up allowed; train split, offline), asking after a failed repair did pay. Whether asking pays depends on what a wrong submission costs against the exit.
- This changes the E6 report proposal of 13:38. "The planner matches the best fixed rule" holds without give-up. With give-up in her column, the planner beats the ask rules, but by not asking.

## Caveats

- Offline: a give-up ends the recorded episode, which is exact. Episodes where the give-up controller would choose some other new action are not scored, and those policies are left out.
- Her column only. A fast or slow column with a priced ask was not run on the eval split. Repricing changes many decisions, so most episodes would leave the recording.
- The realistic-user runner (`repro/adapters/realistic_user.py`) has no give-up action; a live run would need it wired.
- Same limits as Q12 and Q13: one model, 39 eval problems, a simulated user, both runs `pilot`, Q13 cut off at 89–97% per cost.

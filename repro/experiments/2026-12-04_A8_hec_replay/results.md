# A8: Offline replay of the controllers on HumanEvalComm (Q9 train), with ASK

| | |
|---|---|
| Date | 2026-12-04 |
| Owner | iris |
| Component | analysis |
| Status | pilot (uncommitted code; rerun as final after commit) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, entry "2026-12-04 20:49" |
| Code | `21019e5` plus uncommitted and untracked files in `code.diff` |

## What and why

A6 replayed the controllers on LCB, where repair rarely works and the controllers reduce to
submit, test once or give up. HumanEvalComm is where repair (17.7%) and asking (35.4% with the
realistic user, 67.0% with the whole description) are high enough for the controller to face a
real choice (Q9). Same method as A6: every policy walks the same recorded outputs, with rates
fitted on the other folds.

What it checks: does any controller beat the simple baselines here, does the planner ask only
when asking pays, and where does asking stop paying as the human's cost rises? A failure would
be a controller that asks where always-ask loses, or never asks where always-ask wins.

## Setup

- Recording: Q9 `eval/trajectories.jsonl`, train split, 118 problems. Damaged descriptions: 1,686 first attempts (3 samples × damaged variants), 537 fail their visible tests, and each of those has one recorded call per condition (`none`, `ask_q`, `ask`, `fresh`) on that same attempt. Intact descriptions (`original`, the placebo): 354 first attempts, 20 visible failures.
- Because only one call is recorded per failed attempt, the replay allows one model call per episode (`max_repairs` 1, shared by repair and RESAMPLE): test, then repair, ask-then-repair or a fresh draw (or submit / give up), then test and stop. Budget 7 actions.
- After an ask, the repair returns the recorded `ask_q` repair (realistic user) or the `ask` repair (whole description, ceiling); two separate runs. Her model's repair-after-ask rate (helpful_repair = misleading_repair) is the fitted rate for that user.
- Ask price = C_human + one model call (the question call), swept at C_human 0, 6.5 (her 1.3 ×5), 20, 50 paper units. Model call 10 (fast, slow), 4.5 (her column).
- Rates fitted on 4 of 5 folds over problems (Beta(1,1) smoothing): initial_correct, false_pass, repair_success (`none`), ask success, resample_success (`fresh`). true_pass 1 (strict label).
- Policies: fixed retry, fixed resample, one-step VoI, POMDP, POMDP + RESAMPLE without ask; always-ask (test, ask on a failure, repair), one-step VoI, POMDP and POMDP + RESAMPLE with ask. Baselines submit untested and test once. Cost columns and tie-breaking as in A6.
- Groups: within reach (104 problems; the intact description is solved in at least half its samples, as in Q9) and beyond reach (14).
- 95% CIs by bootstrap over problems (B = 1000, seed 42).

## Command

Run from the repository root (CPU only, about 75 s):

```bash
.venv/bin/python -m repro.analysis.replay_hec --out repro/experiments/2026-12-04_A8_hec_replay/eval
```

## Results

All numbers from `eval/replay_hec_{damaged,original}_{ask_q,ask}.txt`; damaged descriptions,
all 118 problems unless noted. Utility in paper units. Fold-fitted rates: repair 0.16–0.19,
realistic ask 0.33–0.37, fresh 0.04–0.05, initial 0.55–0.57, false pass 0.26–0.30.

**Without ask, the controllers repair once after a failure, which is what fixed retry does.**
- Fast: POMDP = one-step VoI = fixed retry, 52.75 [46.22, 58.54]; vs test once +2.07 [+0.38, +3.71].
- Her column: POMDP 7.57 [1.05, 13.28], vs test once +4.51 [+2.81, +6.24].
- Slow: the controllers give up on every attempt, 0.00. That is optimal: even after a visible pass the code is correct with probability about 0.82, worth less than the 90 that verifying costs. Test once −7.80, fixed retry −12.82.
- POMDP + RESAMPLE never resamples (fresh draws fix 4.3%, below a repair's 17.7%). Fixed resample loses to fixed retry in every column.

**Realistic user (`ask_q`): the planner asks only where asking pays.**

| C_human | fast: POMDP+ask − POMDP | fast: always ask − POMDP | her column: POMDP+ask − POMDP | her column: always ask − POMDP |
|---|---|---|---|---|
| 0 | +2.12 [+0.03, +4.37] | +2.12 [+0.03, +4.37] | +4.26 [+2.02, +6.76] | +3.69 [+1.49, +6.15] |
| 6.5 | −0.81 [−2.58, +1.18] | +0.02 [−2.02, +2.21] | +2.16 [−0.03, +4.52] | +1.58 [−0.62, +3.94] |
| 20 | 0.00 (never asks) | −4.35 [−6.48, −2.08] | 0.00 (never asks) | −2.79 [−4.94, −0.43] |
| 50 | 0.00 (never asks) | −14.07 [−17.22, −11.09] | 0.00 (never asks) | −12.50 [−15.41, −9.61] |

At C_human 6.5 in fast, the planner asks in some folds and not others (0.25 asks per
episode against 0.32 failures), and the folds where it asks lose slightly. Asking with this
user pays at most about 2–4 points, and only if the human costs almost nothing.

**Ceiling user (`ask`, whole description):** asking pays up to C_human 20. Fast: POMDP+ask − POMDP +11.63 [+8.41, +15.21] at 0, +9.53 at 6.5, +5.15 [+2.28, +8.21] at 20. At 50 the planner stops asking (always ask −4.56 [−7.48, −1.61]). Her column: +12.16 [+8.80, +15.91] at 6.5, +7.78 [+4.68, +11.24] at 20.

**By reach.** Within reach (104 problems), the realistic ask at C_human 6.5 in her column gains +2.57 [+0.27, +5.05]. Beyond reach (14 problems), repairing without asking loses in fast: −4.21 [−7.36, −0.36] vs test once. With one pooled repair rate, the controller repairs there as well.

**Placebo (intact descriptions).** The planner never asks (POMDP+ask − POMDP 0.00 in every column), and always ask loses (fast −1.12 [−1.80, −0.42]). This is the expected null.

**POMDP vs one-step VoI:** identical everywhere except her column with the ceiling user at C_human 0. Both repair code that passed its visible tests there; see the caveats.

## Checks

- Recording counts (`checks` in each JSON): damaged 1,686 first attempts, 940 correct, 537 visible failures, all 537 with all four conditions; 0 calls recorded on visible passes; 0 versions correct without a visible pass. Original 354 / 314 / 20 / 20.
- The pooled rates match Q9's `results.md` exactly: `none` 17.7%, `fresh` 4.3%, `ask_q` 35.4%, `ask` 67.0% (A9 `repair_signals.txt`).
- The break-even for the realistic ask agrees with the earlier analytic estimate, a human cost of 2.6 [1.4, 4.0] in her units (13 [7, 20] in paper units). The replay finds a gain at C_human 0, a borderline one at 6.5 and none at 20.
- Off-chain requests: 0 in every cell except her column with the ceiling user at C_human 0 (one-step VoI 14.4% of episodes, POMDP 39.4%, all `repair_of_passing_code`).
- `repro/tests/test_replay_hec.py` (6 tests): recording, the agent answering exactly one recorded call, fitted rates per user, ask pricing in the utility, the planner threshold.

## Caveats

- One model call per episode. Multi-round repair and asking after a second failure are not in the recording. A planner that would ask and then repair twice is cut short here.
- The ceiling user at C_human 0 in her column makes the planners ask and then repair code that passed its visible tests. Q9 has no such repairs (and `preserve_correct` is unmeasured on HumanEvalComm), so those rows are off-chain and biased down. They should not be used.
- The simulated user is the same 32B model, and the ceiling hands over the whole original description. Neither is a person.
- The train split only (118 problems); HumanEvalComm is built on HumanEval, so contamination is likely. The placebo and the reach split are the controls.
- The ask price includes a question call even for the ceiling user, so the two users differ only in what the repair receives.
- About 20 policy-by-cost rows per column, so a single CI just excluding 0 (e.g. +2.12 [+0.03, +4.37]) is weak evidence.

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `code.diff` | uncommitted and untracked code at run time, against `21019e5` |
| `eval/replay_hec_{damaged,original}_{ask_q,ask}.txt` | tables per column and group, paired differences |
| `eval/replay_hec_{damaged,original}_{ask_q,ask}.json` | same plus fitted rates per fold, checks, off-chain reasons |
| `eval/replay_hec_{damaged,original}_{ask_q,ask}.png` | utility by policy with CIs, one panel per cost column |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

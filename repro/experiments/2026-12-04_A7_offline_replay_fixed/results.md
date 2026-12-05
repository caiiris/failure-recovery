# A7: Offline replay rerun with the give-up and fresh-draw fixes, plus attempt-indexed repair rates

| | |
|---|---|
| Date | 2026-12-04 |
| Owner | iris |
| Component | analysis |
| Status | pilot |
| Supersedes | A6 |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, entry "2026-12-04 20:55" |
| Code | `21019e5` plus uncommitted changes in `code.diff` |

## What and why

A6's replay, rerun after fixing two problems found in review, plus the planners with
attempt-indexed repair rates (E3c):

1. **Fixed policies at the last action.** In A6, a fixed policy that had no action left switched
   to the planner's belief threshold. In `slow`, code that passed its last public test was then
   given up (belief 0.34, below the 0.90 needed), while the same pass one action earlier was
   submitted. Now a fixed policy always keeps its gate: submit on a pass, give up on a failure
   (`repro/adapters/costs.py`, and the same change in `repro/patches/0001-cost-vector-and-give-up.patch`).
2. **RESAMPLE beyond the recording.** A problem has only its other first attempts as fresh draws
   (usually 2). In A6 a third RESAMPLE was charged and returned the same code (14% of Q7
   episodes, 22% pre-release, 67% post-release for the RESAMPLE policies). Now, once the draws
   are used, the policy continues as the same policy without RESAMPLE, with the model calls it
   has left (planners: her planner; restart schedules: fixed retry; fixed resample: stop).
3. **Attempt-indexed repair rates.** A6 concluded that the controllers "never repair in a paper
   column". They were given the pooled repair rate (about 0.08 on Q7 and pre-release), which
   averages rounds 1–3, and that is below the `fast` break-even of 0.10. The first-repair rate is
   higher (about 0.17 on Q7, 0.14 pre-release). The `*_by_attempt` policies use p_1, p_2, p_3
   fitted per round on the training folds (`repro/adapters/attempt_rates.py`).

What it checks: rows that neither fix touches must equal A6 exactly. There must be no
`no_fresh_draw_left` requests. Then: does any controller beat the trivial baselines, and does
A6's "never repair" hold once the planner knows that later repairs succeed less often?

## Setup

As A6 (`config.json`; 5-fold cross-fitting by problem, seed 42, budget 7 actions, 3 model calls,
strict label, bootstrap over problems with B = 1000), except for the three changes above. A6's
regrade cache was copied in, so no code was regraded. With per-round rates, RESAMPLE resets the
repair count to the first repair (`resample_resets=True`, an assumption: no data exists on
repairing a fresh draw taken after a failure).

## Command

```bash
.venv/bin/python -m repro.analysis.replay --out repro/experiments/2026-12-04_A7_offline_replay_fixed/eval --datasets q7 lcb_post lcb_pre
```

CPU only, 37 s with the cache.

## Results

Utility in paper units, 95% CI over problems. All numbers come from `eval/replay_{q7,lcb_post,lcb_pre}.txt`.

**Per-round repair rates fitted on the training folds (range over the 5 folds)**

| | p_1 | p_2 | p_3 | pooled (A6) |
|---|---|---|---|---|
| q7 | 0.13–0.19 | 0.02–0.05 | 0.011–0.013 | 0.06–0.09 |
| lcb_pre | 0.13–0.17 | 0.04–0.07 | 0.011–0.024 | 0.07–0.09 |
| lcb_post | 0.04–0.06 | 0.007–0.021 | 0.007–0.015 | 0.02–0.03 |

**Attempt-indexed planner (`pomdp_by_attempt`)**
- It repairs in the `fast` column on pre-release problems: 0.22 model calls per episode on q7
  and 0.33 on lcb_pre, against 0.00 for the pooled-rate POMDP. A6's "never repair in a paper
  column" was a consequence of the pooled rate.
- Gain over the pooled-rate POMDP, none resolved:
  - q7: `fast` +0.76 [−0.70, +2.34], `tara` −0.52 [−1.55, +0.54].
  - lcb_pre: `fast` +0.59 [−1.27, +2.82], `tara` +1.76 [−0.08, +4.12].
- Against the baselines:
  - lcb_pre `tara`: +2.79 [+0.85, +5.06] over test once, +0.79 [−1.15, +3.06] over submit untested.
  - q7 `fast`: +0.76 [−0.70, +2.34] over test once.
- Against fixed retry it is ahead everywhere it differs: q7 `fast` +3.05 [+2.08, +4.08]; lcb_pre `fast` +3.90 [+2.41, +5.41], `tara` +1.50 [+0.30, +2.62].
- Post-release (`lcb_post`): p_1 is 0.04–0.06, below break-even, so it behaves exactly as the pooled POMDP in every column (difference 0.00).
- `slow`: identical to the pooled POMDP on every dataset (it gives up or tests once).
- POMDP vs one-step VoI, both with per-round rates: equal except q7 `fast` +0.76 [−0.26, +1.98] and lcb_pre `fast` +1.35 [−0.28, +3.30]. These are the first cells where depth adds anything, and neither is resolved.

**RESAMPLE after the fix (fresh draws limited to the recording)**
- `fixed_resample` − fixed retry:
  - q7: `tara` +2.99 [+1.08, +4.99], `fast` +3.77 [+1.85, +5.79], `slow` +2.94 [+1.44, +4.60].
  - lcb_pre: `fast` +4.16 [+1.01, +7.11], `slow` +3.03 [+0.73, +5.24].
  - lcb_post: `fast` +4.99 [+0.10, +9.78], `slow` +6.99 [+0.70, +14.21].
- POMDP + RESAMPLE − POMDP: lcb_pre `tara` +3.52 [+0.50, +7.15]; elsewhere not resolved (q7 `tara` +1.33 [−0.76, +3.55]).
- With the fix, the RESAMPLE policies have the highest point estimates on pre-release problems in `tara` and `fast`:
  - q7 `tara`: fixed resample 22.46, against submit untested at 20.78.
  - q7 `fast`: POMDP + RESAMPLE and fixed resample 67.36, against test once at 65.88; the difference is +1.48 [−0.57, +3.55].
  - lcb_pre `tara`: POMDP + RESAMPLE 10.98, against submit untested at 8.44.
  - lcb_pre `fast`: POMDP + RESAMPLE and fixed resample 54.96, against test once at 54.10.
  The differences from the best trivial baseline are not in the tables, and the ones that are (against the POMDP) are resolved only in lcb_pre `tara`.
- Post-release, fixed resample is far below test once: lcb_post `fast` −7.58 against 6.85.

**Fixed policies after the last-action fix**: only `slow` rows change, by under 1 unit. For
example, q7 fixed retry goes from −9.47 to −9.98, with give-up 15.0%, now the same as in `fast`.

**Against A6's reading.** Post-release and in `slow`, A6's reading stands: the best policy is a
trivial baseline (submit untested in `tara`, test once in `fast`, give up or test once in `slow`).
On pre-release problems in `tara` and `fast` it no longer holds as stated:
- The attempt-indexed planner repairs.
- RESAMPLE policies have the best point estimates, a few units above the baselines.

None of these gains over the baselines is resolved here. The paired differences against the
best baseline need to be added to the tables before anyone claims them.

## Checks

- Unaffected rows equal A6 to every digit: every planner row without RESAMPLE, `test_only`, `submit_untested`, `fixed_rollback`, and the fixed and restart rows in `tara` and `fast`.
- `no_fresh_draw_left` requests: 0 on all datasets, columns and policies (A6: 99 on q7 and 219 on lcb_pre, for `pomdp_resample` alone).
- Recording checks identical to A6 (same counts in each JSON's `checks`).
- Per-round rates agree with A4's strict-label rounds (pre-release 0.139 / 0.052 / 0.013 over all problems).
- Code: `pytest repro/tests` passes, including new tests for the fresh-draw limit, the per-round fit, the by-attempt policies, and the fixed policies' last-action gate (wrapper and patch).

## Caveats

- Status `pilot`: run on uncommitted code (`code.diff`). Rerun after committing for `final`.
- With RESAMPLE, the planner still assumes, when it looks ahead, that fresh draws never run out. Only its actual choices are limited.
- `pomdp_resample_by_attempt` on q7 `tara`: 44 requests to repair code that passed its public tests (her column has no give-up, and the planner repairs low-belief passing code). The recording cannot answer them, so they are charged and return the same code. This biases that row down.
- Fixed rollback rows are still not usable (15–63% of episodes repair after a rollback, which no recording contains), as in A6.
- One model, `multi_none` chains, temperature 0.7. Only lcb_post (45 problems) is post-release. Q7 and lcb_pre are seen problems. About 15 policies are compared per cell, so a single CI just excluding 0 is weak evidence.
- `resample_resets=True` is an assumption (see Setup).

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `code.diff` | uncommitted code at run time, against `21019e5` |
| `eval/replay_{q7,lcb_post,lcb_pre}.txt` | tables: utility, correct, gave up, calls, tests, rollbacks, off-chain, paired differences |
| `eval/replay_{q7,lcb_post,lcb_pre}.json` | same plus fitted rates per fold (including `repair_by_round`), recording checks, off-chain reasons |
| `eval/replay_{q7,lcb_post,lcb_pre}.png` | utility by policy with CIs, one panel per cost column |
| `eval/strict_cache_*.json` | private-test regrade of chain code (copied from A6) |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

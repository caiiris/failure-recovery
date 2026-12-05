# Q7: S*'s self-debugging on LiveCodeBench v2 with Qwen2.5-Coder-32B

| | |
|---|---|
| Date | 2026-12-03 (repairs finished 12-03; analysed 12-04) |
| Owner | iris |
| Component | ask |
| Status | pilot |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 7, entries "2026-12-03 19:57", "2026-12-03 20:46", "2026-12-04 15:06" (results) and "2026-12-04 16:53" (regrade audit) |
| Code | `0531116` plus uncommitted changes in `code.diff`; analysis `repro/analysis/sstar_compare.py` |

## What and why

S* (arXiv 2502.14382, Table 1) reports Qwen2.5-Coder-32B going from 47.4 to 59.5 on LCB v2
after 2 rounds of self-debugging on public tests. That is 12.1 / 52.6 = 23% of failures fixed.
On post-release medium problems our repairs fix 5–9% (Q2, Q5). Q7 asks: on S*'s problems,
do we get S*'s number? If we do, our pipeline is fine and the low rates elsewhere come from
the problems.

Pre-registered (log, 12-03 19:57): reproduced if 23% lies inside our 95% CI (bootstrap over
problems) for the fraction of failures fixed after 2 rounds.

## Setup

LCB v2 (`test.jsonl` + `test2.jsonl`, 2023-05-07 to 2024-05-25), LeetCode part only: 235 of
S*'s 511 problems (79 easy, 113 medium, 43 hard). The first attempts use F1's prompt and
decoding, 3 per problem, T = 0.7. Every first attempt that fails a public test (and at least
one hidden test) was repaired once per condition, for up to 3 rounds, stopping on a public pass:

- `multi_reason_history`: one chat; each round asks the model to explain why the code fails, then fix it. Closest to S*.
- `multi_none`: code-only repair from the latest code and feedback.

Label: strict (public AND all hidden tests), the same for first attempts and repairs. The
hint pilot graded repairs without one held-out hidden test, so `sstar_compare.py` regrades
every round's code on all tests (`eval/regraded_rounds.json`).

Differences from S*:
- LeetCode only.
- Our prompts, not DSPy's.
- 4,000 tokens per call, not 1,000.
- Up to 3 rounds (round 2 is the comparison).
- Our first-attempt accuracy is much higher (70.8% vs 47.4%), since AtCoder and Codeforces are left out.

So only the fraction of failures fixed is compared, not accuracy.

## Command

```bash
modal run --detach repro/modal/lcb_baseline.py::run --n 235 --difficulty all --lcb-version v2 --out /results/lcb_v2_32b_modal
# app ap-uw9jbS4AFAzcXWp3BtMYLG, launched 2026-12-03 19:57
modal volume get fr-results lcb_v2_32b_modal repro/experiments/2026-12-03_Q7_sstar_v2_selfdebug_32b/gen
python -m repro.ask.hint_pilot pool --gen-dir repro/experiments/2026-12-03_Q7_sstar_v2_selfdebug_32b/gen/qwen25_32b --difficulty all --released-after "" --out repro/experiments/2026-12-03_Q7_sstar_v2_selfdebug_32b/eval/pool.jsonl
# step 2 spawn: fr-ask-pilot run(<pool text>, '/results/ask_q7_v2_32b', 1, 16, 'multi_reason_history,multi_none', 0), call fc-01M8ZNYNHWZSBW1619KAEG26JN
modal volume get fr-results ask_q7_v2_32b/eval/summary.json repro/experiments/2026-12-03_Q7_sstar_v2_selfdebug_32b/eval/
modal volume get fr-results ask_q7_v2_32b/eval/trajectories.jsonl repro/experiments/2026-12-03_Q7_sstar_v2_selfdebug_32b/eval/
python -m repro.analysis.sstar_compare --run repro/experiments/2026-12-03_Q7_sstar_v2_selfdebug_32b
```

## Results

All numbers are from `eval/sstar_compare.json`, with 95% bootstrap CIs over problems. Counts:
705 first attempts on 235 problems; 206 strict failures; 148 of them were repaired. The
other 58 cannot be repaired by public-test self-debugging: 51 pass the public tests, and 7
fail them but pass all hidden tests.

**Pre-registered check: consistent with S*, but not a confirmation.** After 2 rounds,
`multi_reason_history` fixes **17.5% [11.5, 24.2]** of all failures. S*'s 23% lies inside the
interval, near its upper end. The interval is wide (206 failures on 72 problems), so the data
are consistent with S*'s number and also with numbers as low as about 12%. Plain repair
(`multi_none`) fixes 13.1% [7.5, 19.5], which excludes 23% (14.1% [8.1, 20.6] in a second
regrade of the same code, which also excludes it; see the note below the table).

Fraction of all failures fixed, % (accuracy over all 705 attempts in brackets after the number):

| | after 1 round | after 2 rounds | after 3 rounds |
|---|---|---|---|
| `multi_reason_history` | 12.6 [7.7, 18.1] | 17.5 [11.5, 24.2] (acc. 75.9) | 20.9 [14.1, 27.9] |
| `multi_none` | 11.7 [6.4, 17.5] | 13.1 [7.5, 19.5] (acc. 74.6) | 13.1 [7.5, 19.5] |
| fresh attempts, same number of calls | 14.1 [9.4, 19.5] | 20.9 [13.9, 29.1] | – |

First attempts: 70.8% [65.5, 75.9] strictly correct.

> **Grading is not fully deterministic (audit, 12-04 16:53).** Regrading the same saved code
> a second time flipped 6 plain-repair rounds from fail to pass: `2849_p0` rounds 1–3,
> `2849_p1` rounds 2–3 and `3411_p0` round 3 (timing-dependent tests, like `3376_p0` below).
> No `multi_reason_history` round changed, so the pre-registered 17.5% [11.5, 24.2] stands. In
> the second regrade `multi_none` reads 12.1 / 14.1 / 14.6 after rounds 1 / 2 / 3 (CI after 2
> rounds [8.1, 20.6]). The table keeps the first regrade; both are saved
> (`eval/regraded_rounds.json`, `eval/regraded_rounds_rerun_1204.json`). Read plain repair as
> about 13–14%.

1. **Resampling does as well as self-debugging.** A fresh first attempt costs one call, the
   same as one repair round. The problem's other two first attempts fix as many failures as
   one round (14.1 vs 12.6) or two rounds (20.9 vs 17.5) of repair. None of these differences
   is resolved. This is the same finding as A4 on LCB medium.
2. **Reasoning with history vs plain repair is not resolved** at 2 rounds: +6.1 points
   [−1.2, +13.3] on the 148 repaired attempts, or +4.7 [−3.5, +12.3] in the second regrade. The hint pilot's summary reports +8.8 [1.4, 15.9],
   but that is after 3 rounds and graded without the held-out test. Plain repair adds
   little after round 2 (0 or +0.5 points in round 3, depending on the regrade); reasoning with
   history keeps adding a little (+3.4 points).
3. **By difficulty** (after 2 rounds, `multi_reason_history`, % of failures fixed):
   - easy: 37.5 (8 failures, uninformative);
   - medium: 21.9 [12.6, 31.7] (105 failures);
   - hard: 10.8 [3.8, 18.0] (93 failures).
4. **Same pipeline, different problems.** On these medium problems (pre-release, 2023–24) a
   repair round fixes far more failures than on post-release medium problems (Q2: 4.8% of
   repaired attempts after one round; here 21.5% [11.1, 33.3] after one round of `multi_none`).
   The prompts, model and grader are the same; Q2's rate used the lenient label, which if
   anything favours Q2. So the low rates in Q2 and Q5 come from the problems, as Q6
   found with a single round, not from a broken pipeline. This does not tell "seen in
   training" apart from "easier": the v2 problems predate the model.

## Checks

- Pool rebuilt on Modal is byte-identical to the local `eval/pool.jsonl` (148 attempts, 72 problems).
- 296 trajectories (148 × 2 conditions), no failed requests.
- The final-round success in the hint pilot's `eval/summary.json` (`multi_reason_history` 29.1% of the pool, lenient
  label) matches the strict regrade after 3 rounds (29.1%). For `multi_none` the lenient label
  gives 20.3% and the strict regrade 18.2%: three repairs pass everything except the held-out test.
- One attempt (`3376_p0`, `multi_reason_history`) was graded correct at the end of the run and
  wrong in its last round, with the same code: a timing-dependent test. The strict regrade
  grades that code once more and uses that result. The same kind of test makes the regrade
  itself vary for `2849` and `3411_p0` (note below the results table).
- First-attempt label: the 12-03 20:46 log entry gives 71.8%, which is the hidden-only label
  (506 / 705); strict is 70.8% (499 / 705).

## Caveats

- 235 of S*'s 511 problems, with our prompts and token limit; S*'s exact prompts and number of
  samples differ. Agreement within a wide CI is the most this run can show.
- The fraction-fixed denominator includes 58 failures that public-test self-debugging cannot
  reach (S*'s denominator has the same kind). The 7 that fail public tests but pass hidden ones
  were left out of the pool by its construction; repairing them could raise our number by at
  most 3.4 points.
- 31 of the 148 `multi_reason_history` final calls hit the 4,000-token limit (reasoning is long);
  those responses may contain no complete code and then count as not fixed. This may understate that condition.
- Pre-release problems: possible training-data overlap; see Q6 for pre- vs post-release.
- One sample per condition; 72 problems with failures.

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `code.diff` | uncommitted code at launch |
| `gen/qwen25_32b/` | first attempts (F1's pipeline): `critic_results.jsonl`, raw responses, heuristics |
| `eval/pool.jsonl` | the 148 failed attempts that were repaired |
| `eval/trajectories.jsonl` | one row per (attempt, condition), every round's code and calls |
| `eval/summary.json` | hint pilot summary (lenient label, held-out test excluded) |
| `eval/regraded_rounds.json` | strict regrade of every round's code |
| `eval/sstar_compare.json` | all numbers above, with CIs, overall and by difficulty |
| `eval/regraded_rounds_rerun_1204.json`, `eval/sstar_compare_rerun_1204.json` | second regrade of the same code (12-04 audit); differs in 6 `multi_none` rounds |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

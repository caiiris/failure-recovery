# A9: Signals that predict when trying again pays, against the planner's repair threshold

| | |
|---|---|
| Date | 2026-12-04 |
| Owner | iris |
| Component | analysis |
| Status | pilot (uncommitted code; rerun as final after commit) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, entry "2026-12-04 20:49" |
| Code | `21019e5` plus uncommitted and untracked files in `code.diff` |

## What and why

A6 and A8 found that the controllers use one pooled repair rate per fold, so the fitted rates
fix the same decision for every problem. A8 also found that on problems beyond the model's
reach the controller repairs and loses. This checks whether anything the controller can see when
the first attempt fails its visible tests separates attempts a repair (or a fresh draw, or an
ask) will fix from those it will not, by enough to fall on both sides of the rate at which the
planner starts repairing.

What it checks: rates by signal with CIs over problems, against the planner's threshold. A
signal is useful for the controller only if its strata fall on opposite sides of that threshold.

## Setup

- Units: first attempts that failed their visible tests and have recorded repairs. lcb_post 104 (39 problems, Q5 chains), lcb_pre 158 (68, Q6), q7 148 (72, Q7), hec 537 (86, Q9 damaged). Same recordings and strict labels as A6 and A8 (A6's regrade cache, no regrading).
- Signals:
  - `public_frac`: none vs some of the public tests passed (LCB only).
  - `siblings`: how many of the problem's other 2 first attempts passed their visible tests.
  - `length`: completion tokens below vs above the median.
  - `difficulty`: Q7 only.
  - `repeat`: for the second repair, whether the first repair returned the same code.
  - Truncation (no first attempt ended on the token limit) and syntax errors (2 of 424 LCB failures) are too rare to use.
- Outcomes:
  - `repair_1`: the first repair is correct (mean over the recorded chains of that attempt).
  - `fresh`: on LCB, the share of the problem's other first attempts that are correct; on HEC, Q9's `fresh`.
  - HEC also `ask_q` and `ask`.
- Planner threshold: the `repair_success` above which the POMDP, right after the first attempt fails its visible tests, repairs rather than stops. The other rates are at the A6 / A8 fold means; `max_repairs` is 3 on LCB and 1 on HEC.
- 95% CIs by bootstrap over problems (B = 1000, seed 42).

## Command

```bash
.venv/bin/python -m repro.analysis.repair_signals --out repro/experiments/2026-12-04_A9_repair_signals/eval
```

## Results

From `eval/repair_signals.txt`.

**Planner thresholds** (repair after a failure if `repair_success` exceeds): her column 4.5%,
fast 12.0–12.9%, slow never (at C_ver 90 the controller gives up at once on every dataset).

**Agreement among samples (`siblings`) separates repair success strongly; nothing else does.**

| First repair fixes | 0 of 2 other samples pass | 1 passes | 2 pass |
|---|---|---|---|
| lcb_pre | 5.1% [0.0, 12.1] (n 107) | 22.4% [7.9, 39.5] (38) | 61.5% [34.6, 84.6] (13) |
| q7 | 5.4% [0.0, 13.3] (92) | 31.2% [12.5, 53.1] (32) | 37.5% [16.7, 54.3] (24) |
| hec | 14.9% [9.3, 21.3] (456) | 30.8% [16.0, 46.7] (52) | 37.9% [19.4, 58.6] (29) |
| lcb_post | 3.4% [0.0, 7.9] (89) | 0.0% (12) | 50.0% (3) |

- On lcb_pre and q7, the "0 other samples pass" stratum (about two thirds of failures) is below the fast threshold, and the other two are above it. That is the case in which one pooled rate gives the wrong decision for part of the attempts. In A6, the pooled per-repair rate (0.06–0.09) was below the threshold, so the controller never repaired, including on the third of failures where the first repair works 22–62% of the time.
- On HEC every stratum is above the fast threshold, so the signal would not change the decision there. On lcb_post almost every failure is in the "0 pass" stratum, below every threshold.
- Asking on HEC does not depend on agreement (`ask_q` 35.1%, 30.8%, 48.3%; `ask` 66.7%, 67.3%, 72.4%). The help works about as well whether or not the model can solve the problem on its own.
- A fresh draw on HEC: 1.3% [0.2, 2.8] at "0 pass", 9.6% at "1", 41.4% [23.1, 58.1] at "2". On LCB, `fresh` by `siblings` is circular (the fresh draws are the siblings themselves), so it is not reported as evidence.

**Other signals.**
- `public_frac`: no separation (lcb_pre 15.2% vs 13.0%, q7 17.2% vs 15.5%).
- `difficulty` (q7): hard 8.1% [1.5, 17.5] vs medium 21.5% [10.7, 34.6]. Hard is below the fast threshold and medium above, but the CIs overlap.
- `length`: shorter code is repaired more often on q7 (21.6% vs 10.8%) and lcb_pre (17.1% vs 10.8%), with overlapping CIs.
- `repeat`: after a first repair that returned the same code, the second repair works 0.0% (lcb_post, q7) and 1.9% (lcb_pre), against 1.3–6.1% after a changed one. Small n. This is the direction the two-type finding predicts.

## Checks

- Pooled rates match earlier runs: hec `repair_1` 17.7%, `fresh` 4.3%, `ask_q` 35.4%, `ask` 67.0% (Q9); lcb_post 4.3% (A4 p_1, `multi_none`); lcb_pre 13.9% (A4's strict-label first pre-release rate).
- The threshold function is tested in `repro/tests/test_replay_hec.py`: the planner repairs just above it and not just below.

## Caveats

- Agreement is free only if the agent has drawn several samples before deciding. Drawing 2 extra samples costs 2 model calls (20 in fast), which this table does not charge. A policy that uses the signal is a different policy (sample 3, test all, then decide), close to the paper's selection setting, and has to be scored in the replay with those calls charged before any claim of a gain.
- Agreement is a problem-level signal: it mostly says which problems the model can solve. It does not say which bug in a solvable problem is fixable.
- The thresholds use the pooled rates for everything except `repair_success`. With the attempt-indexed rates, they would move.
- Five signals across four datasets and up to four outcomes. Only the agreement effect is large and consistent across datasets; the others are within noise.
- The lcb_post strata other than "0 pass" have 12 and 3 attempts.

## Files

| Path | What |
|---|---|
| `config.json` | setup |
| `code.diff` | uncommitted and untracked code at run time, against `21019e5` |
| `eval/repair_signals.txt` | rates by signal and outcome, thresholds |
| `eval/repair_signals.json` | same, machine-readable, with fold-mean rates |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

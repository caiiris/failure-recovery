# Q8: does the user's answer help repair on HumanEvalComm (train split)?

| | |
|---|---|
| Date | 2026-12-04 |
| Owner | iris |
| Component | ask |
| Status | superseded by Q9 (`2026-12-04_Q9_hec_ask_train_t07_32b`, same design at T = 0.7 plus a realistic user) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 7, entry "2026-12-04 14:30" |
| Code | `1f6b731` plus uncommitted changes in `code.diff` (the HumanEvalComm builder and `repro/ask/hec_pilot.py`), since committed as `25cd7d3` |

> **Wrong temperature.** This run used T = 0.2 / 1024 tokens, Tara's default for her small
> assert datasets. The LCB runs and Q2–Q7 use T = 0.7 / 4000, so its rates are not
> comparable with theirs. HumanEvalComm now decodes at T = 0.7 (`repro/adapters/run.py`
> `DECODING_BY_BENCHMARK`, `hec_pilot_v2`). Rerun before using these numbers.

## What and why

First run on the E6 benchmark chosen on 12-03 (`INTEGRATION.md` I17). The question: does
adding the original description (the simulated user's answer) to Tara's repair raise success
over a plain repair by more than 6.5 points on damaged descriptions? It also checks the effect
against a placebo on intact descriptions, both within and beyond the model's reach.

What it checks: the pre-registered rule in `repro/ask/HEC_SPEC.md` section 5. Ask is worth
modelling as a real action on HumanEvalComm if the 95% CI of (ask − none) on failed
damaged-description attempts lies above 6.5 points (A4's c_a / 20). A CI below 6.5 would mean
ask does not pay at Tara's costs even when information is missing.

## Setup

Qwen2.5-Coder-32B on vLLM (one A100). Tara's generate and repair prompts and her decoding
(T = 0.2, 1024 tokens) through `LocalQwenAgent`; her runner and offline grading. The
data is the 680 train tasks (118 problems × up to 8 descriptions) from
`prepare --dataset humanevalcomm`, with 3 samples each. Every first attempt that fails its
visible tests gets three repairs from the same code: `none`, `ask` (with the original
description as `human_hint`) and `fresh` (a new attempt). `none` and `ask` share a seed. A
problem is *within reach* if its intact-description first attempts are correct in at least
half the samples. Every interval is a 95% bootstrap over problems. Eval split untouched.
Differences from the shared setup: HumanEvalComm instead of LCB, by design (I17).

## Command

```bash
.venv/bin/python -m repro.adapters.run prepare --dataset humanevalcomm --out repro/data/humanevalcomm_tasks
modal run --detach repro/modal/ask_pilot.py::hec_main --tasks repro/data/humanevalcomm_tasks --out /results/ask_hec_pilot_32b
modal volume get fr-results ask_hec_pilot_32b/eval/summary.json repro/experiments/2026-12-04_Q8_hec_ask_train_32b/eval/
modal volume get fr-results ask_hec_pilot_32b/eval/trajectories.jsonl repro/experiments/2026-12-04_Q8_hec_ask_train_32b/eval/
```

## Results

**Verdict: above the bar.** On failed damaged-description attempts (552 attempts, 82
problems), repair success is 18.3% [12.7, 25.2] without the answer and 64.9% [54.8, 75.8]
with it. The difference is **+46.6 points [36.5, 57.1]**, against a bar of 6.5
(`eval/summary.json`, `decision`).

First attempts, % correct (visible AND hidden tests), 3 samples per task (`first_attempt_correct_pct`):

| Description | original | 1a | 1c | 1p | 2ac | 2ap | 2cp | 3acp |
|---|---|---|---|---|---|---|---|---|
| % correct | 88.1 | 55.9 | 85.3 | 48.6 | 42.0 | 49.1 | 38.3 | 50.0 |
| attempts | 354 | 354 | 354 | 354 | 348 | 159 | 81 | 36 |

Repair success on attempts that failed their visible tests, % (`repair_success_on_failed_attempts`):

| Cell | attempts (problems) | none | ask | fresh | ask − none |
|---|---|---|---|---|---|
| damaged, all | 552 (82) | 18.3 | 64.9 | 2.2 | +46.6 [36.5, 57.1] |
| damaged, within reach | 431 (69) | 22.0 | 77.0 | 2.3 | +55.0 [44.6, 65.2] |
| damaged, beyond reach | 121 (13) | 5.0 | 21.5 | 1.7 | +16.5 [4.7, 31.5] |
| original (placebo), all | 22 (8) | 4.5 | 13.6 | 4.5 | +9.1 [0.0, 28.6] |

By damage type, ask − none (`eval/by_category.json`):
- Missing information gains the most: 1p (incomplete) +66.1 [52.3, 79.8] (3.1% → 69.3%),
  2ap +59.6, 2cp +73.8.
- Ambiguity: 1a +43.2 [28.2, 58.8], 2ac +30.4.
- Inconsistency alone does not: 1c +5.1 [−7.7, 23.1], n = 39. These attempts mostly fail
  for other reasons, since the visible tests already show which statement is right.

End to end on damaged descriptions (first attempt, then at most one repair if visible tests
fail): 62.0% correct with plain repair, 77.3% with the answer. The first attempt alone gets 56.0%.

For Tara's model, on train: `repair_success` = 0.18 [0.13, 0.25] and `helpful_repair` = 0.65
[0.55, 0.76], both on failed damaged-description attempts. Her defaults are 0.40 and
0.65. So her assumed gain from a useful hint is about right here, but her plain-repair rate is
about twice what we measure.

## What it means for the project

Read with the temperature caveat at the top: the direction is clear, the exact numbers wait for Q9.

- **The ask story now has evidence on both sides.** On LCB (Q1–Q4) no help moved repair success
  by more than about 2 points; the descriptions are complete, so there is nothing to ask. On
  HumanEvalComm the answer adds about 47 points after a failure. So a cost-aware controller
  should never ask on LCB and should ask after a failed test here. That contrast is the result
  E6 should show: a cleaner claim than "asking helps" or "asking does not help".
- **A user fills in missing information but does not make the model smarter.** Gains track
  what was removed (incomplete +66, ambiguous +43, inconsistent +5) and shrink on problems the
  model cannot solve even when the description is intact (+16.5 vs +55).
- **The headline number is selected.** +46.6 is measured only on attempts that already failed.
  End to end on damaged descriptions, the gain is about +15 points (62.0 → 77.3%), in line with
  published results (Ambig-SWE +21, ConvCodeWorld +15).
- **Tara's assumed rates need fixing.** `helpful_repair` 0.65 matches what we measure.
  `repair_success` 0.40 is about twice what we see here (0.18) and on LCB (0.05–0.16, Q2, Q6).
  Her controller is too optimistic about plain debugging, which also affects when it asks.
- **Will the controller learn to always ask?** Not always, but on HumanEvalComm it would ask
  often at Tara's price.
  - The arithmetic, in her units (+10 / −10, ask 1.3): asking after a visible failure is worth
    about +8 with a perfect user and about +6 at her default reliability (0.75). It stops paying
    only above a human cost of about 7–9.
  - The limits: she allows at most one ask per episode, and only after a visible failure
    (28% of first attempts); on LCB it would never ask.
  - What is too generous is the simulated user, which hands over the whole description
    unasked. Q9 adds a realistic user who answers only the agent's questions.

## Next

1. Q9 (running): the same at T = 0.7, plus the realistic user (`ask_q`). Its `ask_q` result is the
   number E6 uses; the gap to `ask` shows how much of Q8's gain came from a too-generous user.
2. E6: Tara's controllers on the 39 eval problems with Q9's rates, sweeping `human_reliability`
   and C_human. Baselines: never ask, always ask, ask after a failed repair. Output: where
   asking stops paying. Runs on her simulator, no GPU.
3. Use the measured `repair_success` (not 0.40) in Tara's controller for the LCB experiments too.
4. In the report, LCB post-release stays the main benchmark and the paper comparison. HumanEvalComm
   is the secondary setting for ask, with the contamination and best-case-user caveats.

## Checks

- 2,040 / 2,040 (task, sample) rows succeeded with no request errors. All first attempts
  finished normally; 9 of 1,722 repairs hit the 1024-token limit.
- `eval/summary.json` recomputed locally from `trajectories.jsonl`: identical.
- Intact-description first attempts 88.1% vs 87.2% under HumanEvalComm's own protocol in Q3
  (different prompts, no tests shown there): consistent.
- Damaged first attempts are higher than in Q3 (for example 1p 48.6% vs 20.1%). Expected: here the
  agent sees 3 visible tests from the intact problem, which reveal part of what was removed.
- Plain repair returns the same code in 22.6% of damaged cases (Q2 on LCB: 12–21%).

## Caveats

- **The answer is a best case.** It is the whole original description, delivered every time
  (the useful draw). In E6, `human_reliability` < 1 and an imperfect user scale this down.
  Simulated users that answer completely overstate gains (`HEC_SPEC.md` section 6).
- **The placebo is too small to use.** The model rarely fails an intact description: 22
  attempts on 8 problems, almost all beyond reach. The placebo-corrected effect
  (`ask_effect_beyond_placebo`) is reported in the summary but not interpretable. The
  within-reach version rests on 1 attempt. So "more text or a second look" is not ruled out
  as part of the gain. The size of the effect on 1p (missing information) against 1c
  (none missing) points to information, not a second look.
- **The fresh baseline is weak.** At T = 0.2 a new attempt is nearly the old one: 2.2%. The
  ask − fresh comparison (+62.7) therefore says little about resampling at higher temperature.
- **Contamination.** HumanEval is in pretraining data (`HEC_SPEC.md` section 4). The original
  description may help partly by triggering recall of a memorized solution. The beyond-reach
  stratum (problems not solved even when intact) still gains +16.5, which recall alone
  would not give.
- Train split only, one model, one repair round, 3 samples at T = 0.2 (samples are strongly
  correlated). Variants of one problem share tests; the bootstrap resamples problems.

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `code.diff` | uncommitted code the run used |
| `split_manifest.json` | the task files' manifest (split, counts, drops) |
| `eval/trajectories.jsonl` | one row per (task, sample): first attempt and repairs, with code and model output |
| `eval/summary.json` | `hec_pilot summarize` output (all cells, CIs, decision) |
| `eval/by_category.json` | ask vs none per damage category |
| `logs/vllm.log` | server log |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

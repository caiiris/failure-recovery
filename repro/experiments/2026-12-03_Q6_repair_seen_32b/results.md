# Q6: Does Qwen2.5-Coder-32B repair better on problems released before it (possibly seen)?

| | |
|---|---|
| Date | 2026-12-03 |
| Owner | iris |
| Component | ask |
| Status | pilot |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 7, entry "2026-12-03 19:45: Q6, repair on problems released before the model (launched)" |
| Code | `561868d` plus uncommitted changes in `code.diff` |

## What and why

On F1's failed first attempts on the 162 LCB-medium problems dated on or before 2024-11-12, is repair success higher than on the post-release pool (Q2/Q5), under the same prompts?

What it checks: S* (arXiv 2502.14382) reports Qwen2.5-Coder-32B fixing about 23% of its failures with 2 rounds of self-debugging on LCB v2 (2023-05..2024-05, before its release), against our 5-9% on post-release medium problems (Q2, Q5). Both of our pools are LCB medium, so this holds the difficulty level fixed and changes only the release date. "Seen problems repair better" counts only if the 95% CI of Q6 minus Q2 `none` excludes 0 (unpaired bootstrap over problems, each pool resampled separately).

## Setup

Model, data, split and hyperparameters are in `config.json`. Differences from the
shared setup in `repro/PROJECT_PLAN.md`: pool from F1's failed first attempts on medium problems dated on or before 2024-11-12 (158 attempts, 68 problems, 2023-05-27 to 2024-11-02) instead of after. Prompts, seeds, grading (hint test excluded from success) and the 4,000-token limit are as in Q2/Q5. Conditions `none` and `multi_none` only, 2 samples each.

## Command

Run from the repository root:

```bash
python -m repro.ask.hint_pilot pool --gen-dir repro/experiments/2026-12-02_F1_lcb_medium_32b_modal/qwen25_32b --released-after "" --released-until 2024-11-12 --out repro/experiments/2026-12-03_Q6_repair_seen_32b/eval/pool.jsonl
modal deploy repro/modal/ask_pilot.py
python -c "import modal; from pathlib import Path; modal.Function.from_name('fr-ask-pilot','run').spawn(Path('repro/experiments/2026-12-03_Q6_repair_seen_32b/eval/pool.jsonl').read_text(), '/results/ask_q6_seen_32b', 2, 16, 'none,multi_none', 0)"
# Modal call fc-01M8ZJFYQY94FMFSFJA61SXWGQ, launched 2026-12-03 19:45
```

## Results

Finished by 20:41 on 2026-12-03 (Modal call `fc-01M8ZJFYQY94FMFSFJA61SXWGQ`). 632 rows, 316 repairs per condition, 68 problems. 95% CIs over problems.

| | Q6, pre-release (68 problems) | Post-release (39 problems) | Difference (unpaired) |
|---|---|---|---|
| `none` | 15.5% [8.9, 23.5], 21 problems solved | Q2: 4.8% [1.4, 9.5], 6 solved | +10.7 [+2.4, +19.7] |
| `multi_none` | 20.9% [13.3, 30.1], 25 solved | Q5: 5.8% [1.4, 11.3], 6 solved | +15.1 [+6.1, +24.3] |

Sources: `eval/summary.json`, `eval/compare_none_vs_q2.json`, `eval/compare_multi_none_vs_q5.json`.

Within Q6, `multi_none` vs `none` (paired): +5.4 [+2.3, +9.4]; success after rounds 1, 2, 3: 15.8%, 19.9%, 20.9%. On the post-release pool the same comparison was +1.0 [-1.0, +3.4] (Q5).

Split by whether F1 solved the problem in another of its 3 attempts (counts only):

| | F1 solved it elsewhere | F1 never solved it |
|---|---|---|
| Q6 `none` | 33/84 (27 problems) | 16/232 (41 problems) |
| Q2 `none` | 3/12 (4 problems) | 7/196 (35 problems) |
| Q6 `multi_none` | 40/84 | 26/232 |
| Q5 `multi_none` | 5/12 | 7/196 |

Most of the gap is composition: 27 of 68 pre-release pool problems are ones the model sometimes solves, against 4 of 39 post-release. Repairs on those succeed about 40% of the time. On problems F1 never solved, pre-release is still higher (6.9% vs 3.6% for `none`, 11.2% vs 3.6% for `multi_none`) but on small counts.

Fresh-attempt baseline (no repair): for each pool attempt, the share of F1's other 2 attempts on the same problem that pass all public and hidden tests (strict label). Pre-release pool 15.5%, post-release (Q2) pool 2.9% (Megha's number; the 1.9% in the log counted the failed attempt itself). A single repair (15.5%) does no better than a fresh attempt on the pre-release pool; `multi_none` (20.9%) uses 2.5 calls per attempt on average (801 repairs), so it does not beat resampling at equal calls either. Repair success excludes the hint test, so it is a slightly easier bar than the fresh number. Splitting the fresh baseline by "F1 solved it elsewhere" is circular (the split is defined by those same attempts), so it is not reported per group.

## Checks

- 632 rows = 158 attempts x 2 conditions x 2 samples; no failed requests.
- `compare_pools` on Q2 against itself gives 4.8% [1.3, 9.4] and difference 0 (matches Q2's summary up to bootstrap draws).
- Truncated rows: 8 (`none`), 33 (`multi_none`); none succeeded.

## Caveats

- Release date is not proof the model saw a problem. Older problems may also be easier within the medium label.
- The pool keeps only seen problems the model still got wrong, so it leans toward the ones it did not memorize.

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

# Q7: S*'s self-debugging on LiveCodeBench v2 with Qwen2.5-Coder-32B

| | |
|---|---|
| Date | 2026-12-03 |
| Owner | iris |
| Component | ask |
| Status | running |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 7, entry "2026-12-03 19:57: Q7, S*'s self-debugging setting on LCB v2 (launched)" |
| Code | `0531116` plus uncommitted changes in `code.diff` |

## What and why

On S*'s LCB v2 (LeetCode part, 235 problems, all difficulties), does Qwen2.5-Coder-32B fix about 23% of its failures with 2 rounds of public-test self-debugging, as S* reports, and how does that split by difficulty?

What it checks: S* (arXiv 2502.14382, Table 1) reports Qwen2.5-Coder-32B going from 47.4 to 59.5 on LCB v2 with 2 rounds of self-debugging on public tests, so about 23% of failures fixed. On post-release medium problems we get 5-9% (Q2, Q5). If Q7 reproduces S*, our pipeline is fine and the gap comes from the problems. Reproduced if 23% lies inside our 95% CI (over problems) for the fraction of failures fixed after 2 rounds.

## Setup

Model, data, split and hyperparameters are in `config.json`. Differences from the
shared setup in `repro/PROJECT_PLAN.md`: LCB v2 (`test.jsonl` + `test2.jsonl`), LeetCode part only: 235 problems, 79 easy, 113 medium, 43 hard, 2023-05-07 to 2024-05-25. First attempts use F1's prompt and decoding (3 per problem). Repairs: `multi_reason_history` and `multi_none`, 1 sample each, up to 3 rounds (round 2 reported for S*).

Differences from S*: LeetCode only (S* uses all 511 problems); our prompts instead of DSPy's; 4,000 tokens per call instead of DSPy's default 1,000; success graded on hidden tests minus the hint test.

## Command

Run from the repository root:

```bash
modal run --detach repro/modal/lcb_baseline.py::run --n 235 --difficulty all --lcb-version v2 --out /results/lcb_v2_32b_modal
# app ap-uw9jbS4AFAzcXWp3BtMYLG, launched 2026-12-03 19:57
modal volume get fr-results lcb_v2_32b_modal repro/experiments/2026-12-03_Q7_sstar_v2_selfdebug_32b/gen
python -m repro.ask.hint_pilot pool --gen-dir repro/experiments/2026-12-03_Q7_sstar_v2_selfdebug_32b/gen/qwen25_32b --difficulty all --released-after "" --out repro/experiments/2026-12-03_Q7_sstar_v2_selfdebug_32b/eval/pool.jsonl
# step 2 spawn: fr-ask-pilot run(<pool text>, '/results/ask_q7_v2_32b', 1, 16, 'multi_reason_history,multi_none', 0)
```

## Results

(Numbers with n and confidence intervals. Each number names the file it comes from.)

## Checks

(Sanity checks run and their outcome: record counts, regrade differences, comparison
with an earlier run or the paper.)

## Caveats

- 235 of S*'s 511 problems (no AtCoder or Codeforces), so the difficulty mix differs a little from theirs.
- Pre-release problems: a high repair rate here does not separate "seen" from "easier"; Q6 (medium only, pre vs post) covers that.

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

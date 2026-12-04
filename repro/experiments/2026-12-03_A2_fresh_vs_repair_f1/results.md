# A2: Fresh try vs repair after a failed try, from F1's saved tries

| | |
|---|---|
| Date | 2026-12-03 |
| Owner | megha |
| Component | analysis |
| Status | pilot (uncommitted code) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, "2026-12-03 21:10: A2" |
| Code | `561868d` plus uncommitted changes in `code.diff` (new files `repro/analysis/fresh_vs_repair.py`, `repro/tests/test_fresh_vs_repair.py`) |

## What and why

After a failed try, is a fresh try more likely to work than a repair? F1 has 3 independent
tries per problem, so a fresh try can be read off the saved records, with no model calls.
Repair success comes from Q2 (`none`): 4.8% [1.4, 9.4] on 104 failed tries.

What it checks: that the fresh-try rate is measured on exactly Q2's pool (39 post-release
problems, 104 tries that fail public and hidden tests), so the two rates are comparable.
Failure would be a different pool size (the script asserts 39 and 104).

## Setup

No model calls. Input is F1's `critic_results.jsonl` (621 tries, shared grader D5). Post-release
problems are the 45 ids in F1's `heuristics_post_release_hidden.json`. CIs are bootstrap over
problems (B = 1000, seed 42). Full list in `config.json`.

A "fresh try" for a failed try is counted three ways:
- `other_tries`: the problem's other two tries (a failed try is not counted as its own fresh try). This is the one to use.
- `next_try`: only the following try. Same result here.
- `all_three_samples`: all three tries of the problem, including the failed one itself. This
  is the count in `EXPERIMENT_LOG.md` thread 4 (1.9%). It is a bit low because the failed try
  is wrong by definition.

## Command

See `config.json` (`command`).

## Results

From `eval/fresh_vs_repair.json`.

Fresh try on Q2's pool (39 problems, 104 failed tries):

| Label | other_tries | next_try | all_three_samples |
|---|---|---|---|
| strict | 2.9% [0.0, 7.0] | 2.9% [0.0, 7.0] | 1.9% [0.0, 4.7] |
| hidden-only | 3.8% [0.9, 8.2] | 3.8% [0.9, 8.2] | 2.6% [0.6, 5.4] |

Repair on the same pool (Q2 `none`): 4.8% [1.4, 9.4]. Every fresh-try interval overlaps it
and contains or nearly contains it. A fresh try is not resolved as better or worse than a
repair. The rates are small either way.

Only 3 of the 39 pool problems (3721, 3748, 3750) have any strict-correct try, so the
fresh-try rate rests on 3 problems.

Second try after a failed first try (one row per problem):

| Label | Problems | First try failed on | Second try right [95% CI] |
|---|---|---|---|
| hidden-only | all 207 | 109 | 11.0% [5.5, 17.4] |
| strict | all 207 | 111 | 9.9% [4.5, 15.3] |
| hidden-only | 45 post-release | 41 | 7.3% [0.0, 17.1] |
| strict | 45 post-release | 42 | 4.8% [0.0, 11.9] |

The rate is higher on all 207 problems because many are easier. It is not comparable with
the repair rate on the hard pool.

## Checks

- The script asserts that the pool is 39 problems and 104 failed tries, equal to Q2's.
- `repro/tests/test_fresh_vs_repair.py`: 4 tests, hand-computed (second try, other tries,
  all-three-samples dilution, ratio of sums).
- Iris's 1.9% [0.0, 4.6] is reproduced by `all_three_samples` (strict), so the two
  numbers differ only by definition.

## Caveats

- Repair success (Q2) and fresh-try success come from the same problems but are different
  measures. Q2's success definition excludes one hint test; here strict means public and hidden.
- The three tries of a problem are correlated through problem difficulty, so effective n is
  about 39, and the pool problems are the ones the model finds hard.
- 3 problems drive the rate. A single other problem would move it by about 1 point.
- Seed 42 gives slightly different interval ends than the first look (seed 0): for example
  strict other_tries was [0.0, 6.9], now [0.0, 7.0].
- Written with AI help (Claude Code).

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `code.diff` | uncommitted code at creation (the new module and test are untracked, so not in the diff) |
| `eval/fresh_vs_repair.json` | all estimates and intervals |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

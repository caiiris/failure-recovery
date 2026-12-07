# A20: Best of 2 repairs against 2 fresh tries

| | |
|---|---|
| Date | 2026-12-06 |
| Owner | megha |
| Component | analysis |
| Status | pilot (uncommitted code) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, "2026-12-06 11:30: A20" |
| Code | `907b58b` plus uncommitted changes in `code.diff` (new files `repro/analysis/best_of_two.py`, `repro/tests/test_best_of_two.py`) |

## What and why

At the same number of model calls, does the better of 2 repairs beat the better of 2 fresh
tries on the 104 failed post-release tries? A2 compared one repair with one fresh try and found
no resolved difference. Q2 has 2 repair samples for each failed try, so this checks the same
thing with 2 calls on each side. It was tried as one more way to raise the repair rate before
deciding to justify the low rate in the report.

What it checks: that the difference between repair and fresh tries is resolved. It would count
as a gain only if the 95% CI excludes 0.

## Setup

No model calls. Pool: Q2's 104 failed first tries on 39 post-release problems (same as A2).
Repair: the 2 samples of Q2 `none` for each try. Fresh: the problem's 2 other first tries from
F1, strict label (public AND hidden). Bootstrap over problems, 1000 resamples, seed 42, mean over
failed tries. Details in `config.json`.

"Best of 2" counts a try as fixed if at least one of its 2 samples is right. Choosing the
better one needs the answer key, so it is an upper bound for what an agent could do.

## Command

Run from the repository root:

```bash
python3 -m repro.analysis.best_of_two repro/experiments/2026-12-02_Q2_hint_pilot_32b repro/experiments/2026-12-02_F1_lcb_medium_32b_modal/qwen25_32b --out repro/experiments/2026-12-06_A20_best_of_two_repair/eval/best_of_two.json
python3 -m pytest repro/tests/test_best_of_two.py -q
```

## Results

From `eval/best_of_two.json`. Percent of the 104 failed tries (39 problems).

| | Repair | Fresh | Repair minus fresh [95% CI] |
|---|---|---|---|
| One sample | 4.8 | 2.9 | +1.9 [-2.1, +6.2] |
| Best of 2 samples | 7.7 | 3.8 | +3.8 [-3.0, +10.7] |

Neither difference is resolved. Best of 2 raises both rates, as it must, but it does not separate
repair from a fresh try.

## Checks

- One-sample rates match A2 and Q2: repair 4.8%, fresh 2.9% (A2 `other_tries`, strict).
- The pool is asserted to be 39 problems and 104 tries. Every try has exactly 2 repair samples.
- `repro/tests/test_best_of_two.py`: 3 hand-computed tests pass.
- A first version of this check was run inline on 12-05 and gave the same rates. Its one-sample
  interval was [-2.4, +6.2]. Here each comparison starts its own seed, so it reads [-2.1, +6.2].

## Caveats

- Repair success excludes Q2's hint test, so it is a slightly easier bar than the fresh number.
- Best of 2 uses the answer key to choose. An agent would have to pick with the public tests.
- 39 problems, and only 3 of them have a right fresh try (A2), so the intervals are wide.
- Written with AI help (Claude Code); the tests are the check on the script.

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `code.diff` | uncommitted code at creation (the new module and test are untracked, so not in the diff) |
| `eval/best_of_two.json` | rates and differences with CIs |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

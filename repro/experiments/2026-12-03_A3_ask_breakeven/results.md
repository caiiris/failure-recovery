# A3: When would asking for help pay? Break-even from the Q2 and Q4 pilots

| | |
|---|---|
| Date | 2026-12-03 |
| Owner | megha |
| Component | analysis |
| Status | pilot (uncommitted code) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, "2026-12-03 21:50: A3" |
| Code | `561868d` plus uncommitted changes in `code.diff` (new files `repro/analysis/ask_breakeven.py`, `repro/tests/test_ask_breakeven.py`) |

## What and why

How much would asking have to raise repair success to be worth its cost, and do the
pilots come close? Uses Q2 and Q4's saved repairs. No model calls.

What it checks: that the paired differences vs Q2 `none` reproduce the intervals in the Q2
and Q4 `results.md` files. Failure would be any interval end more than 0.2 points off.

## Setup

Rough rule: if help raises repair success by d (a fraction) and a correct answer is worth
R = 100 (the paper's reward), asking is worth about R times d. It pays only if the cost of
asking, C_human, is below that. This assumes help only changes one repair's chance of
success and that a correct repair is then verified at the same cost as without help.
Differences vs `none` are paired by problem, bootstrap over the 39 problems (B = 1000,
seed 42). Q4's conditions are compared with Q2's `none`; they were run in a different
server session (noted in Q4). Full list in `config.json`.

## Command

See `config.json` (`command`).

## Results

From `eval/ask_breakeven.json`. Baseline repair success without help: 4.8% (208 repairs).

| Condition | Difference vs no help [95% CI], points | Most asking could be worth (R x upper end) |
|---|---|---|
| test hint (Q2) | −1.4 [−4.5, +1.0] | 1.0 |
| simulated user answers, forced to ask (Q2 `clarify`) | +1.0 [−2.9, +5.1] | 5.1 |
| model chooses to ask, HumanEvalComm prompt (Q2) | −1.9 [−5.5, +1.5] | 1.5 |
| same, told a user is available (Q4) | −1.9 [−5.9, +1.0] | 1.0 |
| separate ask step, Okanagan (Q4) | −0.5 [−2.9, +2.0] | 2.0 |

To pay, asking must raise repair success by C_human / R in points: 1 point at cost 1, 2 at
cost 2, 5 at cost 5, 10 at cost 10, 20 at cost 20, 50 at cost 50.

Reading: even the best case (+5.1 points, the top of the `clarify` interval) would cover a
cost of about 5, the same as the fast oracle's verification cost. The point estimates
cover 1 or less. Any ask that costs more than about 5 does not pay on these problems.

## Checks

- Differences and intervals match Q2 and Q4 `results.md` to within 0.1 point.
- `repro/tests/test_ask_breakeven.py`: 3 tests (hand-computed rates, difference, zero difference).

## Caveats

- The simulated user is the same model, and the pilots test one repair round. A real expert
  or a diagnosis of the bug (Olausson et al.) is not tested.
- 10 to 12 successes per condition, from 11 of 39 problems: the intervals rule out a large
  effect and cannot rule out a small one.
- The break-even ignores that help might also lower the cost of later repairs or let the
  agent stop earlier.
- C_human in paper units is not measured. The values 1 to 50 are a range, not a claim.
- Written with AI help (Claude Code).

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `code.diff` | uncommitted code at creation (new module and test are untracked, so not in the diff) |
| `eval/ask_breakeven.json` | differences, intervals, break-even by cost |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

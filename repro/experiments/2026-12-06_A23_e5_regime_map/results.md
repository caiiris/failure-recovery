# A23: E5, regime map over C_ver and C_gen with R5's measured outcomes (no model calls)

| | |
|---|---|
| Date | 2026-12-06 |
| Owner | iris |
| Component | analysis |
| Status | pilot (input R5 is `pilot`; uncommitted code) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, entry "2026-12-06 21:18" |
| Code | as A22 (`repro/analysis/cost_replay.py`, `cost_tables.py`; `code.diff`) |

## What and why

E5: which method wins as the price of submitting (C_ver) and of a model call (C_gen) vary, in the style of the paper's regime figure. A10 and A11 drew this on synthetic worlds. This map uses R5's measured outcomes. Rules and the paper's heuristics are rescored exactly. The planners are replanned at every price and walked through R5's tape; where they ask for a call the tape lacks, the cell is bounded instead of scored.

## Setup

- **Grid:** C_ver ∈ {5, 10, 20, 35, 50, 70, 90} × C_gen ∈ {1, 4.5, 10, 20}, at G = 0, 25, 50. Test 2, rollback 2.75 and the ask (6.5 plus one call) are fixed, and R is 100. That is 84 cells per task set; (50, 4.5) is R5's setting.
- **Methods:** as A22. "Winner" is the method with the highest mean utility among the fixed rules, the planners and the paper's Bayesian controllers. The two methods that verify more than once are left out. The cell value is the POMDP minus the cross-fitted best fixed rule, with a 95% bootstrap over problems.
- **Bounds:** a planner episode that leaves the tape is bounded, between submitting correct code after what it had spent and the worst case. A cell with any such episode shows those bounds and no interval.

## Command

```bash
for d in hec lcb_user; do .venv/bin/python -m repro.analysis.cost_replay --dataset $d --grid e5 \
    --out repro/experiments/2026-12-06_A23_e5_regime_map/eval; done
.venv/bin/python -m repro.analysis.cost_tables e5 --replay repro/experiments/2026-12-06_A23_e5_regime_map/eval/replay_{hec,lcb_user}_e5.json.gz \
    --out repro/experiments/2026-12-06_A23_e5_regime_map/eval
```

## Results

`eval/e5_regime_map.png`; every cell with its interval and winner is in `eval/e5.txt` and `eval/e5.json`.

![](eval/e5_regime_map.png)

**Cells where the POMDP is above the best fixed rule (interval excludes 0), of 28:**

| G | HumanEvalComm | `lcb_user` |
|---|---|---|
| 0 | 5 | 0 |
| 25 | 9 | 0 |
| 50 | 10 | 0 |

It is never below, in any of the 168 cells. Cells that could not be scored: 1 per G on HumanEvalComm, and 3 to 6 per G on LCB, all at C_gen = 1.

- **HumanEvalComm:** the POMDP gains where model calls are cheap or moderate (C_gen 1 to 4.5) and submitting is not too dear. The gain grows with G. At G = 50 and C_ver 5 to 35 it is +1.8 to +5.6. At G = 50 and C_gen 4.5 the cell's winner is one-step VoI, slightly above the POMDP. At C_gen = 20 every method's best move is to submit or test once, and the planners match that. At C_ver = 90 with G = 0, giving up at once wins. At C_gen = 10 the POMDP's gain is not resolved anywhere except (5, 10) at G = 0 (+2.0 [0.5, 3.5]).
- **LiveCodeBench:** no cell separates the POMDP from the best fixed rule. Wherever it is scored, it equals that rule (or is +0.2, not resolved). The winner moves as the theory expects:
  - submit untested when submitting is cheap or quitting is dear;
  - test once in between;
  - give up when submitting costs 70 or more and G = 0.

  The off-tape cells are all at C_gen = 1, where the planner starts making fresh attempts that no rule recorded. Their bounds are too wide to read.
- **Where the methods win, read with the planners' own picks:** on HumanEvalComm the winner at moderate prices is a planner (POMDP or VoI) or an ask rule. On LCB it is always a fixed rule that does not repair. This is the same split as R5 and A18: repair and asking pay on HumanEvalComm, not on LCB.

## Checks

- R5's planner episodes are reproduced exactly at (50, 4.5), with 0 mismatched of 16,182 and 4,770 (`r5_check` in `eval/replay_*_e5.json.gz`). Cell (50, 4.5) equals A22's Tara column and R5's primary result (+1.7 [0.9, 2.5] at G = 25).
- Tests as A22.

## Caveats

- Off the tape, the planners are bounded, not scored. Only the C_gen = 1 column is affected, on LCB mostly.
- The human's price stays at 6.5, and test and rollback are fixed. A11 has the ask-price axis on synthetic worlds.
- Each cell's interval stands alone, and 168 cells are shown, so a single borderline cell is weak evidence. The pattern is what to read.
- R5 is `pilot`, and its planner changes await Tara's confirmation.

## Files

| Path | What |
|---|---|
| `eval/e5_regime_map.png` | the map: POMDP minus best fixed rule, and the winner, per cell |
| `eval/e5.txt`, `eval/e5.json` | every cell: winner, runner-up, their difference, POMDP minus best fixed rule, rule chosen per fold, unscored methods |
| `eval/replay_<set>_e5.json.gz` | per-problem sums for every method, cell and G |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

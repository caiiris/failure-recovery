# A27: reviewer checks on E1, from R5's tape (no model calls)

| | |
|---|---|
| Date | 2026-12-07 |
| Owner | iris |
| Component | analysis |
| Status | pilot (input R5 is `pilot`; uncommitted code) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, entries "2026-12-07 04:27", "05:16" and "12:17" |
| Code | `repro/analysis/review_checks.py`, `repro/tests/test_review_checks.py`; `code.diff` |

## What and why

A reviewer of the report draft asked:
- what policy the POMDP plays;
- whether its margin survives a cross-validated family of simple rules;
- what happens with pooled or wrong rates and other human prices;
- for a correction for multiple comparisons.

Everything here is computed from R5's episodes and tape, on a laptop CPU. All of it was defined after R5's results were seen, so it is descriptive.

## Setup

- **Rule family (23 rules):**
  - submit untested; test once;
  - up to n = 1, 2, 3 model calls on failing code, as repairs or as fresh attempts;
  - for repairs, the ask once after j = 0, ..., n−1 failed repairs, or never;
  - code that the budget leaves untested is either submitted or given up.

  It holds R5's six rules. Rules do not read costs, so each is walked once through the tape and rescored at every cost point. The two rules that ask after two failed repairs need calls the tape lacks; they are bounded and never chosen. "Best member" is cross-fitted as in R5: on each fold, the member (or give up at once) with the best mean utility on the other folds.
- **Rate variants (POMDP at R5's costs):**
  - pooled: the counts of both task sets added, same fold;
  - other set: the other task set's rates alone;
  - repair and ask success rates ×0.5 and ×1.5;
  - first-attempt correctness −0.1 and +0.1;
  - false-pass rates ×0.5 and ×1.5.

  All probabilities are capped to [0.001, 0.95].
- **Human price:** C_human ∈ {0, 2, 6.5, 15, 30, 60}, with the other costs as in R5, for the POMDP, one-step VoI and the family.
- **Multiplicity:** simultaneous 95% intervals (max-t over the bootstrap over problems).
  - For E5's map: per G, a family of 27 cells on HumanEvalComm (one cell off the tape) and 22 to 25 on LCB. Also all three G together.
  - For the eight description types at each G.

## Commands

```bash
E=repro/experiments/2026-12-07_A27_review_checks/eval
.venv/bin/python -m repro.analysis.review_checks policy --out $E
for d in hec lcb_user; do
  .venv/bin/python -m repro.analysis.review_checks replay --dataset $d --out $E
  .venv/bin/python -m repro.analysis.review_checks agreement --dataset $d --out $E
done
.venv/bin/python -m repro.analysis.review_checks tables --out $E
.venv/bin/python -m repro.analysis.review_checks multiplicity --out $E
# follow-up
for d in hec lcb_user; do
  for g in e5 e2; do
    .venv/bin/python -m repro.analysis.review_checks grid --grid $g --dataset $d --out $E
    .venv/bin/python -m repro.analysis.review_checks grid --grid $g --family extended --dataset $d --out $E
    .venv/bin/python -m repro.analysis.review_checks grid --grid $g --family unchanged --dataset $d --out $E
  done
done
.venv/bin/python -m repro.analysis.review_checks repair_by_description --out $E
.venv/bin/python -m repro.analysis.review_checks paths --dataset hec --point 5,4.5 --give-up 50 --out $E
.venv/bin/python -m repro.analysis.review_checks paths --dataset hec --point 5,1 --give-up 50 --out $E
```

A grid run takes 15 to 85 s; a paths run takes about 4 s.

Run time: about 80 s per replay, and about 80 s per agreement run per task set (18 cores).

## Results

**The policy (`eval/policy.txt`, `eval/agreement_*.txt`).** HumanEvalComm:

| G | What the POMDP plays | Identical whole episodes |
|---|---|---|
| 0 | test once | 100% |
| 25 | test; on a failure repair; if the repair fails, ask; repair once more; submit on a pass, give up otherwise (`f_repair2_ask1`) | 100% |
| 50 | the same start, then it submits the last repair untested and in a few episodes makes another call | at most 80% with any one member |

On LCB it is test once (G = 0, 25) or submit untested (G = 50), in 100% of episodes.

**POMDP minus the cross-fitted best member of the family** (`eval/tables.txt`):

| Costs | G = 0 | G = 25 | G = 50 |
|---|---|---|---|
| R5's (HumanEvalComm) | 0.2 [−0.0, 0.5] | −0.4 [−1.3, 0.5] | 0.4 [−0.6, 1.4] |
| paper fast (HumanEvalComm) | 0.0 [−1.2, 1.2] | 2.6 [0.8, 4.4] | 1.5 [−0.6, 3.6] |
| paper slow (HumanEvalComm) | 0.0 | 0.0 | 0.0 |
| any of the three (LCB) | 0.0 | 0.0 | 0.0 |

- At R5's costs, G = 25, the best member beats R5's best rule by 2.0 [1.2, 2.9]. It is chosen on every fold: test; on a failure ask, repair once, submit on a pass, give up otherwise (`f_repair1_ask0_give_up`).
- So R5's +1.7 is a margin over a weak rule set. Against the family the POMDP ties.
- The one setting where it stays clearly above is paper fast, G = 25. It ties there too once blind-submit rules are added (see the follow-up).

**Rates (POMDP minus the POMDP with its own rates, R5's costs):**

| Variant | HumanEvalComm G = 25 / 50 | LCB G = 25 / 50 |
|---|---|---|
| pooled over both sets | −0.6 [−1.6, 0.5] / 0.0 | −1.8 [−2.8, −0.6] / −7.6 [−9.6, −5.5] |
| other set's rates | −2.2 [−3.8, −0.5] / −4.0 [−6.1, −2.0] | −8.8 [−10.6, −7.0] / −7.6 [−9.6, −5.5] |
| success rates ×0.5 | −2.2 / −4.0 (it stops recovering) | 0.0 / 0.0 |
| success rates ×1.5 | 0.0 / bounds [−0.3, 0.4] | 0.0 / bounds |
| first-attempt correctness ±0.1, false-pass ×0.5 / ×1.5 | 0.0 (G = 0: −0.2 for false-pass ×0.5) | 0.0 |

- With pooled rates, on LCB it asks 0.44 times and repairs 0.94 times per episode at G = 50. So the choice between the two regimes comes from the per-set rates; it is not inferred.
- The policy is insensitive to the prior and the false-pass rate. It changes only when success rates are off by about a factor of 2.
- At G = 0, success rates ×1.5 cost −1.4 [−2.8, 0.0].

**Human price (POMDP minus best member, HumanEvalComm):**
- Asks per episode fall from 0.20 to 0.05 at 15 and to 0 at 30 and 60.
- It is never clearly above the best member.
- It is clearly below at C_human 15, G = 25 (−0.7 [−1.3, −0.2]), and at 30 and 60, G = 50 (−0.9 [−1.3, −0.4]). These are per-comparison intervals over 18 settings.
- LCB: 0.0 everywhere, with no asks.

**Multiplicity (`eval/multiplicity.txt`):**
- E5 on HumanEvalComm, cells with the POMDP clearly above the best fixed rule:

  | G | Per-comparison (A23) | Simultaneous, per G | Simultaneous, all 81 cells |
  |---|---|---|---|
  | 0 | 5 | 2 | 2 |
  | 25 | 9 | 7 | 6 |
  | 50 | 10 | 9 | 9 |

  None is clearly below, and R5's cell at G = 25 stays above (+1.7, simultaneous [0.6, 2.8]). LCB: none above or below.
- Description types, G = 25: no type is resolved with simultaneous intervals (critical value 2.81). The largest are "ambiguous + inconsistent" +3.1 [−0.0, 6.2] and "ambiguous" +2.2 [−0.6, 5.0].

## Follow-up (log entry 2026-12-07 05:16): E5's map against the family, and blind-submit rules

**E5's map against the 23-rule family** (`eval/grid_<set>.txt`). The POMDP comes from A23's replay; the best member is cross-fitted per cell; simultaneous intervals are per G.
- On LCB it is 0 in every scored cell.
- On HumanEvalComm the cells A23 found above the best fixed rule stay above by about the same amount:

  | G | Cells above, per-cell | Cells above, simultaneous | Largest |
  |---|---|---|---|
  | 0 | 0 | 0 | |
  | 25 | 6 | 4 | +2.5 [1.5, 3.5] at C_ver 5, C_gen 4.5 |
  | 50 | 8 | 8 | +5.6 [3.8, 7.4] at C_ver 5, C_gen 4.5 |

  None is below.
- Raising C_ver and G by the same amount shifts every policy's utility equally. So the cell (C_ver, G) gives the same difference as (C_ver + 25, G + 25), and the map has fewer independent cells than it shows.

**Why the POMDP wins there** (`eval/paths_hec_ver5_gen4.5_G50.txt`).
- At C_ver 5, C_gen 4.5, G = 50 it plays: test; repair; test; ask; repair; then it submits the last repair untested.
- No family member does this. Every member tests its last attempt and gives up if that test fails. When a wrong submission costs less than giving up, it is better to skip the last test.

**Extended family: 35 rules** (`eval/grid_extended_<set>.txt`, `eval/grid_e2_extended_<set>.txt`).
- The extension adds a "blind" twin of each rule that makes model calls; the twin submits its last attempt without testing it.
- This twin was added after we saw the POMDP's paths, so it favours the rules.

| HumanEvalComm | 23 rules | 35 rules |
|---|---|---|
| E5, G = 25: cells above (per-cell / simultaneous) | 6 / 4 | 3 / 2 |
| E5, G = 50: cells above (per-cell / simultaneous) | 8 / 8 | 4 / 4 |
| E5, G = 50, C_ver 5, C_gen 4.5 | +5.6 [3.8, 7.4] | +0.9 [−0.2, 2.1] |
| E5, G = 50, C_ver 5, C_gen 1 | +4.4 [3.2, 5.6] | +2.1 [1.2, 3.0] |
| paper fast, G = 25 | +2.6 [0.8, 4.4] | −0.2 [−1.3, 1.0] |
| paper fast, G = 50 | +1.5 [−0.6, 3.6] | +0.5 [−0.7, 1.8] |
| R5's costs, G = 25 / 50 | −0.4 / +0.4 | −0.4 / 0.0 |

- The cells still above with 35 rules are all at the cheapest call cost, C_gen = 1, with C_ver ≤ 20 (G = 25) or ≤ 35 (G = 50). The margin there is +1.1 to +2.1.
- There, the POMDP's paths (`eval/paths_hec_ver5_gen1_G50.txt`) are longer than any rule's:
  - up to three repairs and an ask;
  - after some failures, a fresh attempt instead of a repair;
  - whether it tests the next attempt depends on what came before.
- On LCB the extended family also ties everywhere, and nothing is below.
- With 35 rules, the paper-fast G = 25 win, the one clear win at a paper cost point, is gone.

## Follow-up (log entry 2026-12-07 12:17): the unchanged-repair signal, and what HumanEvalComm's failing test shows

**The signal.** The planners never repair code whose repair came back unchanged (`repair_blocked` in `repro/adapters/all_actions.py`); the rules ignore this. Is that why the POMDP still wins at C_gen = 1?
- Across R5's training folds, a retry of unchanged code fixes it 2.5% of the time on HumanEvalComm (13 of about 530 per fold) and 1.2% on LCB. A normal second repair fixes it 5.7% and 2.1% of the time.
- **83 rules** (`eval/grid_unchanged_<set>.*`, `eval/grid_e2_unchanged_<set>.*`): the 35 rules plus, for every repair rule, twins that give up or make a fresh attempt instead of repairing unchanged code.

| HumanEvalComm, POMDP minus best member | 35 rules | 83 rules |
|---|---|---|
| E5, G = 50, C_gen = 1, C_ver 5 / 10 / 20 / 35 | +2.1 / +2.0 / +1.6 / +1.1 | +2.1 / +2.0 / +1.6 / +1.3 |
| E5, G = 25, C_gen = 1, C_ver 5 / 10 | +1.3 / +1.1 | +1.4 / +1.3 |
| E5, cells above, simultaneous (G = 25 / 50) | 2 / 4 | 2 / 4 |
| paper columns | ties | ties |

- The twins are chosen on one fold of one setting (R5's costs, G = 50). The signal does not explain the remaining edge.
- LCB ties everywhere it is scored. Its C_gen = 1 cells are bounds because the POMDP itself goes off the tape there, as in the 23-rule grid.

**HumanEvalComm's failing public test** (`eval/repair_by_description.txt`). The visible tests are the intact problem's examples, so a failing one shows what the original description asked for. Wrong first attempts that fail their visible tests, G = 0; next attempt correct:

| Description | n | First repair (sees the test) | First fresh attempt (does not) | Wrong repairs passing the visible tests |
|---|---|---|---|---|
| ambiguous | 147 | 0.24 [0.15, 0.34] | 0.09 [0.04, 0.14] | 0.11 |
| ambiguous + inconsistent | 203 | 0.29 [0.20, 0.38] | 0.04 [0.02, 0.07] | 0.15 |
| inconsistent | 47 | 0.21 [0.06, 0.40] | 0.13 [0.04, 0.25] | 0.05 |
| incomplete | 166 | 0.05 [0.01, 0.11] | 0.02 [0.01, 0.05] | 0.09 |
| ambiguous + incomplete | 70 | 0.10 [0.03, 0.21] | 0.04 [0.00, 0.09] | 0.08 |
| inconsistent + incomplete | 53 | 0.07 [0.00, 0.21] | 0.02 [0.00, 0.06] | 0.00 |
| all three | 17 | 0.23 [0.00, 0.59] | 0.12 [0.00, 0.36] | 0.08 |
| original | 30 | 0.20 [0.03, 0.39] | 0.10 [0.00, 0.27] | 0.00 |

- Repair gains most over a fresh attempt where the description is ambiguous. That fits the shown test telling the model what was meant. A repair also sees its old code, so the comparison is not clean.
- Inconsistent descriptions alone do not stand out (n = 47).
- Wrong repairs rarely pass the visible tests (0.00 to 0.15), below the 0.30 of wrong first attempts, though these are harder cases. So there is no sign that repairs overfit to the shown examples.
- The shown test covers part of what asking would give, which lowers ask's value on the ambiguous variants.

## Checks

- **Exact reproduction of R5.** The family's copies of R5's six rules, and the POMDP with its own fold rates, reproduce R5's episodes (actions and grade): 24,273 of 24,273 checked on HumanEvalComm and 7,155 of 7,155 on LCB.
- **Rates from counts.** The rates recomputed from the fits' counts equal R5's fitted rates (checked in `replay`).
- **Tests.** 6 unit tests in `repro/tests/test_review_checks.py`. They also check that the extended families keep the earlier rules first with distinct names, and that an unchanged-repair twin leaves blocked code and repairs otherwise.
- **`grid` against `tables`.** With 23 rules, `grid --grid e2` gives back `tables`' family numbers (for example paper fast, G = 25: 2.6 [0.8, 4.4]; R5's costs, G = 25: −0.4 [−1.3, 0.5]).

## Caveats

- Everything here was defined after R5's results were seen. The family and the variants are our choices.
- The family's best member is cross-fitted, but the family was designed knowing which rules did well in R5. That favours the family.
- Rate variants change all success rates together, not one at a time.
- Off-tape cells are bounded, not scored: the two "ask after two repairs" members, and 16 HumanEvalComm and some LCB episodes for success ×1.5 at G = 50.
- Human-price and family results use the same 157 and 265 problems as R5, so they are not independent evidence.

## Files

| Path | What |
|---|---|
| `eval/policy.txt`, `eval/policy.json` | the POMDP's decision tree per set and G; whole-episode agreement with R5's rules and the gated ask rules |
| `eval/agreement_<set>.txt/.json` | whole-episode agreement with every family member |
| `eval/review_<set>.json.gz` | per-problem sums for the family, rate variants and human prices |
| `eval/tables.txt`, `eval/tables.json` | the comparisons above |
| `eval/multiplicity.txt`, `eval/multiplicity.json` | simultaneous intervals for E5 and the description types |
| `eval/grid_<set>.*`, `eval/grid_extended_<set>.*` | E5's map: POMDP minus the best member of the 23- or 35-rule family |
| `eval/grid_e2_<set>.*`, `eval/grid_e2_extended_<set>.*` | the same at the three paper cost columns |
| `eval/paths_hec_*.txt/.json` | the POMDP's decision tree at another cost point |
| `eval/grid_unchanged_<set>.*`, `eval/grid_e2_unchanged_<set>.*` | the same with the 83-rule family (unchanged-repair twins) |
| `eval/repair_by_description.txt/.json` | HumanEvalComm: first repair and fresh attempt by description type |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

# A28: does planning pay more when repair and asking work better? (E1's fitted model, no model calls)

| | |
|---|---|
| Date | 2026-12-07 |
| Owner | iris |
| Component | analysis |
| Status | pilot (synthetic; uncommitted code) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, entries "2026-12-07 04:40" and "2026-12-07 05:16" |
| Code | `repro/analysis/efficacy_sweep.py`, `repro/tests/test_efficacy_sweep.py`; uses `repro/rl/e1_env.py` (E1's model as an environment) and A27's rule family; `code.diff` |

## What and why

A27 found that the POMDP ties a cross-validated family of simple rules. One explanation is that repair and asking work so rarely that the best policy is short, and a few rules cover it. If so, the planner's margin should grow as recovery works better.

This sweep tests that inside E1's fitted model. It shows what the model predicts; it is not a measurement.

## Setup

- **World:** E1's model with fold 0's fitted rates, for each task set. Every task has a user. Every repair and ask success rate is multiplied by 1, 1.5, 2, 3 or 4, capped at 0.95: plain[k], ask_first, ask_later, repair_after_pass, and the constant rates. Fresh attempts, the prior and the false-pass rates are unchanged. Costs are R5's, at G = 0, 25 and 50.
- **POMDP:** E1's planner, given the true (scaled) rates. In this model it is close to optimal (A24).
- **Comparator:** the best of A27's 23 rules, or give up at once, chosen on 20,000 simulated episodes. It is scored on 20,000 other episodes, so the choice does not profit from the evaluation draws.
- **Difference:** POMDP minus that rule, paired on the same draws, with a normal 95% interval.

## Command

```bash
E=repro/experiments/2026-12-07_A28_efficacy_sweep/eval
.venv/bin/python -m repro.analysis.efficacy_sweep --out $E --episodes 20000
# follow-up
.venv/bin/python -m repro.analysis.efficacy_sweep --extended --out $E
for k in 1 2 3 4; do
  .venv/bin/python -m repro.analysis.efficacy_sweep --fold $k --out $E
  .venv/bin/python -m repro.analysis.efficacy_sweep --fold $k --extended --out $E
done
```

The first run took 70 s on 18 cores; each later run took 70 to 100 s.

## Results

`eval/efficacy_sweep.txt`, `eval/efficacy_sweep.png`. POMDP minus the best rule, in utility points:

| Rates | Factor | p1 / a1 | G = 0 | G = 25 | G = 50 |
|---|---|---|---|---|---|
| HumanEvalComm | ×1 | 0.18 / 0.35 | 0.00 | 0.00 | +0.24 [0.13, 0.34] |
| | ×1.5 | 0.28 / 0.53 | 0.00 | 0.00 | +0.03 |
| | ×2 | 0.37 / 0.71 | 0.00 | 0.00 | +0.02 |
| | ×3 | 0.55 / 0.95 | 0.00 | +0.10 | +0.18 |
| | ×4 | 0.74 / 0.95 | 0.00 | +0.05 | +0.10 |
| LiveCodeBench | ×1 | 0.05 / 0.06 | 0.00 | 0.00 | 0.00 |
| | ×1.5 | 0.08 / 0.08 | 0.00 | 0.00 | 0.00 |
| | ×2 | 0.11 / 0.11 | 0.00 | 0.00 | +0.95 [0.65, 1.26] |
| | ×3 | 0.16 / 0.17 | 0.00 | 0.00 | +1.82 [1.59, 2.04] |
| | ×4 | 0.22 / 0.22 | 0.00 | +0.33 [0.04, 0.61] | +0.97 [0.72, 1.22] |

- **HumanEvalComm rates:** the margin does not grow with efficacy. It stays below 0.25 points at every factor and G.
  - At G = 0 and 25 the best rule is the same one the POMDP plays live: repair, ask after one failed repair, repair once more, give up (`f_repair2_ask1_give_up`).
  - At G = 50 it is fixed escalation (`f_repair3_ask1_submit`).
  - Better recovery makes the problem easier: the first repair works more often, the POMDP uses fewer calls (0.45 down to 0.32 per episode), and a short rule stays near-optimal.
- **LiveCodeBench rates:** the margin appears when repair goes from useless (5%) to marginal (11 to 22%) and giving up is dear. At G = 50 it is +1.0 to +1.8.
  - There the POMDP repairs more than any one rule does (1.2 to 1.3 calls per episode).
  - Asking never helps, because the ask rate stays about equal to the plain repair rate.
- **Reading:** in this model, planning beats the best simple rule where recovery is borderline and quitting is costly, not where recovery works well. Even there the gain is about 2 points at most.

## Follow-up (log entry 2026-12-07 05:16): all five folds, and the 35-rule family

The fold-0 run above was repeated with each other fold's rates. Each fold was also run against A27's extended family, which adds a twin to each rule: the twin submits its last attempt untested.

Every cell where any fold differs by at least 0.3, or where every fold's interval excludes 0, is listed below; all other cells are within ±0.3 of 0 on every fold. The values are POMDP minus the best rule, one value per fold (0 to 4):

| Rates, G, factor | 23 rules | Folds with interval > 0 | 35 rules | Folds with interval > 0 |
|---|---|---|---|---|
| HumanEvalComm, G = 50, ×1 | +0.17 to +0.28 | 5 | 0.00 on every fold | 0 |
| HumanEvalComm, G = 50, ×3 | +0.17 to +0.22 | 5 | 0.00 on every fold | 0 |
| LCB, G = 25, ×4 | +0.00 to +1.72 | 4 | the same | 4 |
| LCB, G = 50, ×1.5 | +0.00 to +0.55 | 3 | +0.27 on fold 0, 0.00 on the others | 0 |
| LCB, G = 50, ×2 | +0.00 to +1.82 | 4 | −0.04 to +0.87 | 3 |
| LCB, G = 50, ×3 | +1.15 to +3.02 | 5 | +0.17 to +2.37 | 4 |
| LCB, G = 50, ×4 | +0.63 to +2.38 | 5 | +0.55 to +2.38 | 5 |

- No fold's interval is below 0 in any of the 30 settings, with either family.
- The small HumanEvalComm margins (at most 0.28) are from submitting the last attempt untested; the blind twins remove them.
- The LCB margins survive the twins. They remain where repair is marginal (rates ×2 to ×4) and giving up costs 50, at about 1 to 2 points, varying by fold.
- So the reading above holds on all five folds. In this model, better recovery alone does not open a gap at HumanEvalComm's rates. The gap appears where recovery is borderline and quitting is costly.

## Checks

- At factor ×1 the POMDP's value is close to A24's fitted-model figure for the same setting (HumanEvalComm, G = 25): 18.79 here against 19.27 there. The draws differ, and a 20,000-episode mean has an interval of about ±0.55. I did not check that A24 used the same fold and user share.
- At ×1, HumanEvalComm G = 25, the best rule is the one the POMDP plays live (A27).
- Tests: `repro/tests/test_efficacy_sweep.py`. Scaling touches only repair and ask rates and caps them, and one job runs.

## Caveats

- **Synthetic.** It assumes better recovery would look like E1's rates times a constant. A stronger model could change the structure as well: which failures are fixable, and how fast repair success decays.
- The rule family is fixed. It was chosen on 20,000 simulated episodes, many more than the about 2,700 a real run gives per task set, which makes the selection easier than in practice.
- The costs are R5's alone. (The first run used fold 0 only; the follow-up covers all five folds.) A23's regime map shows larger margins at other costs (cheap calls, cheap submission).
- The POMDP is given the true rates, so this is the most planning can add with this action set and belief. With rates estimated from data it would add less.

## Files

| Path | What |
|---|---|
| `eval/efficacy_sweep.txt`, `eval/efficacy_sweep.json` | every setting: POMDP and best-rule utility, the rule, the paired difference, calls and asks |
| `eval/efficacy_sweep.png` | the difference against the factor, per task set and G |
| `eval/efficacy_sweep[_fold<k>][_extended].*` | the same for fold k (no suffix: fold 0), against the 23- or 35-rule family |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

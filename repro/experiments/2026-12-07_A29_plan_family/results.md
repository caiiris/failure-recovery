# A29: in E1's model the POMDP chooses a fixed plan; the cross-fitted best plan ties it on R5's tape everywhere

| | |
|---|---|
| Date | 2026-12-07 |
| Owner | iris |
| Component | analysis |
| Status | pilot (post hoc; uncommitted code; R5 unaudited) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, entry "2026-12-07 14:47" |
| Code | `repro/analysis/plan_family.py`, `repro/analysis/review_checks.py` (`grid --family plans`), `repro/tests/test_plan_family.py`; `code.diff` |
| Proofs | `proposition.md` |

## What and why

A27 found that the POMDP ties a cross-validated family of simple rules once rules may submit their last attempt untested. The one remaining gap was +1 to +2 on HumanEvalComm when model calls cost 1. The question here is whether the tie is a theorem about the model rather than a coincidence of our rates.

## The claim (`proposition.md`)

**Proposition 1.** In E1's model the agent observes only visible test results. So a policy that submits at the first visible pass is one fixed word of actions plus an ending (a *plan*), and the best such policy is the best plan. E1's budget leaves 1,587 non-dominated plans, or 405 without rollback.

**Proposition 2.** Without fresh attempts and rollback, the non-dominated plans are exactly A27's non-fresh rules: up to n repairs, one ask right after a failing test, the last repair tested or submitted untested. No assumption on the rates is needed at this budget.

**Proposition 3.** With falling repair rates and any budget, the optimal number of tested repairs is a threshold: repair while \(p_{k+1} > p^*\), with \(p^*\) in closed form. At R5's HumanEvalComm rates this predicts the POMDP's policies at G = 0 (test once) and G = 25 (one repair before the ask).

**The prediction.** The planner's last edge (A27, C_gen = 1) comes from plans the 35 rules cannot express: repairs mixed with fresh attempts. So the full plan family should close it.

## Commands

```bash
E=repro/experiments/2026-12-07_A29_plan_family/eval
.venv/bin/python -m repro.analysis.plan_family check --specs 300 --out $E
.venv/bin/python -m repro.analysis.plan_family fitted --out $E
for d in hec lcb_user; do
  for g in e5 e2; do
    .venv/bin/python -m repro.analysis.review_checks grid --grid $g --family plans --dataset $d --out $E
  done
done
```

Run time on 18 cores: `check` 55 s, `fitted` 93 s, grids 1.5 to 15 min each. No model calls.

## Results

**1. Random instances of the model** (`eval/plan_check.txt`; exact values, no sampling; 600 instances with random rates, costs and G).

| Instances | POMDP = best plan (within 0.01) | POMDP made to submit at every pass, minus best plan | Best plan minus best of the 35 rules |
|---|---|---|---|
| all actions, falling rates (150) | 85% | never above 0 (min −4.4) | > 1 point in 19% |
| all actions, any rates (150) | 85% | never above 0 (min −3.4) | > 1 point in 15% |
| no fresh attempt or rollback, falling rates (150) | 78% | never above 0 | 0 in 100% (without fresh plans) |
| no fresh attempt or rollback, any rates (150) | 72% | never above 0 | 0 in 100% (without fresh plans) |

- Proposition 1 holds in all 600 instances. Made to submit at every pass, the POMDP is never above the best plan.
- Where the unrestricted POMDP is above the best plan (12 to 26% of instances, by up to 29 points), it acts after a pass. That happens when false passes are frequent and submitting is dear.
- Where it is below (at most 3.4 points), its depth-5 search misses a 7-step plan.
- Proposition 2: without fresh attempts and rollback, the best of the 35 rules equals the best plan in every instance, with falling or arbitrary rates.

**2. The model at R5's fitted rates** (`eval/plan_fitted.txt`; each fold's rates × the 31 cost points of E2 and E5 × G ∈ {0, 25, 50}; every task with a user).

| Set | Settings | POMDP = best plan (within 0.01) | Largest POMDP minus best plan | POMDP acts after a pass |
|---|---|---|---|---|
| HumanEvalComm | 465 | 99% | +0.06 | 1% |
| LCB | 465 | 91% | +1.47 | 10% |

- On LCB the planner beats every plan only at C_ver 70 to 90 with C_gen = 1. There it repairs or gives up after a pass.
- On R5's tape those cells are bounds, because the POMDP goes off the tape.

**3. R5's tape: POMDP minus the cross-fitted best of the 405 plans without rollback** (`eval/grid_plans_<set>.txt`, `eval/grid_e2_plans_<set>.txt`; 95% intervals over problems, per cell and simultaneous per G).

| Set | Cells scored (bounded) | Above 0 | Below 0 | Range of point estimates |
|---|---|---|---|---|
| HumanEvalComm, E5 | 81 (3) | 0 | 0 | −1.0 to +0.5 |
| HumanEvalComm, paper columns | 9 | 0 | 0 | −0.8 to +0.2 |
| LCB, E5 | 70 (14) | 0 | 0 | −0.2 to 0.0 |
| LCB, paper columns | 9 | 0 | 0 | 0.0 |

- The prediction holds. At C_gen = 1 on HumanEvalComm, the gap of +1.1 to +2.1 with 35 rules becomes +0.3 [−0.4, 1.1].
- The plans chosen there are the two kinds the 35 rules lack (fold choices at C_ver 5, G = 50):
  - test, ask, repair, test, repair, test, fresh attempt, submit untested;
  - test, repair, test, ask, repair, test, repair, submit untested.
- At R5's costs, G = 25, every fold picks "test, ask, repair, test, give up on a failure" (−0.4 [−1.3, 0.5]).

## Reading

- In E1's model the POMDP is, in effect, choosing among about 1,600 fixed plans. At our fitted rates and costs it picks the best one in 91 to 99% of settings.
- On R5's tape, a plan chosen by cross-fitting does as well in every cell.
- The 35-rule tie was not luck. It follows from the model: the only thing the agent observes before its first pass is a run of failures, so it has nothing to condition on.
- The model leaves a planner two ways to beat fixed plans:
  1. acting after a pass;
  2. observations that differ between failures, such as richer test feedback (error type, number of failing tests, unchanged code).

  The first is worth up to 1.5 points in our fitted model and cannot be scored on the tape. The second is the one a reviewer suggested. In E1 the only such observation, an unchanged repair, was worth about nothing (A27).

## Checks

- **Exact values against simulation.** The POMDP at R5's HumanEvalComm fold-0 rates, G = 25: 19.067 exact against 18.934 ± 0.431 from 40,000 simulated episodes. Plans agree with simulation at G = 0, 25 and 50 (`repro/tests/test_plan_family.py` checks one).
- **Plans against rules.** The plan "test, repair" × 3 has exactly the value of R5's `fixed_retry` (to 1e-9).
- **On the tape, the 405-plan grid gives back the 23-rule grid's numbers where they share members.** For example, R5's costs at G = 0 give 0.2 [−0.0, 0.5] in both.
- **Tests:** 6 in `repro/tests/test_plan_family.py`:
  - the counts and distinct names;
  - no dominated ending;
  - skipping a test of code already tested (tape only);
  - plan equals rule;
  - exact equals simulation;
  - the POMDP equals the best plan at R5's rates.

## Caveats

- Post hoc: the propositions were written after the 35-rule result, and the plan family was built to test them.
- The propositions are about E1's model. They do not say real repair has this structure. On R5's tape the planner and the plans are both scored on real outcomes, but the planner plans with the model.
- The 405 plans are many members to choose from. Cross-fitting keeps the choice out of sample, but with 157 and 265 problems the chosen plan varies by fold.
- In the tape grids, plans with calls the tape lacks are bounded and never chosen. In the cells that matter they were not needed: the chosen plans are scored.
- The references in `proposition.md` are from memory and must be checked before citing.

## Files

| Path | What |
|---|---|
| `proposition.md` | the three propositions and their proofs |
| `eval/plan_check.txt/.json` | random instances: POMDP, POMDP made to submit at every pass, best plan, best of the 35 rules |
| `eval/plan_fitted.txt/.json` | R5's fitted rates at every cost point: POMDP against the best plan |
| `eval/grid_plans_<set>.*`, `eval/grid_e2_plans_<set>.*` | R5's tape: POMDP minus the cross-fitted best plan |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

# A18: E3b, repair success by attempt number, and how much of the drop is the problems (from R5)

| | |
|---|---|
| Date | 2026-12-05 |
| Owner | iris |
| Component | analysis |
| Status | pilot (input R5 is `pilot`; uncommitted code) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, entry "2026-12-05 21:49" |
| Code | `637f540` plus `repro/analysis/e3b_repair_rounds.py` and `repro/tests/test_e3b_repair_rounds.py` (`code.diff`) |

## What and why

E3b in `PROJECT_PLAN.md`: repair success by attempt number on E1's trajectories ("debugging decays"). Earlier evidence came from pilots on 39 to 68 LCB medium problems (A4, Q5 to Q7). R5 has the full sets: HumanEvalComm (157 problems, 899 tasks) and `lcb_user` (265 problems), 3 repeats each.

A fall with the attempt number has two explanations. The attempts could get worse. Or the problems that reach a later round could be harder, because round 1 failed on them. A planner that cannot tell problems apart sees both together, and that is what R5's round rates give it. Which one it is matters for how to model it.

What would count against "the problems": round k clearly below round 1 on the same problems.

## Setup

- Input: R5's exported rule episodes (`eval/episodes_*.jsonl.gz`), at G = 0. Rules do not depend on G, and the episodes are identical at all three prices (checked).
- Chains, each from one rule, counting calls whose input is wrong code:
  - repair: `fixed_retry`, the k-th repair, no answer in the prompt;
  - repair after asking: `always_ask` episodes that asked (it asks at the first failure, before any repair), the k-th repair with the answer;
  - fresh attempt: `fixed_resample`, the k-th fresh attempt.
- Success: the output is correct (visible and hidden tests, R5's grade). Rates are pooled over calls, as R5's fits count them; 95% intervals bootstrap over problems (B = 10,000).
- Selection control. For each round-k call on task t in repeat r, the baseline is the round-1 success of the same chain on task t in the other two repeats. Round k minus the baseline, over the same calls, is the drop holding the problem fixed. The fresh chain is the check. A fresh attempt is a new draw for the same problem, so compared with the first attempt in the other repeats, its difference should be near zero at every k.
- No new code: a rule tests every new code, so a repair followed by another repair, an ask or giving up returned code already tested (its input or an earlier version). On every such call the output's grade and visible result equal its parent's (checked: 1,499 on HumanEvalComm, 842 on LCB).

## Command

```bash
.venv/bin/python -m repro.analysis.e3b_repair_rounds --run repro/experiments/2026-12-05_R5_e1_full_32b \
    --out repro/experiments/2026-12-05_A18_e3b_repair_by_round/eval
```

## Results

`eval/e3b_humanevalcomm.txt`, `eval/e3b_lcb_user.txt` (and `_pre`, `_post`), plot `eval/repair_by_round.png`. Percent; n = calls.

**Success of the k-th call on wrong code:**

| Set | Chain | k = 1 | k = 2 | k = 3 |
|---|---|---|---|---|
| HumanEvalComm | repair | 18.0 [13.2, 23.7] (733) | 5.0 [2.9, 7.4] (545) | 2.9 [1.3, 4.7] (491) |
| | repair after asking | 37.9 [32.0, 44.2] (733) | 6.5 [3.7, 9.8] (385) | 2.6 [1.0, 4.6] (347) |
| | fresh attempt | 5.6 [3.8, 7.6] (733) | 5.0 [3.0, 7.5] (674) | 2.2 [1.1, 3.7] (622) |
| `lcb_user` | repair | 5.3 [2.9, 8.2] (394) | 2.6 [0.9, 4.6] (350) | 1.2 [0.3, 2.5] (328) |
| | repair after asking | 6.9 [4.2, 9.8] (394) | 3.1 [1.2, 5.4] (322) | 1.3 [0.3, 2.8] (298) |
| | fresh attempt | 4.6 [2.5, 6.9] (394) | 3.3 [1.6, 5.6] (359) | 3.6 [1.8, 5.9] (329) |

**Round k minus round 1 on the same tasks in the other repeats** (percentage points):

| Set | Chain | k = 2 | k = 3 |
|---|---|---|---|
| HumanEvalComm | repair | −0.8 [−3.2, +1.4] (4.5 vs 5.3) | −1.2 [−3.4, +0.7] (2.9 vs 4.1) |
| | repair after asking | **−17.6 [−24.3, −11.9]** (6.0 vs 23.7) | **−20.2 [−27.2, −14.3]** (2.6 vs 22.8) |
| | fresh attempt (check) | +1.1 [−0.6, +3.2] | −0.3 [−1.7, +1.1] |
| `lcb_user` | repair | +0.3 [−2.1, +2.7] (2.7 vs 2.4) | −1.1 [−3.1, +0.7] (1.3 vs 2.4) |
| | repair after asking | −1.9 [−5.0, +1.0] | −2.8 [−5.6, −0.2] |
| | fresh attempt (check) | −0.7 [−2.9, +1.5] | +0.9 [−0.8, +2.7] |

The fresh check at k = 1 is −0.8 [−2.5, +0.8] (HumanEvalComm) and −1.4 [−3.9, +1.0] (LCB). Between 3 and 16 round-k calls per cell have no other repeat with a round-1 call and are left out.

- **Plain repair: the fall is in the problems.** On the same problems, a second or third repair does about as well as a first one. On HumanEvalComm the 18% → 5% fall from round 1 to round 2 is matched by those problems' own round-1 rate of 5.3%. The intervals still allow a drop of about 3 points, which is large next to rates of 2 to 5%. So: no evidence that later plain repairs are worse attempts, without ruling out a moderate effect.
- **Repair after asking, HumanEvalComm: the fall is not the problems.** The same problems' first repair after asking succeeds 23.7% of the time in the other repeats; after a failed one, the next repair with the same answer succeeds 6.0%, about a plain repair's rate. This data cannot separate two readings:
  - the first repair uses up what the answer adds;
  - the answer is fixed within an episode, so a failed first repair picks out episodes whose answer did not help, while the other repeats got other answers.

  Either way, a second repair with the same answer is worth about as much as a plain repair. This is the 0.06 `ask_later` rate in R5's fits, and it matches A13 (ask after a failed repair beats asking at once).
- **LCB:** every rate is low (at most 7%), and the drops on the same problems are small. The −2.8 at k = 3 after asking is one of many comparisons, so not read on its own.
- **No new code grows with the round.** Of the third repairs, 50.5% [44.8, 56.2] (HumanEvalComm) and 42.1% [35.1, 49.1] (LCB) return code already tested, against 19.4% and 17.5% of first repairs. Repeating the same prompt rarely helps: a plain repair of the same code again succeeds 2.8% (round 2, n = 142) and 2.1% (round 3, n = 239) on HumanEvalComm. On HumanEvalComm, 32.3% of first fresh attempts also reproduce code already tested.
- **Fresh attempts** do much worse than repair on HumanEvalComm (5.6% vs 18.0% at k = 1), and about as well on LCB (4.6% vs 5.3%).
- **Breakage.** The probe's repair of correct code that passed keeps it correct 95.8% [93.7, 97.5] of the time on HumanEvalComm (n = 543) and 86.6% [81.0, 91.5] on LCB (n = 292). No correct code failed its visible tests in any chain, so repairs of correct code happen only when a planner repairs passing code.
- **A wrong output passes the visible tests** most often right after asking: 15.4% (HumanEvalComm) and 12.3% (LCB) of wrong first repairs after asking, against 9.3% and 6.2% for plain repairs. It falls in later rounds.

## Reading

- For plain repair, "debugging decays" on these sets is mostly about which problems are left: a failed repair tells you that you are on a problem repair rarely fixes. R5's round-indexed rates are still right for a planner that cannot tell problems apart. In R5, dropping them costs 3.1 [1.8, 4.5] utility at G = 25 on HumanEvalComm. The same fall could also be modelled as belief about a hidden "repairable" type, updated by each failed repair, with one rate per type (the two-type world of A11). That model is not fitted or tested here.
- For asking on HumanEvalComm, the help is concentrated in the first repair after the answer. A policy should expect little from further repairs with the same answer.
- E3c ("if success decays, give the POMDP attempt-dependent rates") is done in R5: `pomdp` uses rates by round and since the ask, and `pomdp_constant` is the comparison.

## Checks

- Round-1 rates match R5's fold fits, which count first tries at distinct code only. HumanEvalComm plain 18.0% against the folds' `plain_1` of 0.18, and repair after asking 37.9% against `ask_first` 0.354. The latter differs by method: the fits pool `fixed_escalation`'s repairs after its later ask.
- Fresh-attempt check: every difference has an interval that includes 0 (six cells over two sets).
- The no-new-code rule is consistent with the grades (Setup).
- LCB post-release, plain repair: 4.1%, 2.3%, 1.2% for k = 1, 2, 3 (`eval/e3b_lcb_user_post.txt`), against A4's 4.3%, 1.1%, 0.6% on 39 post-release medium problems with other prompts. Same level.
- `pytest repro/tests/test_e3b_repair_rounds.py`: 4 pass.

## Caveats

- One chain per rule: plain repairs from `fixed_retry`, repairs after asking from `always_ask`. `fixed_escalation`'s repairs share the tape, but are not added.
- The baseline is matched by task (a HumanEvalComm problem has several damaged variants), with at most two other repeats per task, so it is noisy per task but unbiased.
- The simulated user is the same model (Q9's design); a real user could make later repairs after asking more useful.
- R5 is `pilot` until audited; these numbers inherit that.
- Many cells and strata are reported; single intervals that just exclude 0 are weak evidence.

## Files

| Path | What |
|---|---|
| `config.json` | setup |
| `code.diff` | the analysis script and its test (uncommitted when run) |
| `eval/e3b_<set>.txt`, `.json` | all tables, per set, and LCB by release (`_pre`, `_post`) |
| `eval/repair_by_round.png` | success by attempt number with intervals, and the same-problem round-1 baseline |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

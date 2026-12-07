# A22: E2, joint table of E1's policies, the paper's heuristics and its Bayesian controllers (from R5, no model calls)

| | |
|---|---|
| Date | 2026-12-06 |
| Owner | iris |
| Component | analysis |
| Status | pilot (input R5 is `pilot`; uncommitted code) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, entry "2026-12-06 21:18" |
| Code | `7cca20e` plus `repro/analysis/cost_replay.py`, `repro/analysis/cost_tables.py`, a give-up value in `repro/analysis/bayes_controllers.py` (default 0, unchanged results), `repro/tests/test_cost_replay.py` (`code.diff`; it also holds another session's uncommitted `repro/rl/train_ppo.py`, unused here) |

## What and why

E2 as redefined on 12-05 (21:50): one table with the paper's heuristics, its Bayesian controllers (greedy and the 3-step DP), E1's rules and Tara's planners, on E1's task sets, at the same costs, with intervals over problems. The old definition (26 post-release LCB problems, F1's candidates) predates E1. Here every method runs on R5's draws, so they share first attempts.

What would count against the method: R5's planner episodes not reproduced when replayed at R5's costs.

## Setup

- **Data:** R5, HumanEvalComm (157 problems, 899 tasks) and `lcb_user` (265 problems; 103 post-release are also reported alone), 3 repeats. No new model calls: R5's tape (every model call and visible-test result, `fr-results` volume) was copied to `repro/data/e1/r5_tape/` (gitignored).
- **Costs, paper units (R 100):** three columns from `INTEGRATION.md` section 3. Tara's ×5 (C_ver 50, test 2, call 4.5, rollback 2.75) is R5's. Paper fast is C_ver 5, test 1, call 10, rollback 0. Paper slow is C_ver 90, test 2, call 10, rollback 0. The ask is 6.5 plus one call in all three, and the syntax check costs 1. Give-up is worth −G, with G = 0, 25, 50 (the paper's G is 0).
- **Methods** (`repro/analysis/cost_replay.py`):
  - **E1 rules:** R5's episodes, rescored. Their actions do not depend on costs. Added: `give_up_now` (−G), so that doing nothing is a fixed rule. Without it, at paper slow and G = 0 the planners "beat" every rule by 6.5 to 10.7 just by quitting (A1 saw the same).
  - **Tara's POMDP and one-step VoI:** replanned with each column's costs and the fold's rates, and walked through the tape. In this table they never leave it.
  - **Paper heuristics and Bayesian controllers** (ported in A1): each task's 3 first attempts, one per repeat, form the paper's 3-candidate pool. The pool is rotated so the episode starts from its own first attempt, and "generate" takes the next one at the call price. The critics are syntax (the code parses) and the visible tests. The Bayesian controllers' prior and likelihoods are fitted on the other folds' first attempts, and they plan with give-up worth −G.
  - **The paper's methods have no repair, rollback or ask.** `always_verify_retry` and `best_of_3` verify more than once, which needs a verifier that reveals correctness. E1 has none (submit is final), so they are marked `*` and kept out of the comparator.
- **Comparator:** the best fixed rule (E1's rules, `give_up_now` and the paper's heuristics that verify once), chosen per fold on the other folds, as in R5.
- **Statistics:** label strict (visible and hidden tests), as in R5; the paper used hidden only. A problem's value is the mean over its episodes. 95% bootstrap over problems, B = 10,000, paired on the same episodes.

## Command

```bash
for d in hec lcb_user; do .venv/bin/python -m repro.analysis.cost_replay --dataset $d --grid e2 \
    --out repro/experiments/2026-12-06_A22_e2_joint_table/eval; done
.venv/bin/python -m repro.analysis.cost_tables e2 --replay repro/experiments/2026-12-06_A22_e2_joint_table/eval/replay_{hec,lcb_user}_e2.json.gz \
    --out repro/experiments/2026-12-06_A22_e2_joint_table/eval
```

## Results

`eval/e2.txt` (every method, column and G; utility, correct-and-submitted, minus POMDP), `eval/e2.json`.

**POMDP minus the best fixed rule** (utility):

| Column | G | HumanEvalComm | `lcb_user` | LCB post-release |
|---|---|---|---|---|
| Tara (R5) | 0 | 0.0 (test once) | 0.0 | 0.0 |
| | 25 | **+1.7 [0.9, 2.5]** | 0.0 | 0.0 |
| | 50 | +0.8 [−0.1, 1.7] | 0.0 | 0.0 |
| Paper fast | 0 | **+2.4 [1.3, 3.6]** | 0.0 | 0.0 |
| | 25 | **+2.9 [1.1, 4.7]** | 0.0 | 0.0 |
| | 50 | +1.5 [−0.5, 3.6] | 0.0 | 0.0 |
| Paper slow | 0 | 0.0 (give up) | 0.0 | 0.0 |
| | 25 | 0.0 | 0.0 | +0.4 [−3.8, +4.3] |
| | 50 | 0.0 | 0.0 | 0.0 |

**The paper's Bayesian controllers minus the POMDP**, Tara's column, HumanEvalComm G = 25: greedy −6.2 [−7.8, −4.7], DP h=3 −6.7 [−8.2, −5.2]. Over all 27 settings (3 columns × 3 G × 3 sets), neither is above the POMDP, and both are at or below the best fixed rule at every setting except paper fast on HumanEvalComm at G = 25 (greedy +1.4 over it; −1.5 [−3.6, +0.5] against the POMDP). The DP is below the best fixed rule by 1.1 to 17.0 at every setting where they differ.

- **The POMDP is never below the best fixed rule.** It beats it on HumanEvalComm at three of nine settings, by 1.7 to 2.9, and ties elsewhere. On LCB it matches the best rule at every setting: it takes no recovery action there, as in R5.
- **Paper fast:** checking is cheap (C_ver 5), so submitting untested comes close to the best rule. The POMDP gains on HumanEvalComm by asking and repairing (correct and submitted 71.6% against 60.7% for submitting untested).
- **Paper slow:** submitting costs 90 of the 100 reward. At G = 0 every planner, the Bayesian controllers included, gives up at once, which is `give_up_now`. At G = 25 and 50 the best is to test once and submit on a pass, and the POMDP does exactly that.
- **The paper's controllers lose because they lack E1's actions,** not because they plan badly. Their only recovery is a new draw. On HumanEvalComm a fresh attempt fixes about 6% of failures against 18% for a repair and 38% for a repair after asking (A18). On LCB every recovery is near 5%. They also pay the syntax check and use the visible tests as a likelihood rather than a gate.
- **The paper's own baselines with two or more verifications** (`*`) are far below everything else at Tara's and the slow column. At paper fast they come closer but stay below the POMDP: `always_verify_retry` −9.1 [−11.3, −6.9] on HumanEvalComm, G = 0.
- **One-step VoI** equals the POMDP at most settings. It is below by 2.2 at Tara's column, G = 25 (−2.2 [−3.8, −0.6]; R5's figure).

## Checks

- At Tara's column, the replay reproduces R5's planner episodes exactly: actions and utility, 16,182 on HumanEvalComm and 4,770 on LCB (two planners × three G × every task and repeat), with 0 mismatched (`eval/replay_*_e2.json.gz`, `r5_check`). Rules match R5's summary (e.g. HumanEvalComm G = 0: `test_only` 22.5, `fixed_retry` 20.2).
- The primary numbers at Tara's column equal R5's (+1.7 [0.9, 2.5] and +0.8 [−0.1, 1.7] at G = 25 and 50). The intervals differ by at most 0.1 from R5's because of a different random stream.
- `repro/tests/test_cost_replay.py`: scoring matches R5's utility; oracle methods pay every verification; the gate takes the next candidate and gives up after three; the comparator is chosen on the other folds; the read-only tape refuses missing calls. `test_bayes_controllers.py` still passes, since the give-up value defaults to 0.

## Caveats

- The paper's methods use other repeats' first attempts as new candidates, which is the paper's own LCB replay convention. A fresh attempt in E1 is a separate draw of the same prompt, and A18 found the two at the same rate.
- The paper used the hidden-only label and its own split and costs. These are not its Table 7 numbers. A1 has the faithful port on F1.
- R5 is `pilot` until audited, and Tara has not yet confirmed the planner changes R5 relies on. Many settings are reported, so single borderline intervals are weak evidence.

## Files

| Path | What |
|---|---|
| `eval/e2.txt`, `eval/e2.json` | the joint table |
| `eval/replay_<set>_e2.json.gz` | per-problem sums for every method, column and G; the R5 check |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

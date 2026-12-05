# A13: Offline replay on HumanEvalComm with 3 calls and one ask (Q9 + Q10)

| | |
|---|---|
| Date | 2026-12-05 |
| Owner | iris |
| Component | analysis |
| Status | pilot (uncommitted code; rerun as final after commit) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, entry "2026-12-05 00:33" |
| Code | `1043989` plus the untracked files in `code.diff` |

## What and why

A8 replayed one model call after a visible failure, so it could not ask when to ask. Q10
recorded every one-ask path with up to 3 repairs on the same 537 failed attempts. Q10 found
that the answer helps the repair right after it about equally whenever the ask comes, and the
repairs after that fall back near the plain rate. Her model instead gives every repair after an
ask the same rate. That predicts asking at once beats asking after a failed repair; measured,
it does not (Q10 `results.md`).

What this checks, on recorded outputs with rates fitted on other problems:
- whether the policies' order (ask at once vs. after a failed repair) holds once costs and give-up are in;
- when each planner asks: her constant rates, and rates by round and by repairs since the ask;
- whether the planner gains over the fixed policies.

A failure would be the round-indexed planner asking at once where asking later wins, or still
asking where asking loses.

## Setup

- Recording: Q9's 1,686 first attempts on damaged descriptions (118 problems). Each of the 537 visible failures has Q9's round-1 nodes (N1, Q1, C1) and Q10's later ones.
- Paths:
  - plain: F → N1 → N2 → N3;
  - ask at F: Q1 → Q2 → Q3 (ceiling C1 → C2 → C3);
  - ask after one repair: NQ2 → NQ3 (NC2 → NC3);
  - ask after two: NNQ3 (NNC3).
- The agent follows the node a request reaches; the answer stays in every later repair, as in her runner.
- Off-chain: any request the recording cannot answer returns the code unchanged at full cost. That covers repairing code that passed its visible tests, a repair after a rollback, a 4th repair, and a repair that revisits an earlier version.
- `upper`: an episode with an off-chain request is also scored as if it had been submitted correct right after that call, with no further cost. This bounds what the episode could have scored. "Conservative" differences subtract the other policy's `upper`.
- Budget: 8 actions and 3 model calls. One ask; its price is C_human plus one model call, with C_human swept at 0, 6.5, 20 and 50 paper units. Cost columns and tie-breaking as in A8.
- Policies:
  - `fixed_retry`;
  - `always_ask` (ask at the first failure, then retry);
  - `fixed_escalation` (her policy: repair once, ask if it failed, repair again);
  - `pomdp` and `pomdp_ask`: her planner with her constant rates (A8's fit: repair from N1, ask from Q1 or C1);
  - `pomdp_rounds` and `pomdp_ask_rounds`: the same planner with rates by round and by repairs since the ask (`repro/adapters/ask_rates.py`):
    - plain N1, N2, N3;
    - first repair after the ask, pooled over Q1, NQ2 and NNQ3;
    - later repairs after the ask, pooled over Q2, Q3 and NQ3.
  - Baselines: submit untested, test once.
- 5 folds over problems (A8's folds), Beta(1,1) smoothing, each rate over attempts whose parent failed its visible tests.
- 95% CIs by bootstrap over problems (B = 1000, seed 42). The intact descriptions are the placebo (20 visible failures).
- Groups:
  - "all attempts";
  - "first attempt failed its visible tests" (86 problems): the attempts where the policies differ in what they do after a failure.

## Command

Run from the repository root (CPU only, about 100 s):

```bash
.venv/bin/python -m repro.analysis.replay_hec_rounds --out repro/experiments/2026-12-05_A13_hec_rounds_replay/eval
```

## Results

Numbers come from `eval/replay_rounds_{damaged,original}_{ask_q,ask}.txt`, damaged descriptions, all 118 problems unless noted; utility in paper units.

Fold-fitted rates, realistic user:
- plain repair 0.16–0.19, then 0.04–0.07, then 0.02–0.03;
- first repair after the ask 0.31–0.35, later repairs after it 0.045–0.061;
- her constant rates: repair 0.16–0.19, ask 0.33–0.37.

Whole description, pooled over all problems: first repair after the ask 0.64, later 0.08.

**With the realistic user, asking after one failed repair beats asking at once, in every column and at every human cost.** Fixed policies, so this holds without the planner's rates. Off-chain requests are 0.3% (`fixed_escalation`) and 2.2% (`always_ask`) of episodes, and the conservative differences are within 0.3 points of the plain ones.

| C_human | fast: always ask − ask after one failed repair | her column: same |
|---|---|---|
| 0 | −1.27 [−2.99, +0.39] | −1.14 [−2.74, +0.41] |
| 6.5 | −1.79 [−3.55, −0.12] | −1.66 [−3.31, −0.13] |
| 20 | −2.88 [−4.76, −1.06] | −2.75 [−4.49, −1.11] |
| 50 | −5.29 [−7.51, −3.18] | −5.16 [−7.20, −3.18] |

- Asking after a failed repair is at least as accurate (69.6% vs 68.3% correct) and asks less (0.24 vs 0.32 asks per attempt). The plain repair already fixes the attempts it can, and the ask still helps the next one.
- Among attempts that failed their visible tests (fast): −7.71 [−13.37, −2.33] at C_human 0 and −10.04 [−15.86, −4.49] at 6.5.
- **With the whole description it reverses.** Asking at once wins: +2.01 [+0.99, +3.04] at C_human 0 and +1.48 [+0.45, +2.53] at 6.5 in fast, +1.15 [+0.19, +2.13] at 6.5 in her column. It is a tie at 20 and loses at 50. A ceiling answer fixes 64–67%, so a plain repair first only costs.

**When the planners ask.** Shares are of failed first attempts; 75.8% is every attempt whose first repair also failed.
- Realistic user, C_human 6.5:
  - her constant-rate planner asks at the first failure on every failed attempt, in fast and in her column;
  - the round-indexed planner never asks at once: fast 75.8% after one failed repair; her column 81.0% after one and 13.6% after two.
  - At C_human 0 in fast it asks at once 17.5% and after one 63.5%.
- At C_human 20 her planner stops asking in fast, and in her column asks after one failed repair (60.1%), as the round-indexed one does (63.9%).
- With the whole description both ask at once in fast at C_human ≤ 20.

**Planner against planner: not resolved.** Her constant-rate planner also repairs code that passed its visible tests, which Q9 and Q10 never recorded. The constant rate makes a second repair of low-confidence passing code look worth it. So her planners' episodes are off-chain:
- `pomdp` 9.0%, `pomdp_ask@6.5` 16.8% (fast);
- 12.9% and 19.1% in her column;
- 35–64% of failed first attempts.

| fast, realistic user | plain difference | against her upper bound |
|---|---|---|
| round-indexed − hers, with ask, C_human 6.5 | +3.93 [+2.27, +5.68] | −1.05 [−3.26, +1.22] |
| round-indexed − hers, with ask, C_human 0 | +2.95 [+1.30, +4.60] | −2.02 [−4.27, +0.13] |
| round-indexed − hers, no ask | +3.81 [+2.58, +5.08] | −0.66 [−2.31, +0.97] |

In her column the conservative differences are negative (−4.9 to −4.3). The round-indexed planner is off-chain in 8.1% there (it repairs passing code too, at her verify cost of 50).
So the replay shows the planners decide differently, and the round-indexed one picks the better fixed policy. Whether it scores higher than her planner depends on outcomes the recording does not have.

**Round-indexed planner against the fixed policies.**
- It matches "ask after one failed repair": +0.67 [+0.16, +1.20] in fast at C_human 6.5, −1.06 [−1.65, −0.49] in her column (8.1% off-chain). Its value is mostly choosing that policy.
- It stops asking where asking loses: at C_human 50 it is +10.80 [+7.66, +14.64] over "ask after one failed repair" in fast.

**What asking is worth to the round-indexed planner** (its own episodes on-chain in fast):
- realistic user: +1.59 [−0.16, +3.50] at C_human 0, +0.46 [−1.27, +2.20] at 6.5, no asks at 20 or 50;
- whole description: +11.63 [+8.41, +15.21], +9.53 [+6.43, +12.94], +5.15 [+2.28, +8.21] at 20, no asks at 50.

These are A8's thresholds. Without an ask, and after the whole description, the round-indexed planner never makes a second plain repair (5.6% is below break-even in fast). So `pomdp_rounds` (52.75) and the ceiling rows equal A8's one-call numbers to the hundredth. With 3 calls and the measured rates, asking stops paying at the same human costs; only the realistic user's timing changes.

**Slow column:** every planner gives up on every attempt, as in A8, so there is nothing to compare.

**Placebo (intact descriptions):** neither planner asks (0.00 differences); always ask − ask after one failed repair −0.78 [−2.93, +0.95] in fast.

## Checks

- Recording: 537 of 537 failed attempts have nodes. No node is missing below a node that failed its visible tests (`missing_children_of_visible_failures` 0). Node counts match Q10 (N2 407, NQ2 407, NNQ3 373, Q2 295).
- Pooled rates match Q10's per-node rates:
  - N1 17.8%, N2 5.6%, N3 2.4% (smoothed; Q10 17.7 / 5.4 / 2.1);
  - first after ask 33.4% (Q1 35.4, NQ2 30.7, NNQ3 33.5).
- Her planners' rates and folds are A8's; with one call A8's results stand (`repro/experiments/2026-12-04_A8_hec_replay`).
- `repro/tests/test_ask_rates.py`, 16 tests:
  - with constant rates the adapter decides exactly as her controller (`pomdp`, `one_step_voi`, `fixed_escalation`; 3 prior sets, every history with up to 3 repairs and an ask anywhere, with and without tie-breaking);
  - rates are picked by round and by repairs since the ask;
  - the belief value of a fixed ask-after-k plan equals a Monte Carlo of the same model (k = 0, 1), and the planner values the state at least as high;
  - the agent follows Q10's tree, including both users and off-chain cases;
  - the pooled fits on a hand-built recording are correct;
  - the upper bound is exact on a hand-built off-chain episode;
  - a 2-fold replay runs on a toy recording.

## Caveats

- Off-chain: the planner comparison is open (above). Settling it needs repairs of visibly-passing code recorded (Q9 and Q10 stop at a visible pass), or a planner that never repairs passing code.
- The simulated user is the same 32B model; the ceiling hands over the whole original description. Neither is a person.
- Train split only (118 problems); HumanEvalComm is built on HumanEval, so contamination is likely. The placebo is the control.
- Pooling the first repair after the ask across rounds assumes its rate does not depend on when the ask comes (measured 35.4%, 30.7%, 33.5%; the CIs overlap). The later-after-ask pool mixes rounds 2 and 3.
- Her planner looks at most 5 actions ahead (`min(remaining, 5)`) in both versions; budget 8 here vs 7 in A8.
- About 30 policy-by-cost rows per column per user, so a single CI just excluding 0 is weak evidence. The table above is consistent in sign across all 8 cells of the two columns that can ask.

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `code.diff` | untracked code at run time, against `1043989` |
| `eval/replay_rounds_{damaged,original}_{ask_q,ask}.txt` | tables per column and group, ask timing, paired and conservative differences |
| `eval/replay_rounds_{damaged,original}_{ask_q,ask}.json` | same plus fitted rates per fold, checks, off-chain reasons |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

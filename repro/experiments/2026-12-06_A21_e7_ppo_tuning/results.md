# A21: E7 PPO tuning on a training-fold model (exploratory; superseded by A24)

| | |
|---|---|
| Date | 2026-12-06 |
| Owner | iris |
| Component | analysis |
| Status | exploratory (not a selection; see A24 for the pre-stated protocol) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, entry "2026-12-06 21:26" |
| Code | `907b58b` plus uncommitted changes in `code.diff` (PPO flags in `repro/rl/train_ppo.py`) |

## What and why

Diagnosis of A19's failure on A7's `lcb_pre` fold-0 model (`fast`, belief, by-round rates,
RESAMPLE on), before a protocol existed. Settings were tried while looking at PPO − POMDP, so
nothing here is a selection; A24 repeats the tuning on E1's model with selection by PPO's own
return.

## Results

- Diagnosis (in-model, 20,000 episodes, `logs/`): with random actions after a first test, an
  episode is worth 0.136 against 0.569 for submitting untested; default PPO, after a failed test,
  gives up 60 to 80% of the time and values the state at about 0, where the POMDP repairs. So it
  learns "test, give up on a failure" (0.576) at best, too little above submitting to keep
  testing. sb3's default discount 0.99 also shrinks the POMDP's advantage over "submit untested"
  from 0.038 to 0.029 (E1's objective is undiscounted).
- 200k steps, seed 0 (`grid/`): discount 1.0; entropy 0.01 (discount 0.99); discount 1.0 with
  entropy 0.01, 0.05, or 0.01 with rollouts of 4,096 and batches of 512: all learn "submit
  untested" (56.91 vs the POMDP's 60.73).
- 1M steps, discount 1.0, entropy 0.05, seed 0: PPO 60.726, the POMDP's policy. A seed check on
  this model was not run (the command was aborted); A24 does the check on E1's model.

## Files

| Path | What |
|---|---|
| `grid/<setting>/` | `model.zip`, `run.json` per setting |
| `logs/` | stdout per setting |

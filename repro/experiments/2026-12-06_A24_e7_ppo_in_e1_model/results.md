# A24: E7, PPO in E1's fitted model, selected by its own return

| | |
|---|---|
| Date | 2026-12-06 |
| Owner | iris |
| Component | analysis |
| Status | pilot (one setting: HumanEvalComm, fold 0, G = 25, belief; in-model only) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, entry "2026-12-06 21:26" |
| Code | `7cca20e` plus uncommitted changes in `code.diff` (`repro/rl/e1_env.py`, `repro/rl/train_e1_ppo.py`) |

## What and why

E7 redefined on E1 (12-05 21:50): PPO trained in the model E1's POMDP plans in, with one fold's
fitted rates from R5, and compared with E1's policies in that model. The protocol was written in
`train_e1_ppo.py` before any run:

- discount 1.0 (E1's utility is undiscounted over at most 7 actions);
- grid: entropy bonus {0, 0.01, 0.05} × steps {200k, 1M} (checkpoints of one run) × seeds {0, 1, 2};
  other hyperparameters sb3-contrib defaults;
- **selection by PPO's own mean utility over seeds**, in the training fold's model, on episodes
  10⁶ + i; E1's planners were not run until the selection was printed;
- comparison on new episodes (2 × 10⁶ + i), the same draws for every policy.

The environment (`repro/rl/e1_env.py`) is E1's model: hidden (first version correct, current
version correct); rates by repair round, after the ask, for repairs of passing code, for fresh
attempts, and false-pass rates by kind of code; her costs and give-up at −G; legal actions and
the belief from `AllActionsController` itself. A user is present on every task (as in R5: every
HumanEvalComm and `lcb_user` task asks under `always_ask`).

## Setup

`R5 fit_hec/fold_0.json` (rates from folds 1 to 4's rule-phase calls), G = 25, human cost 1.3,
observation `belief` (planner's belief plus counters and test results). MaskablePPO, 8
environments, CPU, 2 torch threads per run, 9 runs in parallel on an Apple M5 Pro (18 cores).
20,000 episodes per evaluation.

## Command

```bash
D=repro/experiments/2026-12-06_A24_e7_ppo_in_e1_model/hec_fold0_g25_belief
FIT=repro/experiments/2026-12-05_R5_e1_full_32b/fit_hec/fold_0.json
for e in 0.0 0.01 0.05; do for s in 0 1 2; do
  .venv/bin/python -m repro.rl.train_e1_ppo --fit $FIT --give-up 25 --observation belief --ent-coefs $e \
      --seeds $s --steps 200000 1000000 --train-only --out $D/parts/ent${e}_seed$s &
done; done; wait
.venv/bin/python -m repro.rl.train_e1_ppo --fit $FIT --give-up 25 --observation belief \
    --rows-from $D/parts/*/grid.json --out $D
```

## Results

**Selection** (`hec_fold0_g25_belief/grid.json`), mean PPO utility over 3 seeds, paper units:

| Entropy | 200k steps | 1M steps |
|---|---|---|
| 0 | 16.42 | 18.06 (17.87, 17.87, 18.44) |
| 0.01 | 16.42 | 17.87 (17.87, 17.87, 17.87) |
| **0.05** | 16.42 | **18.49** (18.44, 17.87, 19.15) |

Every run at 200k learns `test_only`. Selected: entropy 0.05, 1M steps.

**Comparison** (`hec_fold0_g25_belief/run.json`), new episodes, paired differences with the POMDP:

| Policy | Utility | Correct | Gave up | Calls | Asks | − POMDP |
|---|---|---|---|---|---|---|
| PPO seed 0 | 18.44 | 71.1% | 15.2% | 0.26 | 0.26 | −0.84 [−1.14, −0.53] |
| PPO seed 1 | 17.76 | 66.6% | 19.4% | 0.26 | 0.00 | −1.51 [−1.74, −1.28] |
| PPO seed 2 | 19.27 | 73.5% | 11.5% | 0.45 | 0.19 | 0.00 (same actions) |
| POMDP | 19.27 | 73.5% | 11.5% | 0.45 | 0.19 | |
| best rule (`fixed_escalation`) | 16.53 | 74.1% | 0.0% | 0.57 | 0.19 | −2.75 [−2.90, −2.60] |
| `test_only`, `one_step_voi` | 16.48 | 62.1% | 25.6% | 0 | 0 | −2.79 [−3.10, −2.49] |
| `fixed_retry` | 16.27 | 68.6% | 14.8% | 0.62 | 0 | −3.00 |

- Mean of the three selected PPO models: 18.49, 0.78 below the POMDP; every one is above every
  fixed rule (by 1.2 to 2.7). One seed finds the POMDP's policy exactly; the other two stop
  part way (seed 1 repairs once and never asks; seed 0 asks but repairs less after a fail).
- Compute: the grid used 3,024 CPU-seconds of training (9 runs × about 336 s, run 9 at a time);
  one run to 1M steps is 3 to 6 minutes depending on load. E1's POMDP played the 20,000
  comparison episodes in 2.0 s (one controller per user/no-user, so its search cache is shared;
  cold-cache cost per episode was about 1.3 ms in A19).

## Model-free PPO on R5's real episodes (12-06, HumanEvalComm, G = 25, 5 held-out folds)

`repro/rl/tape_env.py` replays R5's recorded paths: each (task, repeat) is a tree of the recorded
action sequences of all 12 policies at all G; PPO may take only actions some recorded episode took
from its node, sees counters and visible results (no belief, no fitted rate), and gets E1's
utility from the hidden grade. Same grid and selection as above, on the four training folds'
trees (`repro/rl/train_tape_ppo.py`); 45 runs, about 25 minutes on the laptop's CPU. Pooled over
the 2,697 held-out (task, repeat), intervals clustered by problem (`logs/tape_hec_g25_pooled.log`):

| | Utility | − POMDP | − rule chosen on training folds |
|---|---|---|---|
| POMDP (recorded) | 17.98 | | +1.77 [+0.90, +2.63] |
| PPO, mean of 3 seeds | 17.21 | −0.78 [−1.55, −0.00] | +0.99 [−0.08, +2.06] |
| PPO seeds 0 / 1 / 2 | 17.25 / 17.32 / 17.05 | −0.73 / −0.66 / −0.93 | +1.03 / +1.10 / +0.83 |
| rule chosen on training folds | 16.22 | −1.77 | |

- Trained on real outcomes, PPO does not beat the POMDP on held-out problems: it scores the same
  as the POMDP on 87 to 94% of episodes and loses a little on the rest. It beats the rule chosen
  on the training folds by about 1 point (interval touching 0); the POMDP beats that rule by 1.8
  (R5's primary result, reproduced from the replay).
- Selected per fold: entropy 0.05 / 0.01 / 0.01 / 0.01 / 0 at 1M steps; seeds often reach the
  same policy (the observation has few distinct states).
- Not measured: how often PPO would want an action no policy took. Masked training never scores
  off-tape actions, so asking the unmasked policy is meaningless (it gave 87 to 100%).
- First attempt (discarded): a bug charged earlier actions' costs again at the end of an episode;
  fixed, with `repro/tests/test_tape_env.py` replaying all 99,789 recorded episodes to their
  exported utility.

## Checks

- `repro/tests/test_e1_env.py` (8 pass): legal actions equal the controller's along random paths;
  the planner's belief is calibrated in the environment at submission (HumanEvalComm and
  `lcb_user`); per-episode utility equals `all_actions.utility`; `test_only` matches its closed
  form; the POMDP is at least as good as every rule in its model; observation fits its space.
- **The POMDP is the exact optimum of this model** (12-06 21:40): with its search depth raised from
  min(remaining, 5) to the whole remaining budget, it takes the same action in every one of 20,000
  comparison episodes (HumanEvalComm G = 25: 19.275; G = 50: 16.789; `lcb_user` G = 25: −4.625; fold 0).
  The environment is its model and its search is exact expectimax over beliefs, so PPO trained here
  can at best tie it; the in-model comparison measures how close PPO gets, not who wins.
- The environment reproduces R5's pattern in-model: on fold 0, the POMDP is `test_only` at G = 0
  and on `lcb_user`, and clearly above every rule at G = 25.

## Caveats

- **In-model only.** PPO and the POMDP are scored in the model they trained or plan in, where the
  POMDP is near-optimal by construction. E7's result is the held-out comparison (R5's tape or a
  live run), not done.
- One setting of 30 (2 sets × 5 folds × 3 G), one observation mode.
- Seed variance is large at 1M steps: the three selected seeds span 1.5 utility points.
- The model's repairs always return new code; the live runner blocks a planner's second try at
  unchanged code, which PPO's model does not have.

## Files

| Path | What |
|---|---|
| `hec_fold0_g25_belief/parts/ent*_seed*/` | each run's checkpoints (`*.zip`) and `grid.json` rows |
| `hec_fold0_g25_belief/grid.json`, `run.json` | selection table, selected models, comparison |
| `logs/` | stdout of each run and of the selection |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

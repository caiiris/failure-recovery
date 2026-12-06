# A19: E7 PPO convergence check and training vs planning time

| | |
|---|---|
| Date | 2026-12-05 |
| Owner | iris |
| Component | analysis |
| Status | pilot (convergence check of the 12-04 E7 plan; in-model, not a result) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, entry "2026-12-05 23:17" |
| Code | `637f540` plus uncommitted changes in `code.diff` (`cold_planning` in `repro/rl/train_ppo.py`) |

## What and why

The convergence check written into the E7 plan (thread 6, 12-04 21:35): is 200k steps enough
for PPO, judged by 3 seeds at 200k against 1 seed at 1M, and how long do PPO training and POMDP
planning take? Pass rule from the plan: the 200k runs' in-model return lies within the 1M run's
interval and their action profile matches; otherwise raise the step count.

Added: the same check on `lcb_pre` fold 0. The plan's setting (`lcb_post`) turned out to be one
where every sensible policy is the same ("test once, give up on a failure"), so it cannot show
whether PPO learns a policy that needs several steps.

Also added: POMDP planning time with an empty search cache. Her controller caches its search per
instance (`src/real_policies.py`, `lru_cache` in `Controller.__init__`), so the existing
per-decision times (one controller for all 20,000 episodes) are warm-cache times.
`cold_planning` builds a new controller for every episode (500 episodes).

## Setup

A7's fits (`2026-12-04_A7_offline_replay_fixed/eval/replay_{lcb_post,lcb_pre}.json`), fold 0's
training-fold fit; cost column `fast`; observation `belief`; repair rates `by_round`; RESAMPLE
on. MaskablePPO, sb3-contrib defaults (64×64 MLP), 8 environments, CPU. In-model comparison on
20,000 simulated episodes, the same draws for every policy. Machine: Apple M5 Pro, 18 cores
(`logs/machine.txt`). Runs sequential, so the timings do not compete for CPU.

## Command

```bash
A7=repro/experiments/2026-12-04_A7_offline_replay_fixed/eval
RUN=repro/experiments/2026-12-05_A19_e7_ppo_convergence
for d in lcb_post lcb_pre; do
  out=$RUN/convergence; [ $d = lcb_pre ] && out=$RUN/convergence_pre
  for s in 0 1 2; do
    .venv/bin/python -m repro.rl.train_ppo --replay-json $A7/replay_$d.json --fold 0 --costs fast \
        --observation belief --repair-rates by_round --resample on --timesteps 200000 --seed $s --out $out/200k_seed$s
  done
  .venv/bin/python -m repro.rl.train_ppo --replay-json $A7/replay_$d.json --fold 0 --costs fast \
      --observation belief --repair-rates by_round --resample on --timesteps 1000000 --seed 0 --out $out/1m_seed0
done
```

## Results

In-model mean return (paper units per episode, 20,000 episodes; `*/run.json`). Interval on the
paired difference with the POMDP, normal approximation.

| Recording | Run | Training | PPO return | POMDP return | PPO − POMDP | PPO's policy |
|---|---|---|---|---|---|---|
| `lcb_post` | 200k seed 0 | 39 s | 8.271 | 8.271 | 0.000 | test, give up on a failure (= POMDP) |
| `lcb_post` | 200k seed 1 | 40 s | 5.195 | 8.271 | −3.08 [−3.10, −3.05] | submit untested |
| `lcb_post` | 200k seed 2 | 39 s | 8.271 | 8.271 | 0.000 | = POMDP |
| `lcb_post` | 1M seed 0 | 188 s | 8.271 | 8.271 | 0.000 | = POMDP |
| `lcb_pre` | 200k seeds 0, 1, 2 | 39–40 s | 56.90–56.91 | 60.72–60.73 | −3.82 [−4.24, −3.39] | submit untested |
| `lcb_pre` | 1M seed 0 | 185 s | 56.910 | 60.726 | −3.82 [−4.24, −3.39] | submit untested |

On `lcb_pre` the POMDP tests, then repairs or resamples (0.78 model calls per episode, 74.6%
correct, 14.2% given up); `test_only` is 57.61 and `submit_untested` 56.91. PPO stops at
`submit_untested` in all four runs.

**The check fails.** On `lcb_post`, 1 of 3 seeds at 200k ends in the wrong policy. On `lcb_pre`,
no run finds a policy better than submitting untested, at 200k or 1M steps, so more steps alone
do not fix it.

Timing (`*/run.json`, `logs/`):

| | Time |
|---|---|
| PPO training, 200k steps | 39–40 s (about 5,100 steps/s) |
| PPO training, 1M steps | 185–188 s |
| PPO, per decision | 0.11 ms |
| POMDP, cold cache, per episode | 1.2 ms (`lcb_post`), 1.4 ms (`lcb_pre`) |
| POMDP, cold cache, per decision | 0.58 ms, 0.39 ms |
| POMDP, warm cache, per decision | 0.008 ms |
| One-step VoI, cold cache, per episode | 0.11 to 0.14 ms |

So on this model the POMDP needs no training and about 1 ms of planning per episode from an empty
cache; 40 s of PPO training is the planning time of about 30,000 cold-cache POMDP episodes, and
PPO did not reach the POMDP's return on `lcb_pre` with 1M steps (about 3 minutes).

## Checks

- The POMDP's in-model return is the same in every run on a recording (up to Monte Carlo noise
  across eval seeds), and `one_step_voi` equals it on both, as in A7.
- `repro/tests/test_rl_env.py` (11 pass), including a new test that `cold_planning` uses a new
  controller for every episode.
- Times are wall-clock on one machine with nothing else training; the background launches
  failed in the tool environment and were rerun in the foreground.

## Caveats

- In-model only: PPO and the POMDP are scored in the fitted model they were trained or plan in;
  not the replay or a live run.
- Default hyperparameters. The likely cause is the size of the signal: the gain of testing first
  is about 0.04 per episode after the reward scaling (1/R), small against the return's spread,
  and testing costs before it pays. Whether an entropy bonus, larger rollouts or a different
  reward scale fix it is not tested; the 12-04 plan says to tune only on training folds.
- One fold, one cost column, one observation mode.
- The model is A7's (pre-E1); E7 is to be redefined on E1's fitted model (12-05 21:50).

## Files

| Path | What |
|---|---|
| `config.json` | setup |
| `convergence/{200k_seed0,1,2,1m_seed0}/` | `lcb_post`: `model.zip`, `run.json` |
| `convergence_pre/{200k_seed0,1,2,1m_seed0}/` | `lcb_pre`: `model.zip`, `run.json` |
| `logs/` | stdout of each run, machine |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

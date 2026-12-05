# A10: Regime map, where planning beats the simple baselines in a synthetic two-type world

| | |
|---|---|
| Date | 2026-12-04 |
| Owner | iris |
| Component | analysis |
| Status | pilot |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, entry "2026-12-04 20:57" |
| Code | `21019e5` plus uncommitted changes in `code.diff` |

## What and why

This builds a framework, not a finding about our data. The run reads no recording, fits no rate
and makes no model call. In A6/A7, the model we used repaired too rarely for a controller to have
anything to decide. This map asks the question independently of that model: in which worlds (first-try
correctness, false-pass rate, how repair success decays, fresh-draw rate) and under which cost
column does each controller beat the better of submit untested and test once? Where do
planning depth (POMDP vs one-step VoI) and attempt-indexed rates (E3c) matter?

A dataset is placed on the map later by fitting its parameters (`replay.fit_rates`, which now
also returns the two-type fit) and calling `regime_map.evaluate_world(World(c0, f, pi, r, q), column)`.
None of our preliminary datasets has been placed on it here.

What it checks: that the exact evaluator reproduces the real runner, and where the boundaries are
on a hand-set grid. A failure is a disagreement with Monte Carlo through `costs.run_trajectory`, or
an attempt-rate planner that differs from its pooled counterpart in constant-rate (pi = 1) worlds.

## Setup

World (two-type repair model):

| Parameter | Meaning |
|---|---|
| c0 | P(first attempt correct) |
| f | P(public tests pass \| code wrong); correct code always passes |
| pi | Share of wrong attempts that are fixable |
| r | Fix rate per repair for fixable code; unfixable code is never fixed |
| s | P(a repair keeps correct code correct), fixed at 0.95 |
| q | P(fresh draw correct); a wrong fresh draw is fixable with prob pi |

The controllers are the wrappers in `repro/adapters/` (unchanged here). The pooled planners
are given the repair rate that a 3-round chain fit would measure in that world, so they are
wrong only about the decay. The `*_by_attempt` planners are given the exact per-round rates.
Grid: c0 {0.1, 0.3, 0.5, 0.7} × f {0.05, 0.2} × pi {0.1, 0.25, 0.5, 0.75, 1} × r {0.1, 0.25,
0.5, 0.75} × q/c0 {0.25, 1}, which is 320 worlds per column (`tara`, `fast`, `slow`). Budget 7, 3 model
calls, no ASK. Expected utility is exact: the code enumerates the test outcomes, which are the only observations.
Ties (within 1e-9) count as best for every tied policy.

## Command

Run from the repository root:

```bash
.venv/bin/python -m repro.analysis.regime_map --out repro/experiments/2026-12-04_A10_regime_map/eval
```

## Results

All numbers are shares of the 320 hand-set worlds (`eval/regime_map.txt`). They depend on the
grid chosen and are not estimates of anything about the real model.

| Policy | `fast` beats baseline | `fast` best | `slow` beats baseline | `tara` beats baseline | `tara` best |
|---|---|---|---|---|---|
| fixed_retry | 40.0% | 10.3% | 0.0% | 58.1% | 0.0% |
| fixed_resample | 56.2% | 45.9% | 0.0% | 75.0% | 0.0% |
| pomdp (pooled rate) | 40.0% | 39.7% | 75.0% | 59.4% | 25.3% |
| pomdp_by_attempt | 50.0% | 43.1% | 75.0% | 61.9% | 27.5% |
| pomdp_resample_by_attempt | 77.8% | 98.8% | 75.0% | 93.8% | 99.1% |

- **First-repair rate threshold.** `pomdp_by_attempt` beats the better baseline in `fast` once the
  first-repair rate p_1 = pi·r is at least about 0.125 (f 0.05) or 0.188 (f 0.2). In `tara` the
  threshold is about 0.075–0.125. Within the grid's resolution, the threshold does not move with c0.
  At a few `tara` points, worlds with the same p_1 fall on both sides, so the decay
  (pi against r) matters near the boundary.
- **Attempt-indexed rates.** `pomdp_by_attempt` − `pomdp` is > 0 in 23.1% of worlds (`fast`) and
  26.2% (`tara`), up to +5.6 units, and never meaningfully negative (min −0.02). They help where the
  pooled rate falls below the break-even but the first repair is above it.
- **Planning depth.** `pomdp` − `one_step_voi` is > 0 in 8.8% (`fast`) and 18.8% (`tara`) of
  worlds, by at most 1.7 and 3.2 units. It is slightly negative in 1.9% and 1.2%: one-step VoI's myopic
  rule can be luckier when the planner's pooled rate is wrong.
- **`slow`**: no planner ever repairs (verify 90 outweighs every repair on this grid). All six
  planners are identical. Their whole gain over test once (up to +17.2) is from giving up
  untested when c0 is low. With c0 ≥ 0.5 and f 0.05, test once is already optimal. Repair
  dynamics do not matter in `slow` anywhere on this grid.
- **Fresh draws.** `pomdp_resample_by_attempt` is best or tied-best in about 99% of worlds in `fast`
  and `tara`. This partly reflects the grid: q/c0 = 1 (fresh draws as good as first tries) is half
  of it, and the world makes the planner's reset assumption exactly true.

## Checks

- Exact evaluation matches Monte Carlo through `costs.run_trajectory` (15,000 episodes per
  policy and column, deterministic seeds). Planted bugs in the fix rate and the fresh-draw type
  were caught where they change utility (`repro/tests/test_regime_map.py`).
- Closed forms for submit untested and test once hold. Pooled and per-round rates match hand
  computation. With pi = 1, `*_by_attempt` equals the pooled planner exactly.
- Tie handling: the first version credited a tie to the first policy listed, which showed
  `one_step_voi` as best in 75% of `slow` worlds and `pomdp` in 0%. That has been fixed (test
  `test_ties_count_as_best_for_every_tied_policy`), and the run was redone before this write-up.

## Caveats

- The grid is set by hand. The shares and grid-weighted mean gaps change with the grid. The
  thresholds and the pairwise signs are what carry over.
- The world builds in the model's assumptions: two types only, broken code always fixable,
  wrong fresh draws fixable with the same pi, no hints, s fixed at 0.95. A9 suggests that repair
  success differs by visible signals (sample agreement), which a single world per dataset does
  not capture.
- Planners are given exact rates. Real planners use fitted rates with fold noise, which A6/A7
  showed can flip decisions near a threshold. Cross-fitted replay (`repro/analysis/replay.py`) is
  still what scores a dataset. This map says where to expect a difference before running one.
- No ASK and no rollback-specific worlds.

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `eval/regime_map.txt` | per-column table, pairwise differences, p_1 thresholds |
| `eval/regime_map.json` | every world, every policy (utility, correct, gave up, calls, tests) |
| `eval/regime_map_{pomdp_by_attempt,pomdp,pomdp_resample_by_attempt}.png` | gap to the better baseline over (pi, r), per column and c0, at f 0.2, q = 0.25 c0 |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

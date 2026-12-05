# A11: Ask regime map, where the option to ask and planning depth matter in a synthetic world

| | |
|---|---|
| Date | 2026-12-04 |
| Owner | iris |
| Component | analysis |
| Status | pilot |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, entry "2026-12-04 21:25" |
| Code | `2d67377` plus uncommitted changes in `code.diff` |

## What and why

A10 mapped where planning beats the simple baselines without ASK. This adds the ask action to
the same exact evaluator, so that HumanEvalComm (where repair and asking both work) can be placed
on a map too. Two outputs:

1. An ask map over a hand-set grid: where the option to ask is worth anything, where a planner
   beats the best fixed rule, and where planning depth matters.
2. The ask-threshold curve: the largest human cost at which a controller still asks, against how
   much the answer helps, for one world.

The grid is synthetic. The threshold curve's world uses three rates measured on HumanEvalComm's
train split in Q9 (first-try correct 0.557, false pass 0.281, plain repair 0.178). No LiveCodeBench
recording is used anywhere.

What it checks: that the exact evaluator with ask reproduces the real runner, and where the
boundaries are. A failure is a disagreement with Monte Carlo through `costs.run_trajectory`, or an
ask threshold with one repair that differs from the closed form R (a − p_1) − C_gen.

## Setup

World: A10's two-type world plus `a`, the probability that a repair fixes wrong code once the
agent has asked. As in Tara's model and runner, the answer stays in every later repair prompt, so
`a` applies to every repair after the ask and to both kinds of wrong code. One ask per episode,
priced at C_human plus one model call (the agent's question call), which is how
`repro/adapters/run.py` prices the realistic user. The planners are told the true `a` and plan
with that price.

Policies added to A10's: `always_ask` (test; on a visible failure ask, then repair like fixed
retry), `fixed_escalation` (hers: ask after a failed repair), `one_step_voi_ask`, `pomdp_ask`,
`pomdp_by_attempt_ask`. "Best fixed rule" is the best of submit untested, test once, fixed retry,
always ask and fixed escalation, chosen separately in every cell, so it is an oracle choice that
favours the fixed rules.

Grid: c0 {0.3, 0.6} × f {0.05, 0.3} × pi {0.25, 1} × p_1 {0.05, 0.1, 0.2} × (a − p_1) {0.05, 0.1,
0.2, 0.4} × C_human {0, 2.5, 6.5, 15, 25, 50} = 576 cells per cost column. Budget 7, 3 repairs.

## Command

Run from the repository root (2 s):

```bash
.venv/bin/python -m repro.analysis.regime_map --ask --out repro/experiments/2026-12-04_A11_ask_regime_map/eval \
    --threshold-world 0.557 0.281 0.178 --mark "simulated user (Q9 train)=0.354" --mark "whole description (Q9 train)=0.670"
```

## Results

Shares are of the 576 hand-set cells per column (`eval/ask_map.txt`) and depend on the grid.

| | `fast` | `tara` | `slow` |
|---|---|---|---|
| `pomdp_ask` beats the best fixed rule | 22.0% | 42.9% | 75.0% |
| `pomdp_ask` below the best fixed rule (worst case) | 8.3% (−3.0) | 9.2% (−4.5) | 0% |
| `pomdp_by_attempt_ask` below the best fixed rule (worst case) | 5.6% (−2.6) | 5.6% (−3.8) | 0% |
| `one_step_voi_ask` below the best fixed rule (worst case) | 24.0% (−17.7) | 43.4% (−44.5) | 0% |
| `pomdp_ask` − `pomdp` > 0 (the option to ask is worth something) | 44.4%, up to +39.8 | 63.4%, up to +44.8 | 0% |
| `pomdp_ask` − `one_step_voi_ask` > 0 (depth matters) | 33.2%, up to +17.7 | 43.6%, up to +44.5 | 0% |
| `pomdp_ask` − `always_ask` > 0 | 68.6% | 62.7% | 100% |

- **Depth matters once asking is in the model.** One-step VoI values an ask by the single repair
  that follows it. The POMDP also counts the later repairs that keep the answer. So one-step
  stops asking at a lower human cost and loses up to 17.7 (`fast`) and 44.5 (`tara`) units. In
  A10, without ask, depth added at most 3.2.
- **The planner is close to, but not always above, the best fixed rule.** It is below it in
  8–9% of cells by at most 4.5 units. Giving it per-round repair rates cuts that to 5.6% of cells.
  The cause of the remaining gap was not checked; the 5-step look-ahead in a 7-action episode
  is the likely one. A fixed rule chosen per
  cell is an oracle, so "matches the best fixed rule everywhere without being told which" is the
  planner's claim here, not "beats it".
- **`slow`:** no policy ever asks or repairs. The planners' gain over test once is giving up early,
  as in A10.

**Ask threshold** (`eval/ask_threshold.png`, table at the end of `eval/ask_map.txt`), in the
world with Q9's train rates, paper units, human cost before the question call:

| a | `tara`: one-step | `tara`: POMDP | `fast`: one-step | `fast`: POMDP |
|---|---|---|---|---|
| 0.24 | 1.5 | 4.7 | 0 | 0 |
| 0.30 | 7.5 | 13.2 | 2.0 | 6.2 |
| 0.36 (simulated user: 0.354) | 13.5 | 21.0 | 8.0 | 14.1 |
| 0.50 | 27.5 | 36.2 | 22.0 | 30.6 |
| 0.68 (whole description: 0.670) | 45.5 | 50.9 | 40.0 | 47.6 |

The one-step controller's threshold equals the closed form R (a − p_1) − C_gen to the bisection
tolerance at every point. In `tara` at a = 0.354 that is 13 paper units (2.6 in Tara's units),
which reproduces A5's corrected break-even of 2.6. The POMDP's threshold at the same point is
about 20 (4.0 in her units).

## Checks

- Exact evaluation with ask matches Monte Carlo through `costs.run_trajectory` for all five ask
  policies in `tara` and `fast` (15,000 episodes each, ask taken in at least 10% of episodes). An
  error of 0.05 in `a` shifts utility by 1.5–2.3, at or above the test's tolerance of 1.5–1.6.
- `always_ask` asks in exactly (1 − c0)(1 − f) of episodes. A planner with an unaffordable ask has
  the same utility as the planner without ask, in every column.
- With `max_repairs` 1 both planners' thresholds equal the closed form.
- A10's 16 tests still pass, so adding ask did not change the no-ask evaluation.

## Caveats

- **The POMDP's higher threshold rests on an unmeasured assumption:** that the answer helps the
  second and third repair as much as the first. Q9 measured only the first repair after asking.
  Q10 (in progress in another session) measures later rounds on the train split. If later repairs
  after asking do worse, the POMDP's curve moves down towards the one-step curve.
- The world gives the planners the true `a`, so asking is never misjudged here. A real user
  model is a fitted rate with noise, and the simulated user is likely optimistic (A5).
- Asking helps both kinds of wrong code equally and is never needed for correct code. Asking on
  intact descriptions (the placebo) is not represented.
- The grid is set by hand; shares change with it. The pairwise signs and the thresholds are what
  carry over.

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `eval/ask_map.txt` | per-column table, pairwise differences, threshold table |
| `eval/ask_map.json` | every cell and policy (utility, correct, gave up, calls, tests, asks), threshold curves |
| `eval/ask_threshold.png` | largest human cost at which each controller asks, against `a` |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

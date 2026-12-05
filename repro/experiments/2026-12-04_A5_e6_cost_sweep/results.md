# A5: E6 cost sweep with Q9's rates (no model calls)

| | |
|---|---|
| Date | 2026-12-04 |
| Owner | iris |
| Component | analysis |
| Status | pilot (model arithmetic on train-split rates; no new model calls) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 7, entry "2026-12-04 16:37" |
| Code | see `config.json` (`code.diff` for uncommitted changes) |

## What and why

Q9 measured, on HumanEvalComm's train split, how often a repair succeeds after asking a
simulated user: 0.354. That user is optimistic (same model as the coder, shown the original
description; `EXPERIMENT_LOG.md` 2026-12-04 15:25). Before deciding whether a more realistic
user is needed, this checks whether the answer matters: does Tara's controller make a
different decision anywhere between 0.354 and 0.177 (an answer that adds nothing), at the
human costs we might use?

What it checks: if the controller's choice to ask is the same everywhere in that range, a
different user model would change nothing and can be skipped.

## Setup

Tara's `Controller` from `src/real_policies.py`, unchanged, with Q9's damaged-description
rates (`eval/e6_cost_sweep.json`, `rates_from_q9`):

| Prior | Value | From |
|---|---|---|
| `initial_correct` | 0.558 | 941 of 1,686 first attempts correct |
| `true_pass` | 1.0 | every correct attempt passes the visible tests |
| `false_pass` | 0.280 | wrong attempts that still pass the visible tests |
| `repair_success` | 0.177 | plain repair after a visible failure, 537 attempts |
| P(fixed after asking) | swept 0.177 → 0.354, plus 0.45, 0.55, 0.670 | 0.354 Q9's simulated user, 0.670 the whole description |
| `human_cost` | swept 0 → 6 in steps of 0.1 | her default 1.3 |

Everything else is her default: reward +10 / −10, test 0.4, repair 0.9, rollback 0.55,
`preserve_correct` 0.95, 7 actions per episode, look-ahead 5. P(fixed after asking) is passed
as `helpful_repair` = `misleading_repair`, so her reliability mixture equals it exactly.

Decisions are read at three points: the start (untested code), after the first attempt fails
the visible tests, and after a plain repair also fails. Two settings for repairs:
- `max_repairs` 3, her default. Her model then lets the answer help every later repair in
  the episode, which Q9 did not measure.
- `max_repairs` 1, which matches what Q9 measured: one repair, with or without the answer.

## Command

```bash
.venv/bin/python -m repro.analysis.e6_cost_sweep --run repro/experiments/2026-12-04_A5_e6_cost_sweep
```

Runs in under a second.

## Results

**Largest human cost at which the controller still asks after a visible failure**
(`eval/e6_cost_sweep.json`, `max_c_human_that_asks`; grid step 0.1):

| P(fixed after asking) | POMDP, 1 repair | POMDP, 3 repairs | One-step, either | Formula 20 × (p − 0.177) |
|---|---|---|---|---|
| 0.177 (no help) | never | never | never | 0 |
| 0.212 | 0.7 | only at 0 | 0.7 | 0.7 |
| 0.248 | 1.4 | 1.0 | 1.4 | 1.4 |
| 0.283 | 2.1 | 2.1 | 2.1 | 2.1 |
| 0.318 | 2.8 | 3.0 | 2.8 | 2.8 |
| 0.354 (simulated user) | 3.5 | 3.9 | 3.5 | 3.5 |
| 0.670 (whole description) | ≥ 6 (top of grid) | ≥ 6 | ≥ 6 | 9.9 |

> **Correction (audit, 12-04): the swept cost is the whole cost of an ask, and with the
> realistic user that includes one model call.** The agent writes its questions in an extra
> call (0.9 in Tara's units), which this sweep did not separate from the human's cost. Costs
> add, so read every threshold above as human cost + 0.9. For the realistic user:
> - at 0.354, the largest human cost at which it still asks is **2.6** (1 repair) or **3.0**
>   (3 repairs), not 3.5 / 3.9;
> - at human cost 1.3 (total 2.2) it asks if P(fixed after asking) is above about **0.29–0.30**,
>   not 0.24–0.26 (formula: 0.177 + 2.2 / 20 = 0.287), so a real user giving less than about 11
>   of the simulated user's 17.7 points would flip the decision;
> - the option to ask is worth **+0.43** per episode at human cost 1.3 with 1 repair (+0.90 with
>   3), not +0.71 / +1.19.
>
> The whole-description user (0.670) has no question call, so its row is unchanged. The user's
> answer is the human's cost. `run.py evaluate --ask-user realistic` now adds the question call
> to the planning cost and to the utility. The bullets below use the uncorrected axis.

- **The decision changes inside the range.** How much the asking cost can be before the
  controller stops asking falls roughly linearly, from about 3.5 at the simulated user's 0.354
  to 0 at 0.177. So the "different user model" question matters for any total ask cost between
  about 0.3 and 4: with the question call, any human cost from 0 to about 3, including Tara's
  default 1.3. Only below about 0.3 does the controller ask for any answer
  worth having, and only above about 4 does it ask with none of the users in the range (the
  3-repair POMDP still asks after a failed repair up to 5.0 at 0.354).
- **At Tara's default cost 1.3**, the controller asks after a visible failure if P(fixed after
  asking) is above about 0.24 (one repair) to 0.26 (three repairs). The simulated user's 0.354
  is above that, but a real user giving less than about half the simulated user's gain
  (+17.7 points) would flip the decision.
- With one repair, the POMDP, the one-step controller and the one-line formula agree to the
  grid step: asking pays iff `human_cost` < 20 × (P(fixed after asking) − 0.177).
- With three repairs the POMDP sometimes **repairs first and asks later**. At 0.354 it asks
  right after the visible failure up to cost 3.9, and after a failed repair up to 5.0. That
  choice is the controller doing its job. Her runner, like her model, keeps the answer in
  every later repair prompt. Still to measure: the success rate of the 2nd and 3rd repairs
  after asking. With Q9's numbers plugged in, they use 0.354, like the first; Q9 measured only the first
  (later ones plausibly do worse, since the remaining problems are harder).
- **It never asks before testing** (55.8% of first attempts are correct), apart from
  near-ties at costs of 0.1–0.3.
- **What the option to ask is worth per episode** (POMDP value with asking allowed minus
  without, from the start, in reward units):

  | P(fixed after asking) | Cost 0 | 1.3 | 3.0 | 5.0 |
  |---|---|---|---|---|
  | 0.354, 1 repair | 1.13 | 0.71 | 0.17 | 0.00 |
  | 0.354, 3 repairs | 1.60 | 1.19 | 0.65 | 0.01 |
  | 0.670, 1 repair | 3.73 | 2.73 | 2.19 | 1.55 |

  At cost 1.3 with one repair, +0.71 per episode equals +2.2 per ask times the 32% of
  episodes that fail the visible tests (Q9's per-ask figure), so the controller and the
  hand calculation agree.

## Checks

- Unit tests (`repro/tests/test_e6_cost_sweep.py`): an answer that adds nothing is never
  worth asking for and the option is worth 0; with one repair the threshold matches the
  formula; the controller tests before it asks.
- At P(fixed after asking) = 0.177 the option to ask is worth exactly 0 at every cost. The
  "0.0" thresholds in the JSON at that row are ties at zero cost, because the swept 0.177 is
  a hair above the measured 0.1769.

## Caveats

- **Rates, not a run.** This uses Tara's model of the world with Q9's numbers; it doesn't
  run her controller on real problems. That is E6 on the 39 eval problems.
- **Later repairs after asking use the first-repair rate.** Q9 measured only the first
  repair after asking, so the 3-repair column depends on that rate; the 1-repair column matches
  the measurement.
- **Her runner's `ask` gives the whole original description** (`human_hint`), matching Q8's
  whole-description condition. To run E6 with Q9's realistic user as well, we add it as a
  wrapper in `repro/adapters/` and report both.
- **Decision for the team:** to report E6 at the default human cost 1.3, either run the human
  check (we answer about 30 of the agent's questions blind; about 30 repairs on Modal) or
  report E6 as a threshold curve and state how helpful real users would need to be. Logged in
  `PROJECT_PLAN.md` next step 5.
- Rates come from first-attempt failures on damaged descriptions. The controller won't know
  whether a description is damaged, and on intact descriptions asking is untested (Q9's
  placebo cell is 20 attempts).
- Other costs are her defaults; the human cost is only meaningful relative to them (test 0.4,
  repair 0.9).

## Files

| Path | What |
|---|---|
| `config.json` | setup |
| `code.diff` | uncommitted changes at creation |
| `eval/e6_cost_sweep.json` | rates, full grid (decisions and option value per cell), thresholds |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

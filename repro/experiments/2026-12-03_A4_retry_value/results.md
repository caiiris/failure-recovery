# A4: Is another attempt worth it after a failed first answer?

| | |
|---|---|
| Date | 2026-12-03 |
| Owner | iris |
| Component | analysis |
| Status | pilot (no new model calls; reads saved trajectories) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, entry "2026-12-03 21:25: A4, is another attempt worth it after a failed first answer?" |
| Code | `0531116` plus uncommitted changes in `code.diff` (`repro/analysis/retry_value.py`) |

## What and why

Under the controller's reward (+10 / −10) and action costs, what is the net value of
repairing, re-sampling or asking after Qwen2.5-Coder-32B's first answer fails the public
tests, on post- and pre-release LCB medium?

Tara's controller decides whether to keep repairing using assumed rates (`repair_success`
0.40). Our pilots measured much lower repair rates. This turns those rates into the
controller's own units, so we can say which extra attempts pay for themselves at her costs.

What it checks: whether any repair, re-sampling or ask policy has a gain over stopping
whose 95% CI lies above 0. A result that would contradict the pilots: a clearly positive
gain for repeated repair or for asking on the post-release pool.

## Setup

No model calls. Inputs (all saved in `repro/experiments/`):

| Pool | Attempts | Problems | Runs read |
|---|---|---|---|
| Post-release LCB medium (F1's failed first attempts) | 104 | 39 | Q2, Q4, Q5; F1's other samples for the fresh attempt |
| Pre-release LCB medium | 158 | 68 | Q6; F1's other samples for the fresh attempt |

Every attempt in both pools fails a public test, so it is known to be wrong, and stopping
now is worth −10.

Reward and costs are the controller's defaults (`src/recovery.py`, `src/real_policies.py`
`Priors`, arbitrary units): +10 correct, −10 wrong, repair c_d = 0.9, test c_t = 0.4,
ask c_a = 1.3.

Success is graded as in each run: public tests plus hidden tests, with the hint test left out
for repairs. The fresh attempt is graded on all tests (A2's `other_tries`, strict label).
Bootstrap over problems, B = 1000, seed 42.

### Formulas

- p_k: the chance that repair k gives correct code, among attempts whose first k − 1 repairs
  did not pass the public tests.
- One more repair, then submit: worth −10 + 20 p_k − c_d, against −10 for stopping. So
  repair k pays iff **p_k > c_d / 20 = 4.5%**, or 6.5% if each repair must also be tested
  ((c_d + c_t) / 20).
- If p_k does not increase with k (true of every point estimate below), this is a monotone
  stopping problem and the one-step rule is optimal.
- Gain of "repair up to K times, stopping on a public pass" over stopping now:
  **G_K = 20 S_K − c_d E[N_K] − c_a E[A]**, where S_K is the share correct after at most K
  repairs, N_K the repairs used and A the asks. The "tested" variant also charges c_t per repair.
- Asking then repairing beats repairing alone iff the gain in success exceeds c_a / 20 = 6.5
  points.

## Command

Run from the repository root:

```bash
.venv/bin/python -m repro.analysis.retry_value --out repro/experiments/2026-12-03_A4_retry_value/eval
```

Runs in about 10 seconds. `eval/retry_value.txt` is the printed summary.

## Results

All from `eval/retry_value.json` (summary in `eval/retry_value.txt`). n is attempt × sample
rows at that round.

**Success of repair k among attempts that reach it** (break-even 4.5%, or 6.5% if tested):

| Pool, condition | p_1 | p_2 | p_3 |
|---|---|---|---|
| Post, code-only (`multi_none`, Q5) | 4.3% [0.9, 8.7] (n = 208) | 1.1% [0.0, 3.6] (183) | 0.6% [0.0, 1.9] (172) |
| Post, reasoning + history (`multi_reason_history`, Q5) | 5.8% [1.5, 11.7] (208) | 4.0% [1.0, 8.1] (176) | 0.0% (154) |
| Pre, code-only (`multi_none`, Q6) | 15.8% [9.5, 23.7] (316) | 5.2% [2.3, 8.6] (251) | 1.3% [0.0, 2.9] (234) |

![success of repair k](eval/round_success_vs_break_even.png)

- Post-release: the first repair sits at break-even, and later repairs fall below it.
- Pre-release: the first repair clearly clears the bar, the second is about at it, and the
  third is below.

**Gain over stopping, G** (controller units):

| Pool | Policy | Success | G [95% CI] | G, tested |
|---|---|---|---|---|
| Post | one repair, `none` (Q2) | 4.8% | +0.06 [−0.61, +0.94] | −0.34 |
| Post | up to 3 code-only repairs (Q5) | 5.8% | −1.28 [−2.16, −0.05] | −2.37 |
| Post | up to 2 with reasoning + history (Q5) | 9.1% | +0.17 [−0.93, +1.56] | −0.57 |
| Post | fresh attempt (F1, priced as a repair) | 2.9% | −0.32 [−0.90, +0.47] | −0.72 |
| Post | `test_hint` (Q2) | 3.4% | −1.53 [−2.02, −0.89] | −1.93 |
| Post | `clarify` (Q2) | 5.8% | −1.05 [−1.82, −0.07] | −1.45 |
| Post | `deeper` (Q4), best single repair | 6.2% | +0.35 [−0.47, +1.35] | −0.05 |
| Pre | one repair, `none` (Q6) | 15.5% | +2.20 [+0.96, +3.77] | +1.80 |
| Pre | up to 2 code-only repairs (Q6) | 19.9% | +2.37 [+0.79, +4.08] | +1.66 |
| Pre | up to 3 code-only repairs (Q6) | 20.9% | +1.90 [+0.28, +3.80] | +0.88 |
| Pre | fresh attempt (F1, priced as a repair) | 15.5% | +2.20 [+1.14, +3.50] | +1.80 |

All 20 policies, with CIs: `eval/retry_value.txt` and the plot below.

![gain by policy](eval/net_gain_by_policy.png)

- **Post-release:** no repair, reasoning, history, fresh-attempt or ask policy has a gain
  whose CI lies above 0. Three lose with CIs below 0: up to 3 code-only repairs, `test_hint`
  and `clarify`. The best ask gain over plain repair is about +2 points (`test_hint_deeper`,
  Q4), against the 6.5 needed.
- **Pre-release:** one repair clearly pays (+2.2). A second adds little (+2.37 vs +2.27), and a
  third costs more than it brings (+1.90).
- **Repair vs fresh attempt:** about equal in both pools (post 4.8% vs 2.9%; pre 15.5% vs
  15.5%).

## What it means

On problems this model mostly cannot solve, one repair is roughly break-even after a failed
first answer, and further repairs, fresh attempts and asks do not pay at the controller's
costs. On older problems, where more failures are within reach, the first repair is clearly
worth it.

So this describes the problem pool relative to the model and the cost ratio c / 20, not
repair in general. The number that matters to a controller is p_k for the problem at hand,
and what it can gain comes from telling the two kinds of pool apart.

Many later repairs return the same code (Q5 `multi_none` 118 of 563, Q6 259 of 801). In both
pools a repair is worth about the same as a fresh attempt. So extra attempts look more like
re-draws from the model's distribution than fixes of a specific bug. This is an
interpretation, not a test.

## Checks

- Reran the command on 12-04 into a scratch folder: `retry_value.json` is byte-identical.
- p_1 matches the runs' own summaries: Q2 `none` 4.8%, Q5 `multi_none` round 1 4.3%, Q6
  `none` 15.5% (Q6 `results.md`).
- The post-release fresh-attempt rate (2.9%) matches A2's `other_tries` under the strict
  label.
- Monotone stopping holds for every point estimate (p_1 ≥ p_2 ≥ p_3 in all three rows).
- The ask conclusion agrees with A3, which uses a different scale (a correct answer worth
  100).

## Caveats

- One model (Qwen2.5-Coder-32B), temperature 0.7, LCB medium only; 39 and 68 problems.
- About 20 policies are compared. One CI just excluding 0 (for example `clarify`, upper end
  −0.07) is weak evidence on its own.
- Repairs are graded without the hint test, the fresh attempt on all tests. This slightly
  favours repair.
- Hints and answers come from a simulated user (the same model).
- Asks are charged c_a only. The agent's question-writing call (a model call) is not
  charged, which slightly favours asking.
- The controller has no fresh-attempt action here. Its cost is assumed equal to a repair.
  `repro/adapters/resample.py` adds the action for E4.
- The break-even moves with the cost ratio: at another c_d it is c_d / 20.
- Not covered: Q7's S* problems (2–3 rounds, LCB v2), which came later. They show the same
  pattern: a fresh attempt does about as well as self-debugging.

## Next

Sweep `repair_success` in Tara's simulator (for example 0.03, 0.05, 0.15, 0.40) and report
where the best policy changes. E3(c) covers attempt-dependent repair rates.

## Files

| Path | What |
|---|---|
| `config.json` | setup |
| `code.diff` | uncommitted changes at creation |
| `eval/retry_value.json` | p_k, G_K and its tested variant, with CIs, per pool and policy |
| `eval/retry_value.txt` | printed summary of the JSON |
| `eval/round_success_vs_break_even.png` | p_k with CIs against the 4.5% and 6.5% bars |
| `eval/net_gain_by_policy.png` | G with CIs for every policy |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

# A1: Papamarkou greedy and 3-step DP controllers replayed on F1

| | |
|---|---|
| Date | 2026-12-03 |
| Owner | megha |
| Component | analysis |
| Status | pilot (uncommitted code) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, "2026-12-03 20:30: A1" |
| Code | `561868d` plus uncommitted changes in `code.diff` (new files `repro/analysis/bayes_controllers.py`, `repro/tests/test_bayes_controllers.py`) |

## What and why

Replays the paper's Bayesian controllers (one-step greedy and the finite-horizon dynamic
program, horizon 3 in the paper) on F1's saved candidates, with the same costs, split and
paired bootstrap as our heuristics. This gives the Bayesian-controller rows for the joint
table (E2).

What it checks: that our port behaves like the paper's code (failure = any utility
difference on a held-out problem), and where these controllers land against always-verify.

## Setup

No model calls. Input is F1's `critic_results.jsonl` (621 candidates, 207 problems, shared
grader D5). Split and calibration as in `heuristics.py`: paper split, seed 42, prior and
critic likelihoods from the 155 train problems with Beta(1,1) smoothing, evaluation on the
52 held-out problems. Costs are F1's fast and slow oracle. Kernel is the paper's default
iid one (a new candidate resets the belief to the prior). Full list in `config.json`.

In the paper's LCB replay, "generate" means "use the next saved independent candidate". So
these controllers choose between running a critic, verifying, taking a new candidate and
giving up. There is no repair, rollback or ask here.

## Command

See `config.json` (`command`).

## Results

Fast oracle, held-out 52, hidden-only label (`eval/bayes_f1_hidden.json`). Δ is utility
vs always-verify with a paired bootstrap 95% CI over problems.

| Policy | Utility | Solved | Mean cost | Δ vs always-verify [95% CI] |
|---|---|---|---|---|
| bayes_greedy | 37.0 | 53.8% | 16.9 | −8.0 [−17.8, +1.9] |
| bayes_dp, horizon 1 | 42.5 | 46.2% | 3.7 | −2.5 [−8.1, +1.5] |
| bayes_dp, horizon 2 | 42.2 | 51.9% | 9.7 | −2.8 [−10.6, +5.9] |
| bayes_dp, horizon 3 (paper) | 39.5 | 53.8% | 14.4 | −5.5 [−14.9, +3.9] |
| bayes_dp, horizon 5 | 36.3 | 53.8% | 17.5 | −8.7 [−18.5, +1.2] |

Every interval includes 0, so none of these is resolved against always-verify. Deeper
planning does not help: the utility goes down as the horizon goes up.

Slow oracle (c_ver 90, reward 100): every controller gives up on every problem and scores
0 (Δ +40.0 [+24.6, +53.5]). This is degenerate: verifying costs almost the whole reward,
so doing nothing beats everything. It is not evidence that the controllers are good.

Strict label (`eval/bayes_f1_strict.json`), fast oracle: the controllers' utilities are
the same as above but Δ shifts because always-verify scores lower under the strict label
(41.2 instead of 45.0). Horizon 1 gets +1.3 [+0.6, +2.0], horizon 2 +1.1 [−4.3, +8.0],
horizon 3 −1.7 [−8.4, +5.8], greedy −4.2 [−11.4, +3.6]. The one interval that excludes 0
comes from the reference getting worse under the label, not from the controller getting
better. With several comparisons per table, one such interval is weak evidence.

Post-release subset, 45 problems (34 train, 11 held-out), `eval/bayes_f1_post_*.json`:
no controller solves any of the 11 held-out problems under either label, and they give
up on 10 of 11. The Δ values there (for example +2.6 [+1.9, +3.0] under strict) only say
that always-verify loses 5 on each failure. Not usable.

## Checks

- `repro/tests/test_bayes_controllers.py`: 7 tests pass. Hand-computed Bayes updates and
  policy choices, and an equivalence test against the paper's `controller.py` and
  `lcb_compare.py` (cloned at `2a3de1d` into `external/`): same utility on all 52 held-out
  problems in both regimes, for the greedy and the 3-step controller.
- Fast-oracle results are not trivial: the controllers verify on 54% to 69% of held-out
  problems and give up on the rest (`frac_verified`, `frac_gave_up` in the JSON).

## Caveats

- Not a test of repair, rollback or ask. These are the paper's controllers choosing among
  saved candidates.
- Only the iid kernel is used. The paper can also use a measured `P_fix` and `P_break`.
- The controllers can run the same critic again on the same candidate, which counts one
  observation twice. This is the paper's behaviour; kept so the port matches. A 64 action
  cap ends any loop.
- 52 held-out problems: wide intervals. 11 post-release held-out problems: no information.
- Slow-oracle result is degenerate (see above).
- Written with AI help (Claude Code); the equivalence test is the check on the port.

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `code.diff` | uncommitted code at creation (the new module and test are untracked, so not in the diff) |
| `eval/bayes_f1_hidden.json`, `eval/bayes_f1_strict.json` | all 207 problems; held-out results, both labels |
| `eval/bayes_f1_post_hidden.json`, `eval/bayes_f1_post_strict.json` | 45 post-release problems |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

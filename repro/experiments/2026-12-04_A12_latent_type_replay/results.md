# A12: Latent problem-type controller, offline replay

| | |
|---|---|
| Date | 2026-12-04 |
| Owner | iris |
| Component | pomdp |
| Status | pilot (uncommitted code; rerun as final after commit) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, entry "2026-12-04 21:37" |
| Code | `4b8d7da` plus uncommitted and untracked files in `code.diff` |

## What and why

A7's controllers have one set of rates for every problem, so after a visible failure they take
the same action everywhere. A9 found that the problem matters a lot: first-repair success is
5% / 22% / 62% on lcb_pre when 0 / 1 / 2 of the problem's other samples pass their visible tests.
This run gives the controller a hidden problem type and lets it infer the type from its own test
results, then asks two things:

1. Does it beat A7's controllers and the baselines once every test and call is charged?
2. What is the sibling information worth to the repair-or-stop decision even if it were free?

A failure would be: no held-out improvement in fit from the second type (then there is no type to
use), or a gain that disappears against `latent_1`, the same code with one type.

## Setup

- Controller (`repro/adapters/latent_type.py`): hidden type z in {easy, hard} with shares w;
  per type, fresh-draw success pi_z and repair success r_z,1 (first repair since the last fresh
  solution) and r_z,2+ (later ones); shared false-pass rate phi; true pass 1 (strict label).
  Given z, draws and repairs are independent. Belief over (z, current code correct) recomputed from
  the episode's history at every step; only visible-test results enter it. Exact expectimax over
  test / repair / resample / submit / give up to the end of the budget, in paper units.
- Fit: EM over problems on the 4 training folds (MAP, Beta(1, 1) on rates, Dirichlet(1, 1) on w,
  20 starts). phi is A7's `false_pass` for the fold.
- Policies on the same episodes: `latent_2`, `latent_1` (one type, same code),
  `latent_2_siblings_free` (sees the other first attempts' visible results before the episode, at
  no cost, no resample: an upper bound on what that information is worth to the repair decision,
  not a deployable policy), and A7's `fixed_retry`, `fixed_resample`, `pomdp_by_attempt`,
  `pomdp_resample_by_attempt`, `submit_untested`, `test_only`, `best_baseline`.
- Recordings, folds, runner, budget (7 actions, 3 model calls) and scoring as A7. HumanEvalComm:
  Q9 train, damaged descriptions, one unit per task (3 samples), folds and CIs over the 118 problem
  ids, one model call (Q9 has one recorded call per failure). 95% CIs: bootstrap over problems.

## Command

```bash
.venv/bin/python -m repro.analysis.replay_latent --out repro/experiments/2026-12-04_A12_latent_type_replay/eval
```

## Results

From `eval/latent_{q7,lcb_pre,lcb_post,hec}.{txt,json}`.

**The type is real.** Held-out log-likelihood per problem, 2 types minus 1:
q7 +0.70 [0.55, 0.84], lcb_pre +1.00 [0.80, 1.19], lcb_post +0.40 [0.07, 0.79], HumanEvalComm
+4.71 [4.22, 5.22]. The fits split problems sharply. On lcb_pre, the easy type (w 0.61–0.67 across
folds) has pi 0.87–0.90 and first-repair success 0.60–0.83; the hard type has pi 0.06–0.09 and
0.01–0.03.

**It barely changes decisions, because at the first failure every problem looks the same.**
After a failed first test, `latent_2` takes the same next action in every episode: resample on q7
and lcb_pre (tara, fast), repair on HumanEvalComm, give up on lcb_post and in `slow`. It adapts only
after the next result (e.g. stop if the fresh draw also fails), which comes to a short fixed rule.

| `latent_2` minus | q7 fast | lcb_pre fast | lcb_pre tara | hec fast |
|---|---|---|---|---|
| `latent_1` | +0.73 [−1.04, 2.45] | +1.21 [−1.83, 3.69] | +0.54 [−1.00, 1.51] | +3.60 [1.97, 5.22] |
| `pomdp_resample_by_attempt` | +0.73 [−1.04, 2.45] | +2.39 [−0.29, 4.71] | +1.66 [−0.28, 3.47] | 0.00 |
| `fixed_resample` | −0.30 [−1.74, 0.97] | −0.44 [−2.78, 1.55] | +0.44 [0.31, 0.57] | +3.60 [1.97, 5.22] |
| `best_baseline` | +1.30 [−0.13, 2.74] | +0.41 [−1.41, 2.48] | +2.65 [−0.28, 5.92] | +2.07 [0.38, 3.71] |

- On HumanEvalComm `latent_2` equals A7's attempt-rate planner exactly (both repair once). The
  +3.6 over `latent_1` is because one type predicts a fresh draw after a failure succeeds at the
  pooled 0.56, so `latent_1` resamples. A7's planners avoid that by fitting the fresh-draw rate
  given a failure (A2's method); the type model gets it right without that patch.
- In `slow`, all planners are identical (give up, or test once).

**Even free, the sibling information is worth little to the repair decision.**
`latent_2_siblings_free` minus `pomdp_by_attempt` (same actions, no resample):
q7 fast −0.09 [−1.51, 1.21], lcb_pre fast +0.50 [−1.49, 2.12], lcb_post fast +0.31 [−0.96, 1.88],
HumanEvalComm tara +0.47 [0.08, 0.83]. It does repair selectively (lcb_pre fast: repair 8.1%,
give up 91.9% after a failure), but the failures where repair works are few: on lcb_pre, about a
fifth of failed attempts come from the easy type (w(1 − pi) / total, fold 0 fit), and the rest are
fixed 1–3% of the time.
- `slow` is the exception, and it is about submitting the first attempt, not repairing:
  q7 +3.44 [1.95, 4.79], but HumanEvalComm −5.94 [−9.59, −2.95] (see Checks).

**Calibration** (her column, submitted episodes, predicted P(correct) at submission vs label):
mean predicted vs observed is closer with two types (lcb_pre 0.583 vs 0.575, against 0.670 vs 0.588
with one; q7 0.769 vs 0.763 against 0.840 vs 0.769; HumanEvalComm 0.633 vs 0.614 against 0.716 vs
0.577). Brier score is better with two types on q7, HumanEvalComm and lcb_post, worse on lcb_pre
(0.125 vs 0.111).

**HumanEvalComm with Q10** (`eval/latent_hec_q10.{txt,json}`; plain-repair chains extended to
3 rounds, 3 model calls, no ask): the conclusion does not change. In `fast`, `latent_2` and
`pomdp_by_attempt` both repair once and stop, 52.75 [46.22, 58.54], +2.07 [0.38, 3.71] over the
better baseline; repairing up to three times (`fixed_retry`) gets 49.56, because rounds 2 and 3 fix
5.4% and 2.1% (Q10). Her column: `latent_2` − `pomdp_by_attempt` −0.45 [−1.52, 0.59]. Held-out
likelihood, 2 types − 1: +4.72 [4.21, 5.24]. Free siblings in `slow`: −5.94 [−9.59, −2.95], as
before. `latent_2` off-chain 1.5% of episodes in her column (24 requests, all recorded repairs that
returned an earlier version, which the runner does not accept; `fixed_retry` has 45), 0% in `fast`.

## Checks

- Unit tests `repro/tests/test_latent_type.py` (10 pass): EM recovers simulated parameters
  (4000 units); one type equals the pooled smoothed rates; the belief matches the simulated
  posterior over type and correctness on every frequent history (200k episodes); the planner's root
  value matches the simulated mean utility of its own policy in all three columns (60k episodes);
  identical types give the one-type decisions; it runs in the real runner with costs charged.
- Through this script, A7's policies reproduce A7's `replay_lcb_post.json` exactly (72 of 72
  values: utility, correct, calls, tests with CIs, for 6 policies × 3 columns).
- Two runs give identical output.
- Off-chain: 0% of episodes for `latent_2` and `latent_2_siblings_free` on every dataset
  (lcb_pre tara and fast 0.1% for the latter).
- **The independence assumption fails for false passes.** Given that one wrong first attempt passes
  its visible tests, another wrong attempt on the same problem passes 89% of the time on
  HumanEvalComm (pooled phi 0.28), 75% on q7 (0.25) and 78% on lcb_pre (0.20). So a sibling's
  visible pass says much less about correctness than the model assumes, which is why the free
  sibling information loses in HumanEvalComm `slow`.

## Caveats

- HumanEvalComm: the main tables use Q9's one call per failure; the Q10 rerun above adds plain
  rounds 2–3 but no ask (the latent controller has no ask action).
- Fresh draws are the problem's other first attempts (at most 2), as in A7; the controller is told
  how many remain.
- Two types and two repair rates per type; three types were not tried.
- Many comparisons per cell; single CIs that just exclude 0 are weak evidence.
- Pre-release LCB and HumanEval are likely in the model's training data.

## Files

| Path | What |
|---|---|
| `config.json` | setup |
| `code.diff` | uncommitted and untracked code at run time, against `4b8d7da` |
| `eval/latent_*.txt` | report per dataset: fits, held-out likelihood, utilities, paired differences, actions after the first failure, calibration |
| `eval/latent_*.json` | same, machine-readable |
| `eval/strict_cache_*.json` | A7's strict-label caches, copied (nothing regraded) |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

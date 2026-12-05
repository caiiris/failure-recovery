# A6: Offline replay of the controllers over saved model outputs, cross-fitted

| | |
|---|---|
| Date | 2026-12-04 |
| Owner | iris |
| Component | analysis |
| Status | superseded by A7 |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, entry "2026-12-04 20:28" |
| Code | `933a102` plus uncommitted and untracked files in `code.diff` |

**Superseded by A7** (`2026-12-04_A7_offline_replay_fixed`), which reruns this replay with two fixes: fixed
policies at the last action now keep their gate (A6 gave up on code that passed its last test in `slow`), and
RESAMPLE stops at the recorded fresh draws (A6 charged a third draw that returned the same code). A7 also adds
the planners with per-round repair rates (E3c); with them the controllers do repair in the `fast` column, so
"they never repair in a paper column" below holds only for the pooled repair rate. Numbers below are A6's, unchanged.

## What and why

Every policy is run through the same saved model outputs: the same first attempts, the same
recorded repair chains and the same fresh draws. The controller's rates are fitted on the
other folds. The questions: which policies do best under each cost column, and does the
give-up action (now available through `repro/adapters/costs.py`, `src/` untouched) change the
post-release result?

What it checks: whether the earlier findings from simulation under the controller's own model
(controller = submit untested at post-release rates; rollback only through a tie; POMDP =
one-step VoI) still hold when outcomes come from real model outputs rather than from the
controller's model. A failure would be a controller that differs from the trivial baselines
and beats them with a CI above 0.

## Setup

- Datasets (no new model calls):
  - `q7`: Q7's 705 first attempts on 235 LCB problems (all difficulties). 155 attempts fail public tests; 148 of them have a `multi_none` repair chain (the other 7 fail public tests but pass all hidden tests, so they never entered the pool).
  - `lcb_post`: F1's 45 post-release medium problems, 3 first attempts each, Q5 `multi_none` chains (2 per failed attempt).
  - `lcb_pre`: F1's 162 pre-release medium problems, Q6 `multi_none` chains (2 per failed attempt).
- Correct = passes public tests in the recording and all private tests on regrade (strict label). Chain code is regraded on private tests and cached (`eval/strict_cache_*.json`).
- One episode per (first attempt, chain sample). A repair returns the next version in the recorded chain. A fresh draw (RESAMPLE) returns one of the problem's other first attempts, in a fixed order, at most 2. A request the recording cannot answer returns the current code unchanged and still costs the action; it is counted as off-chain with a reason.
- Rates fitted on the other 4 of 5 folds (seed 42, Beta(1,1) smoothing): `initial_correct`, `false_pass` (over distinct wrong versions), `repair_success` (repairs of wrong code in the chains), `resample_success` (another first attempt correct, given this one failed public tests). `true_pass` 1; `preserve_correct` left at the default.
- Budget 7 actions, 3 repairs. Cost columns from `repro/adapters/run.py` `COST_COLUMNS`: `fast` (R 100, C_ver 5, give-up allowed), `slow` (R 100, C_ver 90, give-up allowed), `tara` (her costs ×5, no give-up). Exact ties are broken toward the cheaper action in the paper columns (`fast`, `slow`), not in `tara`.
- Baselines: `submit_untested` (submit the first attempt), `test_only` (test it, submit on a pass, otherwise give up; submit in `tara`).
- Utility per problem = mean over its episodes; 95% CIs by bootstrap over problems (B = 1000).

## Command

Run from the repository root (CPU only; about 4 min for q7, 10 min for both LCB sets including regrades):

```bash
.venv/bin/python -m repro.analysis.replay --out repro/experiments/2026-12-04_A6_offline_replay/eval --datasets q7
.venv/bin/python -m repro.analysis.replay --out repro/experiments/2026-12-04_A6_offline_replay/eval --datasets lcb_post lcb_pre
```

## Results

All numbers from `eval/replay_{q7,lcb_post,lcb_pre}.txt` (full tables, every policy and
column, Q7 also split by difficulty). Utility in paper units.

**What the controllers do.** First action from each fold's fitted rates
(one-step VoI / POMDP; the same in every fold unless listed):

| | tara | fast | slow |
|---|---|---|---|
| q7 | submit | test | test; give up in folds 3, 4 |
| lcb_post | submit | test | give up |
| lcb_pre | submit; fold 0 POMDP tests | test | give up; fold 0 tests |

After a test, in the paper columns both controllers submit on a pass and give up on a fail.
They never repair (0.00 model calls per episode in every paper-column row) and never roll back
(0.00 in every row). Their RESAMPLE variants do resample after a failed test in `fast` on q7 and
lcb_pre, and in `tara` on q7 and lcb_pre; in `slow` they behave like the plain controllers. So in 7 of the 9 dataset-by-column cells the POMDP's utility equals a
baseline exactly: `submit_untested` in `tara` (all three datasets), `test_only` in `fast`
(all three), and give-up-everything (0.00) in `slow` on `lcb_post`.

**Post-release (`lcb_post`, 45 problems)**
- `tara`: POMDP = submit untested, −41.11 [−47.78, −33.69]; better than fixed retry by +10.45 [+5.52, +14.53]. Every repairing policy loses to not repairing.
- `fast`: POMDP = test once, 6.85 [0.56, 14.22]; +19.42 [+13.50, +24.50] over fixed retry.
- `slow`: POMDP gives up at the start on every problem, 0.00; test once is −11.78 [−18.89, −5.18].

**Pre-release (`lcb_pre`, 162 problems)**
- `tara`: POMDP 7.46 [0.92, 14.19] vs one-step VoI 8.44 [2.26, 14.82]; POMDP − one-step −0.98 [−1.95, −0.04]. This is the only cell where they differ, and it comes from fold 0 (fitted `repair_success` 0.094, above the about 0.08 at which the POMDP starts testing and repairing). There the POMDP's repairs did worse than submitting.
- `tara`: RESAMPLE variants 9.62 [2.46, 17.15]; POMDP + RESAMPLE − POMDP +2.16 [−0.79, +5.57], not resolved. Restart cutoff 2 − fixed retry +1.42 [+0.15, +3.02]. Fixed rollback − fixed retry −1.52 [−2.60, −0.62].
- `fast`: POMDP = test once, 54.10 [48.13, 60.26]; +3.31 [+0.16, +6.18] over fixed retry. POMDP + RESAMPLE − POMDP −1.43 [−4.64, +2.26].
- `slow`: POMDP gives up in 88.5% of episodes, −1.72 [−3.90, −0.05]; vs test once +1.84 [−0.86, +4.91].

**Q7 (235 problems, all pre-release)**
- `tara`: POMDP = submit untested, 20.78 [15.53, 25.89]. Fixed resample − fixed retry +2.36 [+0.39, +4.32]; restart cutoff 1 − fixed retry +1.78 [+0.62, +3.12]; POMDP + RESAMPLE − POMDP +1.05 [−1.11, +3.23].
- `fast`: POMDP = test once, 65.88 [60.82, 70.76]; +2.29 [+0.30, +4.46] over fixed retry.
- `slow`: POMDP −2.68 [−5.48, −0.12], worse than test once by −1.24 [−2.19, −0.03], because in folds 3 and 4 (lowest fitted `initial_correct` or highest `false_pass`) it gives up without testing.

**Against the earlier findings**
- Rollback: the controllers never roll back in any cell. The free-rollback tie no longer shows up in the paper columns.
- POMDP vs one-step VoI: identical in 8 of 9 cells; in the 9th the POMDP is worse.
- Repairs of passing code: 0 requests in every cell.
- Paper columns: the controllers' gain over the fixed policies (up to +44 in `slow`) comes from giving up or testing once, not from repair, rollback or resampling.

## Checks

- Recording counts (`checks` in each JSON): q7 705 first attempts, 499 correct, 155 public failures, 148 with a chain, 361 chain repairs; lcb_post 135 / 12 / 107 / 104 / 563; lcb_pre 486 / 284 / 162 / 158 / 801. Zero chain versions whose code differs from the pool's (`pool_code_mismatch` 0) and zero versions counted correct without a public pass.
- Fitted rates per fold are close to earlier estimates: lcb_post `repair_success` 0.019–0.027 (A4 p_1 4.3%, later rounds lower), lcb_pre 0.068–0.094.
- Off-chain requests (share of episodes with at least one, per-problem mean; request counts by reason are in the JSONs): POMDP and one-step VoI 0% everywhere except 0.6% in lcb_pre `tara` (10 requests: 6 past the end of a chain, 4 revisits of an earlier version). Fixed retry and the restart policies 1–4%. Fixed rollback 15% (q7), 63% (lcb_post), 22% (lcb_pre), almost all repairs after a rollback. RESAMPLE policies, when they resample, 14% (q7), 67% (lcb_post), 23% (lcb_pre), all from running out of the 2 recorded fresh draws.
- Wrapper: `repro/tests/test_costs.py` checks decision-grid equality with the cost patch applied to a scratch copy, and identity with her controller under her priors. `repro/tests/test_replay.py` covers the replay agent. Full suite: 192 passed.

## Caveats

- Fixed rollback rows are not usable: 15% (q7) to 63% (lcb_post) of its episodes ask for a repair after a rollback, which no recording contains (39% on q7 hard problems). Off-chain requests return unchanged code at full cost, so those rows are biased down.
- RESAMPLE rows are capped at 2 fresh draws per episode. With more draws they could do better; the cap binds in 14–67% of episodes.
- Q7 is entirely pre-release (0 of 235 problems after 2024-11-12), so Q7 shows what happens on seen problems only. Only `lcb_post` (45 problems) is uncontaminated, and its CIs are 13–20 units wide.
- The repair chains stop on a public pass and use `multi_none` (code-only feedback). Policies are scored on what this model did under that prompt, at temperature 0.7.
- One rate set per fold for all problems. The controller has no per-problem information beyond test results, so a fold's fitted rates decide its first action for every problem in that fold. Several cells sit close to a threshold (fold-dependent decisions in q7 `slow`, lcb_pre `slow`, lcb_pre `tara`).
- About 15 policies compared per cell, so a single CI just excluding 0 is weak evidence.

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `code.diff` | uncommitted and untracked code at run time, against `933a102` |
| `eval/replay_{q7,lcb_post,lcb_pre}.txt` | tables: utility, correct, gave up, calls, tests, rollbacks, off-chain, paired differences |
| `eval/replay_{q7,lcb_post,lcb_pre}.json` | same plus fitted rates per fold, recording checks, off-chain reasons |
| `eval/replay_{q7,lcb_post,lcb_pre}.png` | utility by policy with CIs, one panel per cost column |
| `eval/strict_cache_*.json` | private-test regrade of chain code, keyed by sha256 of problem id and code |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

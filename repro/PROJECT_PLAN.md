# Project plan: POMDP failure recovery for coding agents

Dec 2, 2026. Replaces the Nov 10 brainstorm as the working plan. Experiment details and
results go in `EXPERIMENT_LOG.md`; this file says what we are building and why.

## Claim

We extend Papamarkou et al. (2026), "Bayesian Control for Coding Agents", rather than
build a new pipeline. Their controller keeps a belief over "this candidate is correct",
updates it with critic likelihoods (public tests, syntax, LLM judge), and chooses among
calling a critic, refining, verifying and stopping. Their 3-step dynamic-programming
version models refinement with a 2×2 transition matrix (p01: a refinement fixes wrong
code; p10: it breaks correct code) estimated from refinement trajectories.

Tara's POMDP has the same core, and her four fitted rates are the paper's quantities:

| Tara's rate (`src/fit_real_model.py`) | Paper's quantity |
|---|---|
| `initial_correct` | prior P(Y=1) |
| `false_pass`, `true_pass` | public-test critic likelihoods P(pass \| Y=0), P(pass \| Y=1) |
| `repair_success` | p01 |
| `preserve_correct` | 1 − p10 |

What hers adds is ROLLBACK to the first version, with a belief over both the original and
the current version, and repairs that see the failing test's output rather than a bare
refinement prompt. Our contribution, relative to the paper, is that extension (and later
restarts and a failure-cause variable), evaluated on the same problems, model and grader
as our replication of their baselines, so every result is a difference from a cited
baseline. Because the training trajectories contain exactly the (Y_t, Y_t+1) pairs the
paper fits its matrix from, we can also fit the paper's own controllers from them.

## One project, two code bases, one adapter

| Piece | Code | Owner | What it gives the paper |
|---|---|---|---|
| Baseline replication | `repro/` (paper code copied verbatim in `repro/paper_code/`) | Iris | Papamarkou's LCB-medium setting and heuristic baselines (Table 7 row); prior and critic likelihoods |
| Recovery pipeline | `src/` | Tara | Generate / test / debug / rollback loop, fitted transition rates, fixed-retry, one-step VoI and POMDP controllers |
| Adapter | `repro/adapters/` | shared | Runs `src/` on the baseline's problems, split, grader and model server; no edits to `src/` |

Everything below assumes this shared setup, frozen as of today:

| Setting | Value |
|---|---|
| Problems (recovery, E1–E5) | LiveCodeBench LeetCode, releases v1–v6, all difficulties, dated after Qwen2.5-Coder-32B's release (2024-11-12): 103 problems (28 easy, 45 medium, 30 hard), snapshot `0fe84c39…`. `prepare --dataset lcb_post` (default) |
| Problems (replication, E0) | The paper's LCB-medium set, 207 problems, for the Table 7 comparison; its 45 post-release problems are reported separately too |
| Split | Paper's `split_one_generator` (seed 42, 75% train). Post-release set: 77 train / 26 held-out; LCB-medium: 155 / 52. Policies are reported on the held-out cohort; the recovery model is fitted on train only. A baseline run on the post-release set (`lcb_baseline.py --n 103 --difficulty all --released-after 2024-11-12`) gets the same 26 held-out problems |
| Model | Qwen2.5-Coder-32B-Instruct bf16 on vLLM (snapshot `381fc969…`), temperature 0.7, 4000 max tokens |
| Prompt | Paper's `build_prompt` for every first generation; repair prompt follows the paper's Reflexion layout with public-test feedback |
| Grader | `repro/lcb/grader.py`: the paper's functional test runner with test inputs via file instead of argv (D5), 5 s per test, with LiveCodeBench's import header (D3) |
| Public tests (the agent sees these) | The problem's 2–4 statement examples |
| Hidden tests | First 12 private tests (paper's cap) |
| Other datasets | Tara's MBPP subset (20 train / 20 eval) and smoke fixtures run through the same adapter (`prepare --dataset mbpp|fixtures`) with her prompts and runner; secondary results only, since MBPP is old, easy for a 32B model, and its tests are public |
| Compute | Modal, 1× A100-80GB (`repro/modal/lcb_baseline.py`, `repro/modal/recovery.py`); FarmShare as fallback |

### Correctness: two definitions, report both

Primary label for our results: "passes public AND hidden tests" (Tara's definition,
stricter: on S2, 3/60 candidates pass hidden but fail a public example, D4). The paper's
"passes the hidden tests" is reported alongside, and is the one used when comparing
with the paper's Table 7. `heuristics.py --label strict|hidden`; the pipeline writes
both (`heuristics_strict.json`, `heuristics.json`).

Side effect to state in the paper: under the strict label a correct candidate always
passes the public tests, so the public-test critic has no false negatives by definition.
γ_test rises (S2: +0.51 → +0.69) and public-test gating looks better than under the
paper's label. Tara's fitter already fixes P(public pass | correct) = 1 for this reason.

Every choice made when joining the two setups (problems, split, prompts, grader, label,
costs, ASK) is recorded with its reason and status in `INTEGRATION.md`.

### Costs: one currency (proposed, needs Tara)

The paper prices critics as cheap and the oracle verifier as expensive (C_gen=10,
C_test=1 or 2, C_ver=5 or 90, R=100, give up = 0). Tara prices testing as cheap and human
help as expensive (test 0.4, debug 0.9, rollback 0.55, ask 1.3, terminal value
20·P − 10). These agree: her terminal value is the paper's verify value R·P − C_ver with
C_ver/R = 0.5, so her setting is the paper's model at an intermediate oracle cost (C_ver
= 50 on the paper's scale, between fast 5 and slow 90). Her ask has no paper counterpart.

Proposal (`INTEGRATION.md` I12–I15, section 3): in the joint comparison every method
uses the paper's vectors (test = C_test, repair = C_gen, submit = verify), Tara's
controller gets a give-up action, rollback is priced near zero and swept, and her own
vector is reported as the C_ver = 50 point of the sweep. This needs `Priors` and
`value()` in `src/real_policies.py` to take R and C_ver, keeping her defaults, so it
needs Tara's agreement.

## Lineages and baselines

| Lineage | Source | Status | Role |
|---|---|---|---|
| Verify / Bayesian control | Papamarkou et al. 2026 | Heuristics replicated (always-verify, best-of-3, syntax and public-test gates, fixed pipeline); paper's greedy and 3-step Bayesian controllers not yet reimplemented (their transition matrix can be fitted from our recovery training trajectories) | Main baseline |
| Repair with feedback | Self-Refine / Reflexion, as implemented in the paper repo (`iter/refine.py`, LCB mode) | Not run | Iterative baselines in the paper's Table 7 (SR −16.0, Rfx −16.4) |
| Restart | Luby, Sinclair & Zuckerman 1993; Debugging Decay Index | Not built | Fixed-cutoff and Luby restart schedules over debug rounds; needs a RESAMPLE action |
| Learned policy | PPO | Not built (E7) | Upper reference for what a trained policy gets from the same fitted model, and its compute cost |
| Confidence calibration | Model's stated confidence vs outcomes | Not built (E8b) | The proposal's "model calibration" uncertainty source; a confidence-threshold baseline |
| Ask | Dong et al. 2026 (VoI); HumanEvalComm | Planned (E6) | ASK exists in Tara's controller (simulated hint helper) but is off in E0–E5: the paper has no help action and LCB has no hints. Our extension beyond the paper (`INTEGRATION.md` I16, section 4); benchmark HumanEvalComm (I17) |

## Data flow

1. Baseline: 3 independent candidates per problem → replay of every heuristic policy

   (`repro/lcb/generate.py`, `repro/baselines/heuristics.py`).
2. Recovery training: for each of the 77 train problems, one generation, up to 3 repairs

   while public tests fail, plus checkpoint probes (fresh repairs from saved versions,
    including passing code, to measure how often a repair breaks correct code). Graded
    offline after all model calls stop (`python -m repro.adapters.run collect`).
3. Fit: four rates with Beta smoothing (initial correctness, repair success, keeping

   correct code correct, public-test false pass), with support checks (`run fit`).
4. Recovery evaluation: each policy runs live on the 26 held-out problems from one

   shared first generation per problem (`run evaluate`, then `src/summarize_real.py`).

Unlike the paper, step 4 is live, not replay. Policies are paired by a shared first
generation and seeds, but each policy's repairs are fresh calls.

## Experiments, in build order

**Scope (decided 12-05 21:50, Iris): E2, E5 and E7 are mandatory; E8 is optional (maybe), after those.** E0 and E1 are done (E1 `pilot`). E3, E4 and E6 are unchanged here; E1's ablations and the HumanEvalComm set cover parts of them.

Each step reuses the previous one's outputs, so stopping early still leaves a complete story.

| # | Experiment | Needs | Status |
|---|---|---|---|
| E0 | Baseline replication: our LCB-medium row vs paper Table 7 (fast oracle), held-out cohort; plus the 45-problem post-release subset | Full 207-problem run | F1 regraded with the shared grader (D5): train prior 0.4839, exactly the paper's fit; γ_syn, γ_test and the three comparable Table 7 deltas inside our 95% CIs; p1 = P(public pass | correct) differs (0.991 [0.980, 0.996] vs 0.956), cause unknown. **Done (12-04)**: audited by Megha Prasad 12-03, numbers match the saved outputs. F1's folder stays `pilot` only because its generation ran from uncommitted code |
| E1 | **Redefined 12-05 (Iris; Tara and the team to confirm): one live protocol on every dataset, all actions available together, reported per dataset and never pooled.** Datasets (decided 12-05 14:36, LCB revised 16:48): HumanEvalComm, 157 problems, and LCB LeetCode v1-v6, all difficulties, as two task sets: `lcb_user`, the 265 problems (162 pre-release, 103 post-release) that have hidden tests beyond the 12 graded ones, and `lcb_no_user`, the other 179 (LiveCodeBench's first release, all pre-release), run only if wanted; 5-fold cross-fitting over problems, so every problem is run live with rates from the other folds. Strata fixed before the run, for reporting only: LCB by release date and difficulty, HumanEvalComm by description category. Actions: submit, test, repair, rollback, fresh attempt, ask (HumanEvalComm and `lcb_user`; on LCB the user knows up to 5 hidden tests that are never graded, so its answers cannot leak the grading tests; 12-05 14:53, revised 16:48), give up. Policies, the same list everywhere: rules `submit_untested`, `test_only`, `fixed_retry`, `fixed_escalation`, `always_ask`, `fixed_resample`; planners `one_step_voi`, `pomdp`, the POMDP without ask, without the fresh attempt and without rollback, and `pomdp_constant` (her model). Policies share model calls through a tape, so they are compared on the same draws. Primary comparison: POMDP minus the best rule chosen on the other folds, utility, at each G. Fixed everywhere: model and decoding, 7 actions, 3 model calls after the first, 3 repeats, one cost column with give-up worth −G at G = 0, 25, 50 (50 = no give-up; A16), one human cost (1.3), rates measured on that dataset's other folds (one set per dataset, not per stratum), bootstrap over problems, policies paired within a run. Was: fixed retry vs one-step VoI vs POMDP on the post-release set only. Why: until now each action was studied on a different problem set and only ask has run live (thread 4, 12-05 14:05). The HumanEvalComm stratum replaces E6's live runs; E3, E4 and E7 read its trajectories | Modal credits; Tara's agreement to the modelling changes (thread 4, 12-05 16:16) | **Ran 12-05 (R5, `pilot`): HumanEvalComm and `lcb_user`, every task, 3 repeats, G = 0, 25, 50.** Primary (POMDP minus the best rule chosen on the other folds): HumanEvalComm +1.7 [0.9, 2.5] at G = 25, ties elsewhere; `lcb_user` 0.0 at every G. Open: audit, Tara's agreement to the modelling changes, `lcb_no_user` (not run). Thread 4, 12-05 21:10; `experiments/2026-12-05_R5_e1_full_32b/` |
| E2 | Joint table: Papamarkou heuristics (from a baseline run on the 103 post-release problems), the paper's greedy and 3-step Bayesian controllers (fitted from the same training trajectories), and Tara's controllers, on the same 26 problems, same costs, hidden-only Y, bootstrap CIs by problem. The POMDP-vs-3-step comparison isolates what rollback adds | E0, E1, cost decision, paper controllers reimplemented | **Mandatory (decided 12-05 21:50).** Done as pilot on E1's task sets (A22, 12-06): rules rescored and planners replayed from R5's tape (no new calls), the paper's methods on R5's first attempts; three cost columns (Tara's, paper fast, paper slow) × G. POMDP minus best fixed rule: +1.7 [0.9, 2.5] (Tara's, G = 25) and up to +2.9 on HumanEvalComm, 0 on LCB; the paper's greedy and 3-step DP never above the POMDP (−6.2 and −6.7 at Tara's G = 25) |
| E3 | Repair dynamics: (a) repair-budget sweep, max repairs 1, 2, 3; (b) repair success and breakage by attempt number (p01, p10 per attempt; "debugging decays") from the E1 trajectories; (c) if success decays, give the POMDP attempt-dependent rates and re-evaluate | E1 | (b) done on R5 as A18 (12-05, `pilot` with R5): plain repair falls with the round (HumanEvalComm 18 → 5 → 3%), but on the same problems later repairs do about as well as a first one, so the fall is in which problems are left; repair after asking falls for another reason (same problems: 6% vs 24%). Breakage: repairs of passing correct code keep it correct 96% (HumanEvalComm), 87% (LCB). (c) is in R5 (`pomdp` vs `pomdp_constant`). (a) not run |
| E4 | Restart: add RESAMPLE; fixed-cutoff and Luby schedules; sanity check that the POMDP recovers the fixed-cutoff policy when public tests are perfect | RESAMPLE: wrapper `repro/adapters/resample.py` (done 12-04, `src/` unchanged); q estimated from train failures | Code ready; design on hold pending a reading pass (12-04: constant q ignores what failures say about the problem; on HumanEvalComm a fresh attempt is the worst recovery, 4.3%). No owner (`EXPERIMENT_LOG.md` thread 4, 12-04 15:15). Offline: on pre-release medium a fresh sample beats a third repair by +7.9 [+3.3, +13.7] points; no difference post-release |
| E5 | Cost sweeps: regime map of which policy wins as C_ver and C_gen vary (the paper's main figure style) | E2 | **Mandatory (decided 12-05 21:50).** Done as pilot on R5's measured outcomes (A23, 12-06): C_ver 5 to 90 × C_gen 1 to 20 × G; planners bounded where they leave the tape (C_gen = 1 only). POMDP above best fixed rule in 5/9/10 of 28 HumanEvalComm cells (G 0/25/50), none on LCB, below in none |
| E6 | ASK: human help as a priced action, C_human swept against C_ver, on problems with real hints: HumanEvalComm (decided 12-03, I17), whose descriptions are deliberately ambiguous, incomplete or inconsistent, with HumanEval+ tests and the original description as the user's answer; hint dynamics measured on its train split (Q8). Baselines: never ask, always ask, Tara's fixed escalation (ask after a failed repair). Optional: a delayed or unavailable helper. Prediction: asking pays only when C_human is small relative to C_ver and repairs alone fail | E2's cost currency, a benchmark with hints, hint-dynamics fitting | Pilots Q1–Q4 done (12-02/03): on intact post-release LCB no hint or dialogue tried raises repair success, and the 32B rarely asks on its own, so E6 with measured rates gives "never ask". Benchmark decided 12-03: HumanEvalComm (`repro/ask/HEC_SPEC.md`). Q8 (12-04, train split, run at T = 0.2 by mistake; rerun at 0.7 pending): the user's answer raised repair success on damaged descriptions from 18.3% to 64.9% (+46.6 [36.5, 57.1], bar 6.5), mostly on problems within reach. Full E6 (controllers on the eval split) after E5 |
| E7 | RL comparison: PPO trained in the fitted POMDP as a simulator (Tara's simulator with E1's fitted rates), then run live on the 26 held-out problems next to the POMDP. Report correctness, utility, and the compute each needs (PPO training vs POMDP planning). Question from the proposal: does the POMDP get close to PPO with far less compute? | E1 fit; a gym-style wrapper around the fitted model | **Mandatory (decided 12-05 21:50).** Code ready 12-04 (`repro/rl/`, `repro/analysis/replay_ppo.py`); smoke runs only. The 12-04 plan (thread 6, 21:35) replays A7's recordings, where repair barely works; it is now a pipeline check. Main run to be redefined on E1: PPO trained in E1's fitted model per fold and price, compared with E1's POMDP on the same task sets. Open: scored offline on R5's tape (only where PPO's actions stay on it) or live (Modal). Convergence check (A19, 12-05 23:17) fails: default PPO learns "submit untested" on `lcb_pre` (−3.8 vs the POMDP) even at 1M steps; needs tuning that passes the check first. Training 200k steps ≈ 40 s; POMDP planning ≈ 1.3 ms per episode from an empty cache. **On E1's model (A24, 12-06 21:26): PPO in `repro/rl/e1_env.py`, settings selected by its own mean return (discount 1.0, entropy 0.05, 1M steps); HumanEvalComm fold 0, G = 25: 2 of 3 seeds below the POMDP (−0.84, −1.51), one equal, all above every rule. In-model, 1 of 30 settings; held-out comparison not done** |
| E8 | Richer observations: (a) fraction of public tests passed instead of pass/fail; (b) the model's stated confidence as a critic, calibrated on train (reliability diagram, γ like the other critics), and a confidence-threshold baseline; (c) tests the agent writes itself as a critic, whose errors can share the code's mistakes | E1 | **Maybe (decided 12-05 21:50); after E2, E5, E7.** (a) needs no new model calls. R5 adds a reason: 22 to 30% of wrong first attempts pass the visible tests and no policy recovers any of them, because no action adds evidence after a pass (thread 4, 12-05 21:10) |
| Stretch | Failure-cause variable (bug vs wrong approach vs misunderstood spec), Self-Refine/Reflexion from the paper repo, ClassEval | — | Cut first if short on time |

Metrics for every comparison: hidden-test pass rate (and public AND hidden); mean utility
under the paper's cost vector; Δ vs always-verify with paired bootstrap CIs; model calls
and tokens; repairs and rollbacks; recovery rate (solved after a first failed test).

## Known issues

| Issue | Why it matters | Handling |
|---|---|---|
| Contamination | LCB-medium dates run 2023-05 to 2025-03; only 45 of the 207 are dated after Qwen2.5-Coder-32B's release (2024-11-12) | Recovery experiments use only post-release problems (all difficulties, 103). E0 keeps the 207 for comparability with the paper and reports the 45 separately |
| **Grader depends on the OS** (explains the F1 prior gap) | The paper's runner passes functional-test arguments via argv. Linux rejects > 128 KB (100/207 LCB-medium problems have such a test), macOS > ~1 MB (49/207); the error counts as a failed test. F1 prior: 0.24 Linux, 0.36 macOS, 0.488 with arguments via file; the paper's 0.484 is reproduced only by the last (train fit 0.4839, exact). Affects the baseline and the recovery adapter, and results differ between teammates' machines | Fixed by D5 (adopted 12-02 20:50): everyone grades with `repro/lcb/grader.py`, inputs via file. Records graded before carry no `grader` field and must be regraded before use (`EXPERIMENT_LOG.md` thread 3, 20:40 and 20:50) |
| Low prior on post-release problems | F1 with the shared grader: 0.117 [0.051, 0.204] on the 45 post-release medium problems vs 0.592 on the 162 earlier ones (under the old argv grading: 0.08 vs 0.28) | Recovery runs will see few first-try successes; check repair-success support in the fit before evaluating |
| p1 differs from the paper (F1) | P(public pass \| correct) 0.991 [0.980, 0.996] vs the paper's 0.956: 9 of their 225 correct candidates fail a public test, 1 of ours. γ_test (0.826 [0.764, 0.891] vs 0.766) and p0 are within our CIs. Not the import header, not grading load; their records are private | Logged (thread 3, 21:15). Small effect on the heuristics; the paper's Bayesian controllers in E2 use p1 directly, so use our fitted values and state the difference |
| 26 held-out problems | Wide confidence intervals | Bootstrap by problem; repeats with new seeds if compute allows. Mixed difficulty: report per difficulty where counts allow |
| Live evaluation | Policies cannot share repair outputs, unlike the paper's replay | Shared first generation and seeds; report realized calls, not only caps |
| Checkpoint probes are correlated | Several probes per problem are not independent problems | Tara's fitter counts them separately and enforces per-problem support |
| Binary correctness model | No failure cause: debug decay and wrong-approach failures look alike | Stated limitation unless the stretch item is reached |
| Different repair prompts | The paper fits p01/p10 from Self-Refine/Reflexion-style refinement; ours repairs from public-test output | Report our fitted p01/p10 next to the paper's; the difference is part of what we change |
| Two correctness labels | Results can differ by definition | Hidden-only for comparisons with the paper; both reported |
| Grader timeouts under load | 5 s per test with many parallel workers | Baseline regrades with fewer workers and diffs; the recovery fitter refuses runs where offline grading disagrees with collected public results |

## Coverage of the original proposal and the progress report

The original proposal ("POMDP-Based Failure Recovery and Human Intervention in AI
Coding Agents") and the progress report we submitted are older than this plan. This
table checks that every promise in them is covered, changed with a reason, or dropped
with a reason. Keep it current: the final report is judged against these documents.

| Item from the old documents | Where it is now | Status |
|---|---|---|
| Choose between debugging, reverting to a checkpoint, and asking a human | Debug and rollback: Tara's controllers (E1). Ask: E6 | Covered; ask planned |
| Start a new approach instead of reverting | RESAMPLE action and restart schedules (E4) | Planned |
| Beat fixed retry and fixed escalation; higher completion and expected reward | Fixed retry in E1; fixed escalation in E6 (it needs ask); utility and completion in every comparison | Covered |
| "Small open-source model" | Qwen2.5-Coder-32B-Instruct (the paper's model, so we can compare); 7B for smoke runs | Changed: 32B, to match the cited baseline |
| LiveCodeBench | Post-release LeetCode problems (recovery), LCB-medium (replication) | Covered |
| HumanEvalComm (ambiguous specs) | E6, the benchmark for ask (`INTEGRATION.md` I17, `repro/ask/HEC_SPEC.md`); task files `prepare --dataset humanevalcomm` | Adopted 12-03; Q8 at T = 0.2 (12-04), superseded by Q9 at T = 0.7 (12-04): realistic user +17.7 [11.5, 24.3] points, above the 6.5 bar; whole description +49.3 |
| ClassEval | Not planned: class-level tasks need a different harness | Dropped to stretch |
| Why sequential: a failed debug is evidence of a deeper problem; debugging decays with attempts | Belief update after failed tests (E1); attempt-dependent repair rates (E3b, E3c) | Covered by E3 |
| State: is the code correct | Belief over correctness | Covered |
| State: why the code fails (bug, wrong approach, misunderstood spec) | Failure-cause variable (stretch); misunderstood spec is what ask addresses (E6) | Partly; stretch |
| State: history, earlier versions, effort spent | Tara's belief over original and current version; repair counter | Covered |
| State: is the user available | Optional delayed or unavailable helper in E6 | Planned, optional |
| Actions: submit, test, debug, revert, new approach, ask | All of them (E1, E4, E6) | Covered across experiments |
| Transitions: a fix helps, does nothing, or breaks code | p01 and p10 (`repair_success`, `preserve_correct`) | Covered |
| Transitions depend on the cause and on attempts so far | Attempts: E3. Cause: stretch | Partly |
| Asking resolves what the agent cannot, possibly with delay | E6 (hint dynamics fitted; optional delay) | Planned |
| Correctness = hidden tests the agent never sees | Hidden tests; strict label adds the public tests (`INTEGRATION.md` I8) | Covered |
| Observation: tests the agent writes itself (can share its mistakes) | We use the problem's public examples, as the paper does; self-written tests are E8c | Changed; optional extension |
| Observation: error messages and how failures change across debug passes | Error output goes into the repair prompt. The belief uses pass/fail only; pass fraction is E8a | Partly |
| Observation: the model's own, possibly miscalibrated, confidence | E8b (confidence critic with calibration); the LLM-judge critic was dropped (D1), which is a different signal | Planned, optional |
| Observation: the user's answers | E6 | Planned |
| Rewards: + for correct, − for incorrect; compute, time, developer attention | Paper's reward and cost vectors; C_human in E6 (`INTEGRATION.md` section 3) | Covered |
| Uncertainty: correctness, test reliability, debug outcomes, rollback | Prior, `false_pass`, p01 and p10, Tara's rollback belief | Covered |
| Uncertainty: model calibration | E8b | Planned, optional |
| Heuristics: confidence threshold, never ask, always ask, always test, fixed debugging | Paper heuristics (always verify, gates) in E0 and E2; fixed retry and rollback in E1; never and always ask in E6; confidence threshold in E8b | Covered across experiments |
| One-step VoI baseline | Tara's `one_step_voi` (E1) | Covered |
| POMDP "plus possible scaling" | Tara's POMDP (depth-limited search); scaling with horizon untested | Partly |
| RL (PPO); "similar results to PPO with much less compute" | E7 | Planned (was stretch; promoted because the progress report promises it) |
| Metrics: correctness, number of tests and debug attempts, time and compute, recovery from failed fixes | All in the metrics list above (realized calls, tokens, API seconds, recovery rate) | Covered |
| Progress report: "reproduced the heuristic baseline results from Papamarkou et al." | F1 with the shared grader (D5): prior 0.4839, exactly the paper's fit; Table 7 deltas within our CIs. The progress report was written before this; it holds now, with the grader fix stated as a deviation | Covered, pending the D5 regrade and an audit |
| Progress report: collect debugging trajectories with versions, test results, repairs (week 7) | E1 collection (Tara's collector records all of these) | Ready for Modal |
| Progress report: define the POMDP and fit it from trajectories (week 8) | Tara's controller and fitter; fit on E1 training runs | Built; fit pending E1 |
| Progress report: POMDP vs heuristics, one-step VoI and RL; rollback if time permits (week 9) | E1, E2, E7; rollback is already built | Planned |
| Progress report: analysis, figures, report (week 10) | E5 regime maps, E2 joint table, run folders' plots | Planned |
| Progress report question: CS238 compute | We run on Modal (A100-80GB) and FarmShare | Answered for now |
| Progress report question: making our own data rigorously | Avoided for E6 by using a published benchmark (HumanEvalComm); hints are its original descriptions, fixed before any model output; held-out split by problem; contamination handled by an `original` placebo and strata (`repro/ask/HEC_SPEC.md` section 4) | Addressed for E6 |

Rough timeline against the progress report: week 7 = E1 collection on Modal; week 8 =
E1 fit and evaluation, E3b; week 9 = E2 joint table, E7 PPO, E4 if time; week 10 = E5
figures and the report. E6 (ask) and E8 come after, as time allows.

## Next steps

1. ~~Finish E0~~ Done 12-04 (audited 12-03). Regrade or rerun R0–R2 with the shared grader if their numbers are needed.
2. E1 ran 12-05 (R5, `pilot`; thread 4, 21:10). Next: audit R5 and Tara's agreement to the modelling changes; `lcb_no_user` only if wanted.
3. Mandatory (12-05 21:50): E2 (joint table, A22 pilot), E5 (regime map with measured rates, A23 pilot), E7 (PPO), each redefined on E1's task sets (Handoff table). Optional: E8. Then the report around R5 (`paper/report.tex` predates E1).
4. The paper's Bayesian controllers (greedy, 3-step) are done offline on F1 (A1, 12-03): none resolved against always-verify. Their rows go into E2's joint table. E4 (RESAMPLE + restart baselines) is on hold until its design is settled (see the E4 row).
5. E6: Q9 (T = 0.7, 12-04) measured the train-split rates: after a visible failure, plain repair fixes 17.7%, repair with a realistic user's answers 35.4% (+17.7 [11.5, 24.3], above the 6.5 bar), with the whole description 67.0%. Counting the agent's question call (one model call), asking is worth +1.3 at human cost 1.3 and stops paying above a human cost of about 2.6. The 35.4% comes from a simulated user (the same 32B, shown the original description), so it is optimistic: sweep P(fixed after asking) from 0.354 down to 0.177 jointly with C_human. Open question, a different or degraded user, or a small human check (`EXPERIMENT_LOG.md` 2026-12-04 15:25). A5 (12-04, no model calls): the controller's choice flips inside that range for any human cost from 0 to about 3 (with the question call), including the default 1.3, so user realism matters. Next: Tara's controllers on the 39 eval problems with Q9's rates, sweeping `human_reliability` and C_human against C_ver (`repro/ask/HEC_SPEC.md`).
   - **Decision needed before E6 (team):** to report E6 at Tara's default human cost, either (a) run the human check: we answer about 30 of the agent's clarifying questions ourselves, blind (from memory of the original description, without the simulator's answers), then about 30 repairs on Modal (small, needs a go-ahead), and compare repair success with the simulator's; or (b) skip it and report E6 as a threshold curve (asks iff C_human < 20 × (P(fixed after asking) − 0.177)), stating how helpful real users would have to be. (a) is the stronger claim. See A5 `results.md`.
   - **Extension for E6 with real model calls:** Tara's runner's `ask` (`src/run_real.py`) hands over `human_hint`, which on HumanEvalComm is the whole original description, matching Q8's whole-description condition (0.670). To also run Q9's realistic user (0.354), add it as a wrapper in `repro/adapters/` (as `resample.py` does for RESAMPLE; `src/` unchanged) and report both. Built 12-04: `repro/adapters/realistic_user.py`, wired into `run.py evaluate` as `--ask-user realistic` (required for E6, with `--ask-success 0.354`; the default `hint` is her runner's whole-description hint), tested end to end. Launcher `repro/modal/recovery.py::e6_main` and the `always_ask` baseline added 12-04 17:19; still needed: a way to give the controller Q9's measured rates.
   - Her model, like her runner, keeps the answer for every later repair, so the controller may repair first and ask later; that is intended. Unmeasured: the success rate of the 2nd and 3rd repairs after asking (her model uses the first-repair rate, 0.354, for all). E6's real runs will show it; E3's attempt-number analysis applies.
6. Tara: measured plain-repair success is 0.18 on HumanEvalComm and 0.05–0.16 on LCB (Q2, Q6, Q9), against the controller's default `repair_success` 0.40; use measured rates in the LCB experiments (`INTEGRATION.md` section 4). For E6: P(fixed after asking) is 0.354, already averaged over good and bad answers, so set `helpful_repair` 0.354 with `human_reliability` 1 (or 0.405 with her defaults 0.75 / 0.20), not 0.354 with 0.75.

## Handoff: open work (updated 12-05 21:50)

Each item: what is left, what it needs, where the details are. GPU runs use Iris's Modal
credits; ask her before launching.

**Scope (12-05 21:50): E2, E5 and E7 are mandatory; E8 is optional.** E1 has run (R5,
`pilot`); the mandatory items build on it.

The 12-04 repair item is superseded by E1's design: results are per task set, and R5 reports
LCB's low repair rate (first plain repair 5%, after asking 6% on `lcb_user`) as a finding,
where the planner correctly takes no recovery action (thread 4, 12-05 21:10).

| Item | State | Needs from whoever picks it up | Details |
|---|---|---|---|
| Repair rate (12-04) | Superseded by E1 (R5) | Nothing | thread 6, 12-04 21:41; thread 4, 12-05 21:10 |
| E1 (R5) | **Ran 12-05, `pilot`.** HumanEvalComm and `lcb_user`; `lcb_no_user` not run | Audit of R5; Tara: agree to the modelling changes (thread 4, 12-05 16:16) and the restored belief; decide whether to run `lcb_no_user` | `experiments/2026-12-05_R5_e1_full_32b/`; thread 4, 12-05 21:10 |
| E6 (ask): live runs Q12, Q13 | **Iris; not up for handoff.** Both done as `pilot` (12-05). Q12: the planners ask when predicted but lose to "ask at the first failure" because they repair code that passes. Q13 (corrected planners; cut off at 89–97% when Modal credits ran out): that mistake is gone, and the POMDP matches but does not beat the best fixed rule at any human cost | Tara: confirm the restored belief when a repair returns an earlier version (`repro/adapters/realistic_user.py`). Modal has no credits left; any GPU run needs credits or a payment method | `experiments/2026-12-04_Q12_e6_hec_eval_32b/results.md`, `experiments/2026-12-05_Q13_e6_hec_eval_rounds_32b/results.md`; thread 7, 12-05 01:20, 13:30, 13:38 |
| E6 (ask): how to report it | Open, team decision; needs no run | Decide: (1) report "the planner asks when the model says to and matches the best fixed rule at each price, without beating it" (Iris's proposal, thread 7, 12-05 13:38), and (2) a small human check of the simulated user, or the threshold curve only (A5, A11) | `ask/HEC_SPEC.md` 5b; Next steps 5; thread 7, 12-05 13:38 |
| **E5 regime map (mandatory)** | `pilot` on R5's measured outcomes (A23): no cell where the POMDP is below the best fixed rule; gains only on HumanEvalComm at cheap calls | Audit; Tara to review the cost grid and the replay of her planners (`repro/analysis/cost_replay.py`) | `experiments/2026-12-06_A23_e5_regime_map/`; thread 6, 12-06 21:18 |
| **E7 PPO (mandatory)** | Code ready, smoke only; the 12-04 plan on A7's recordings is now a pipeline check | An owner; redefine the main run on E1 (train in E1's fitted model per fold and price, compare with E1's POMDP on the same task sets); decide offline scoring on R5's tape vs live; run A24's protocol on the other 29 settings and the `history` observation; held-out comparison (needs R5's tape or a live run); fair compute timing (planner with a cold cache) | E7 row; `repro/rl/`; thread 6, 12-04 21:35 |
| E4 (restart) | Code ready, design on hold | An owner; decide how q (fresh-attempt success) is set, constant vs dependent on what failures show; launcher flags (`--costs`, `--resample-success`) in `modal/recovery.py` | E4 row; thread 4, 12-04 15:15 |
| Q10 (later HumanEvalComm rounds) and A12 on it | **Iris; not up for handoff.** Q10 done 12-04 22:27, A12 rerun done, ask replay on Q10's paths done (A13, 12-05). Open: planner vs planner needs repairs of visibly-passing code recorded | Nothing | `experiments/2026-12-04_Q10_hec_rounds_32b/results.md`, `experiments/2026-12-05_A13_hec_rounds_replay/results.md`; thread 6, 21:37, 22:38, 12-05 00:33 |
| A12 follow-up: correlated false passes | Not started; CPU only, about half a day, no GPU | A12's latent-type model assumes visible passes are independent within a problem; they are not (a wrong attempt's sibling also passes falsely 89% of the time on HumanEvalComm, 75–78% on LCB, against pooled 20–28%). Add a problem-level false-pass term to `repro/adapters/latent_type.py` (e.g. a per-type phi, or a third "passes but wrong" type), keep the 10 tests passing plus a simulation test for the new term, rerun `repro.analysis.replay_latent` into a new A-run. Pass: held-out likelihood improves and `latent_2_siblings_free` no longer loses in HumanEvalComm `slow` (A12: −5.94 [−9.59, −2.95]) | `experiments/2026-12-04_A12_latent_type_replay/results.md`, Checks; thread 6, 21:37 |
| A12 follow-up: sensitivity to model size | Not started; CPU only, about an hour | Rerun A12 with 3 types and with 3 repair rates per type (`LATENT` and `N_RATES` in `repro/analysis/replay_latent.py`; add them as CLI flags, default unchanged). Report held-out likelihood and the paired utility differences next to A12's; the claim to test is "knowing the type changes the best action on few episodes" | same |
| **E2 joint table (mandatory)** | `pilot` (A22): on E1's task sets, three cost columns, from R5's tape without new calls | Audit; Tara to confirm the cost columns and the replay of her planners | `experiments/2026-12-06_A22_e2_joint_table/`; thread 6, 12-06 21:18 |
| Review checks on E1 (A27) | `pilot`, CPU only: the POMDP ties a cross-validated family of 21 simple rules at R5's costs, plays one of them exactly at HumanEvalComm G = 25, and loses on LCB with pooled rates. With blind-submit rules added (35), it also ties at every paper cost point; on E5's map it keeps +1 to +2 only at C_gen = 1. A28 (synthetic, 5 folds): better repair and asking give at most about 2 points, only where recovery is borderline and G = 50. A29: in E1's model a stop-on-pass policy is a fixed plan (proof); the cross-fitted best of 405 plans ties the POMDP in every scored cell of R5's tape | Decide how the report states the main result now (Section 5.1, robustness, discussion not yet updated; A29's proposition as a section?); audit | `experiments/2026-12-07_A27_review_checks/`, `experiments/2026-12-07_A28_efficacy_sweep/`, `experiments/2026-12-07_A29_plan_family/`; thread 6, 12-07 04:27, 04:40, 05:16, 12:17, 14:47 |
| E8 richer observations (maybe) | Optional, after E2, E5, E7 | If time: an action that adds evidence after a visible pass (R5: no policy recovers wrong code that passes) | E8 row; thread 4, 12-05 21:10 |

## Open decisions

- [x] D5: shared grader passes test inputs through a file instead of argv, for the baseline and the adapter (12-02; Tara to confirm for her own runs).
- [x] Cost vector for Tara's controller, give-up action, rollback cost (`INTEGRATION.md` I12–I15). Decided 12-02 21:35: paper units, three columns (fast, slow, Tara ×5), give-up in paper columns, rollback 0 (`INTEGRATION.md` section 3). Tara to review. Implemented 12-04 as a wrapper (`repro/adapters/costs.py`, `--costs fast|slow`); first results in A6.
- [ ] Owner for the restart lineage (E4). The paper's Bayesian controllers: Megha, A1 (offline on F1, 12-03).
- [ ] Owner for E7 (PPO). Where it trains is settled (12-04): `repro/rl/env.py`, a wrapper that is her controller's fitted model; run plan in `EXPERIMENT_LOG.md` thread 6, 21:35.
- [x] ASK stays in scope, done later as E6 (12-02).
- [x] Benchmark with hints for E6: **HumanEvalComm** with HumanEval+ tests (12-03, `INTEGRATION.md` I17; reasoning, papers and controls in `repro/ask/HEC_SPEC.md`). Pilots Q1–Q4 had shown intact LCB gives "never ask" because nothing is missing. Owner: Iris.

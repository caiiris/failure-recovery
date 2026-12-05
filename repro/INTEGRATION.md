# How the two setups were combined

This is the decision record for joining the baseline replication of Papamarkou et al.
2026 (`repro/`, Iris) with Tara's recovery pipeline (`src/`). It lists every choice made
when combining them, why, where it is implemented, and whether it is adopted, proposed
(waiting for agreement), or planned for later. Read it before changing anything that
affects both code bases.

Changing a row: edit it here, add an entry to Global decisions in `EXPERIMENT_LOG.md`,
and tell the owners of the affected code. Rows are never deleted; superseded choices are
marked as such.

Status: **adopted** (in effect), **proposed** (needs agreement, owner named),
**planned** (agreed, not built yet).

## 1. How the two models line up

Both are belief-over-correctness controllers. Tara's four fitted rates are the paper's
quantities:

| Tara (`src/fit_real_model.py`) | Paper |
|---|---|
| `initial_correct` | prior P(Y=1) (Table 5) |
| `false_pass`, `true_pass` | public-test critic likelihoods P(pass \| Y=0), P(pass \| Y=1) (Table 6, γ_test) |
| `repair_success` | p01 of the refinement transition matrix |
| `preserve_correct` | 1 − p10 |

Actions:

| Tara (`src/real_policies.py`) | Paper | Notes |
|---|---|---|
| first generation | first generation (sunk cost) | |
| `test` (public tests) | test critic, cost C_test | Both: one informative run per code version |
| `debug` (repair with test output) | refinement, cost C_gen | Paper's refinement prompt does not see test output; ours does |
| `rollback` (back to the first version) | none | Tara's addition; the belief tracks both versions |
| `submit` (terminal) | verify (terminal), cost C_ver, reward R if correct | Her value 20·P − 10 has the paper's form R·P − C_ver with R = 20, C_ver = 10 |
| `ask` (human hint, improves the next repair) | none | The paper never asks for help (section 4) |
| none | give up, utility 0 | The paper's controller can stop; Tara's must submit |
| none | syntax critic, LLM judge | Syntax is uninformative on LCB; LLM judge dropped (D1) |

## 2. Decisions

| # | Decision | Choice | Why | Where | Status |
|---|---|---|---|---|---|
| I1 | How to combine the code | An adapter in `repro/adapters/` calls Tara's functions directly; `src/` is never edited from our side | Keeps her pipeline and its integrity checks intact; one project, two owners | `repro/adapters/` | adopted 12-02 |
| I2 | Problems | Recovery: the 103 LeetCode problems (all difficulties) released after Qwen2.5-Coder-32B (2024-11-12). Baseline replication: the paper's 207 LCB-medium problems, plus a report on their 45 post-release problems | Contamination: only post-release problems are clean for this model; the 207 are needed to compare with Table 7 | `prepare --dataset lcb_post` (default), `--released-after` in baseline tools | adopted 12-02 |
| I3 | Split | The paper's `split_one_generator` (sorted ids, seed 42, 75% train): 77 / 26 for recovery, 155 / 52 for the baseline. Rates fitted on train only | Same held-out problems for every method in the joint table | `paper_split` in `repro/baselines/heuristics.py`, used by `lcb_tasks.py` | adopted 12-02 |
| I4 | Model and decoding | Qwen2.5-Coder-32B-Instruct bf16 on vLLM, T = 0.7, 4000 max tokens (paper). Tara's datasets keep her T = 0.2, 1024 | Paper setting for the paper's benchmark; her setting for hers | `DECODING` in `repro/adapters/run.py` | adopted 12-02 |
| I5 | Prompts | First generation: the paper's `build_prompt`, single user message. Repair: the paper's Reflexion layout plus the first failing public test (input, expected, got or error) | First generations identical to the baseline's, so the prior is shared; repairs use Tara's idea of showing test output | `repro/adapters/agent.py` | adopted 12-02 |
| I6 | Grader | The shared grader `repro/lcb/grader.py` (the paper's functional runner with test inputs via file, D5; updated 12-02 20:50), 5 s per test, LiveCodeBench import header (D3); hidden tests = first 12 private tests (paper's cap). Tests stored as references to the pinned LCB snapshot, with a fingerprint check | Same grader as the baseline. Raw hidden tests (~100 MB) exceed Tara's 4 MB Docker job limit | `repro/adapters/lcb_tasks.py`, `sandboxes.py` | adopted 12-02 |
| I7 | Where code runs | `--backend harness` (default; runs on Modal, no isolation) or `--backend docker` (Tara's restricted container) | Docker is not available inside Modal | `repro/adapters/sandboxes.py` | adopted 12-02 |
| I8 | Correctness label | Primary: strict, passes public AND hidden tests (Tara's). Also reported: hidden only (paper), used for Table 7 comparisons | Strict is more rigorous (D4); the paper's label is needed to compare with the paper | `heuristics.py --label`, Tara's grader | adopted 12-02 |
| I9 | Response ids | The adapter appends a unique suffix to each provider response id and keeps the original as `provider_response_id` | Ollama reuses short ids; Tara's fitter rejects reused ids as duplicated calls | `repro/adapters/agent.py` | adopted 12-02 |
| I10 | Collection layout | One collection directory per training task, run in parallel; reruns redo only ungraded tasks | Her fitter refuses a whole collection if any task failed | `repro/adapters/run.py collect` | adopted 12-02 |
| I11 | Evaluation mode | Live: each policy makes its own repair calls, paired by a shared first generation and seeds. The paper replays a fixed pool | Tara's controllers need fresh repairs and rollbacks | `repro/adapters/run.py evaluate` | adopted 12-02 |
| I12 | Cost currency for the joint comparison | Paper units (R = 100). Every method in every table is run and scored under three cost columns: paper fast oracle (C_ver 5), paper slow oracle (C_ver 90), and Tara's own vector scaled ×5 (C_ver 50). Every model call (first sample excluded, repair, regenerate) costs the column's C_gen; test = C_test; submit = verify, value R·P − C_ver. Plus a C_ver sweep in E5. Details and the scaling argument: section 3, "Decision" | One table, the paper's cited vectors, and Tara's setting kept exactly (scaling all costs by 5 changes no decision) | needs `Priors` and `value()` in `src/real_policies.py` to take R and C_ver (defaults 20 and 10 keep her behaviour); adapter `--costs fast\|slow\|tara` | adopted 12-02 21:35 (Iris); Tara to review. Adapter done (`--costs`, `utility.json` per episode); `src/` part drafted as `repro/patches/0001-cost-vector-and-give-up.patch`, not applied |
| I13 | Give-up action | Allowed for every method in the two paper columns (stop, utility 0 minus costs already paid); off in Tara's column, which reproduces her setup as is | The paper always allows it; without it her controller must submit at low belief, and post-release priors are low (F1, shared grader: 0.117 on the 45 post-release medium problems vs 0.592 on earlier ones). At C_ver 90 forcing a submit costs up to 90 per problem | `src/real_policies.py`, `src/run_real.py` (`allow_give_up`, default off) | adopted 12-02 21:35 (Iris); Tara to review; drafted in `repro/patches/0001-cost-vector-and-give-up.patch`, not applied |
| I14 | Rollback cost | 0 in the paper columns (restoring a stored version makes no model call and runs nothing); 2.75 (her 0.55 ×5) in her column; sensitivity at 2.75 and 10 in the slow column (E5) | No counterpart in the paper; the paper prices model calls and checks, and rollback is neither | `Priors.rollback_cost` (exists) | adopted 12-02 21:35 (Iris); Tara to review |
| I15 | Tara's own cost vector | Kept as the third column, scaled ×5: R 100, C_ver 50, test 2, model call 4.5, rollback 2.75; no give-up. Her native results convert exactly (utility ×5) | Her model is the paper's at C_ver = 50, not a different world | adapter `--costs tara` | adopted 12-02 21:35 (Iris) |
| I16 | ASK (human help) | Off in E0–E5: the paper has no ask and LCB has no hints. Built later as our extension (E6), with its own cost C_human swept against C_ver, on problems that have real hints | Team decision 12-02: we are doing ASK, later | Now: `allow_human=False` in the adapter's `Priors` (`repro/adapters/run.py` evaluate), and LCB tasks have no `human_hint`. Later: E6 in `PROJECT_PLAN.md` | planned |
| I17 | E6 benchmark | **HumanEvalComm** with HumanEval+ tests: the agent sees HumanEvalComm's damaged descriptions (or the intact original as a control), visible tests are humanevalplus's, hidden tests the EvalPlus suite, and Tara's `human_hint` is the original description. Same state and actions as on LCB; split by problem, identical to humanevalplus (118 / 39). LCB post-release stays the main setting and the paper comparison | Team decision 12-03: industry standard for asking, and asking and coding are on the same problem. Alternatives (ask on intact LCB, a damaged LCB of our own, one dataset per action) rejected: nothing to ask on LCB (Q1–Q4), not comparable, or no shared state. Contamination is handled by an `original` placebo and strata by whether the intact problem is solved. Full reasoning and papers: `repro/ask/HEC_SPEC.md` | `prepare --dataset humanevalcomm` (`repro/adapters/humanevalcomm_tasks.py`); Q8 pilot `repro/ask/hec_pilot.py`, Modal `ask_pilot.py::hec_main` | adopted; Q8 not run |

## 3. Costs: why "testing is cheap, human help is expensive" fits the paper

Tara's costs encode that testing is cheap and human help is expensive. The paper encodes
that critics are cheap and the oracle verifier is expensive, with costs measured as
wall-clock time (CI waits, containers, API latency), not human effort. Both agree on the
first half. The difference is what the expensive action is.

Her terminal value 20·P − 10 is the paper's expected value of verifying, R·P − C_ver,
with R = 20 and C_ver = 10. Scaled by 5 to the paper's units:

| | Tara (×5) | Paper, fast oracle | Paper, slow oracle |
|---|---|---|---|
| Reward if correct | 100 | 100 | 100 |
| Verify / submit | 50 | 5 | 90 |
| Public-test run | 2 | 1 | 2 |
| Repair / refinement | 4.5 | 10 | 10 |
| Rollback | 2.75 | none | none |
| Ask a human | 6.5 | none | none |
| Submit only if P(correct) above | 0.5 | 0.05 | 0.9 |

So her setting is an intermediate-oracle regime between the paper's two, and "testing
is cheap" holds in all three. Two real differences: her repairs are relatively cheaper
(4.5 vs 10), which pushes her controller toward debugging, and she has no give-up.

### Decision (12-02 21:35, Iris; Tara to review)

**Scaling is exact.** Her planner picks the action with the highest expected value of
−(costs paid) + (20·P − 10). Multiplying every cost and the reward by the same positive
number changes no comparison, so her controller with her defaults makes exactly the
same decisions as with R = 100, C_ver = 50, test 2, repair 4.5, rollback 2.75. Her
results therefore go into our table by multiplying utilities by 5. Her setting is not
a different world; it is the point C_ver = 50 on the paper's own axis, which E5 sweeps
anyway.

**One utility for every method**, in paper units, per problem:
100 · [submitted and correct] − C_ver · [submitted] − (sum of action costs). The
first sample is free for every method (paper's convention; Tara's runs also do not
charge it). Giving up ends the episode with only the costs already paid.

**Three cost columns, every method in each:**

| | Paper fast | Paper slow | Tara ×5 |
|---|---|---|---|
| R | 100 | 100 | 100 |
| C_ver (submit) | 5 | 90 | 50 |
| C_test (public tests) | 1 | 2 | 2 |
| C_gen (any model call after the first: repair, regenerate) | 10 | 10 | 4.5 |
| Rollback | 0 | 0 (sensitivity 2.75, 10) | 2.75 |
| Give-up allowed | yes | yes | no |
| Ask | off (E6) | off (E6) | off (E6) |

Rules that follow:
- A model call costs the same whatever it is for. The paper's regenerate and Tara's
  repair are both one call to the same model, so both pay the column's C_gen. Her
  cheaper repair (4.5) applies only in her column.
- Each controller plans with the column it is scored in. Her POMDP and one-step VoI
  replan with the column's costs; the heuristics' actions do not depend on costs and
  are just re-priced. Running her controller with her own costs and scoring it with
  the paper's would be unfair to her.
- E1 reports all three columns. Expect little room for any controller in the fast
  column (the paper's own Bayesian controllers tie always-verify there, Table 7); the
  slow and C_ver = 50 columns are where recovery can pay.

**What has to change to run this:**
1. `src/` (Tara's code), drafted as `repro/patches/0001-cost-vector-and-give-up.patch`,
   **not applied, for Tara to review**: `Priors` gets `reward = 20.0`,
   `verify_cost = 10.0`, `allow_give_up = False`; `value()` uses `reward·P −
   verify_cost`; give-up is one more terminal choice with value 0 (fixed policies give
   up when out of repairs with failing tests, like the paper's gates); `run_real.py`
   ends the episode on give-up and records `gave_up`. `repro/tests/test_cost_patch.py`
   applies it to a copy and checks: defaults give the same decisions as her current
   code on a grid of beliefs and states, all costs ×5 give the same decisions, and
   give-up happens in the slow column.
2. Adapter (`repro/adapters/run.py evaluate`), done: `--costs fast|slow|tara`
   (default `tara`, her unscaled defaults) and `utility.json` per episode with the
   utility above in paper units. Since 12-04, `fast` and `slow` run without the patch
   through `repro/adapters/costs.py`, which subclasses her `Priors` and `Controller`
   with the patch's reward, verify cost and give-up (`src/` untouched;
   `repro/tests/test_costs.py` checks the decisions match the patch on a grid). Exact
   ties go to the cheaper action in these two columns (`--break-ties`), so free
   rollback is not chosen by name order. Paper columns cannot yet be combined with
   realistic-user or ASK policies.
3. Collection and fitting do not depend on costs, so E1's collection and fit run
   without either. Evaluation in the paper columns no longer waits for the patch; the
   patch is still for Tara to review if she wants it in `src/`.

Where human help fits: her `ask` does not reveal correctness; it raises the next
repair's success rate (default 0.40 → 0.75·0.65 + 0.25·0.20 ≈ 0.54). It is a better,
more expensive repair, not a substitute for verification. Whether it is "expensive"
depends on the oracle: at C_ver = 5 asking (6.5) costs more than just verifying, so a
rational controller almost never asks; at C_ver = 90 asking is cheap relative to
verifying and can pay when repairs alone are failing. Human help is expensive relative
to tests; relative to verification, only when verification is fast.

## 4. ASK, later (E6)

The paper has no help action, so ASK is our extension and is evaluated separately from
the paper comparison.

### Decision (12-03): E6 runs on HumanEvalComm (I17)

After the pilots below and a literature review, E6 uses HumanEvalComm's damaged
descriptions of the HumanEval problems, with humanevalplus's visible tests and the EvalPlus
suite as hidden tests; the simulated user's answer (`human_hint`) is the original
description. The actions and state are the same as on LCB. Every problem also has an
`original` task, which serves as the placebo and difficulty control. Train / eval split by
problem, identical to humanevalplus. Next: pilot Q8 on the train split only. It measures
repair success with and without the answer, per stratum (whether the model solves the
intact problem), and compares the gain with the 6.5-point break-even from A4. The eval
split is kept for the controllers. Why, what was rejected, the papers, contamination, and
the decision rule: [`repro/ask/HEC_SPEC.md`](ask/HEC_SPEC.md).

**Q8 (12-04), run at the wrong temperature.** Q8 decoded at T = 0.2 / 1024 tokens (Tara's
default for small assert datasets), not T = 0.7 / 4000 as in the LCB runs and Q2–Q7. With that
caveat: on failed damaged-description attempts, repair success was 18.3% without the
answer and 64.9% with it (+46.6 [36.5, 57.1], bar 6.5). HumanEvalComm now decodes like LCB
(`DECODING_BY_BENCHMARK` in `repro/adapters/run.py`), and Q8 is to be rerun at T = 0.7 before
any number is used. Details: `repro/experiments/2026-12-04_Q8_hec_ask_train_32b/results.md`.

What it means: ask pays where information is missing (HumanEvalComm) and not where it is not
(LCB, Q1–Q4). That contrast is what E6 should show. Two consequences for the joint model:
- Measured `repair_success` is 0.18 here and 0.05–0.16 on LCB against her 0.40. The
  plain-repair rate should be updated for the LCB experiments too.
- Q9 (running) reruns at T = 0.7 with a realistic user (`ask_q`, answers only the agent's
  questions). Its `ask_q` rate is what E6 will use.

**Q9 (12-04), at T = 0.7: asking pays, by less.** Same 537 failed damaged-description
attempts for every condition. Repair success: plain 17.7%, with a realistic user's answers to
the agent's own questions 35.4% (+17.7 [11.5, 24.3], above the 6.5 bar, pre-registered), with
the whole description 67.0% (+49.3), fresh attempt 4.3%. Q8's numbers barely moved with
temperature (+46.6 vs +49.3), so the T = 0.2 mistake did not change its conclusion.
- For Tara's `Priors`: P(fixed after asking) = 0.354 already includes the user's bad answers;
  use `helpful_repair` 0.354 with `human_reliability` 1, or 0.405 with her defaults (0.75,
  0.20). Q8's "0.65 matches her default" was for the whole description, the ceiling.
- Cost: the realistic user's ask also costs the agent's question call (one model call, 0.9).
  20 × 0.177 − 1.3 − 0.9 = +1.3 per ask after a visible failure at her human cost; break-even
  human cost about 2.6 [1.4, 4.0] (Q8's whole-description user, with no question call, gave
  7–9). At a human cost of 3 the controller should not ask. E6's C_human sweep therefore
  crosses the break-even.
- Restart is the worst recovery here, unlike on LCB (Q7): a new attempt from the same damaged
  description repeats the misunderstanding. Which recovery action is best depends on why the
  attempt failed. Details: `repro/experiments/2026-12-04_Q9_hec_ask_train_t07_32b/results.md`.

**E6 setup (12-04, code only; how to run: `repro/ask/HEC_SPEC.md` section 5b).**
- Her runner's `ask` hands over `human_hint`, the whole original description: the ceiling
  (0.670). E6 uses Q9's realistic user instead, as a wrapper (`repro/adapters/realistic_user.py`,
  `evaluate --ask-user realistic`); `src/` is unchanged and `--ask-user hint` stays the default.
  The realistic ask is priced as the human's cost plus the agent's question call.
- Baselines: never ask (`fixed_retry`), her fixed escalation, and always ask (`always_ask`,
  `repro/adapters/ask_policies.py`).
- A5 (no model calls): with Q9's rates her controller's choice to ask flips within the range
  of plausible users at her default cost, so the result depends on how realistic the user is.
- Not yet possible: giving the controller Q9's measured rates (initial correct 0.558, plain
  repair 0.177, false pass 0.280); her defaults are 0.3 / 0.4 / 0.4.

**Q10 (12-04): an answer helps one repair, and asking later loses nothing. This differs from
her model.** Q10 continued Q9's 537 failed damaged-description attempts for up to 3 repairs, along
every order of repairing and asking (same model, prompts, grader and seeds; one ask per episode,
the answer kept in every later prompt, as in her runner).
- Her model (`src/real_policies.py`, `repair_belief`): after an ask, every later repair fixes
  wrong code with the same probability, `human_reliability × helpful_repair + (1 −
  human_reliability) × misleading_repair`. Without an ask, every repair uses `repair_success`.
- Measured, P(repair fixes it | the code before it failed its visible tests):

  | Repair | No answer | Realistic user's answer | Whole description |
  |---|---|---|---|
  | first after the answer, when that is round 1 / 2 / 3 (no answer: plain repair at round 1 / 2 / 3) | 17.7% / 5.4% / 2.1% | 35.4% / 30.7% / 33.5% | 67.0% / 63.6% / 61.7% |
  | second after the answer | | 6.8% [3.3, 11.6] (Q2), 6.6% (NQ3) | 12.7% (C2), 6.0% (NC3) |
  | third after the answer | | 1.6% (Q3) | 3.7% (C3) |
  | her model, any repair after an ask | | 0.354 if set to Q9's rate (defaults give 0.5375) | 0.670 if set to Q8/Q9's rate |

  The answer helps the repair right after it as much whenever it comes, and then stops helping:
  the next repair is back near the plain later-round rate.
- Consequence for the controller's decisions. Correct after 3 rounds (`repro/experiments/2026-12-04_Q10_hec_rounds_32b/eval/summary.png`):

  | Path | Measured | Her model, with Q9's round-1 rates |
  |---|---|---|
  | plain repair only | 23.3% | 41.0% |
  | ask at once, then repair | 39.9% | 68.6% |
  | repair, then ask if it failed | 44.1% | 60.0% |

  Her model says asking at once beats asking after a failed repair, by 8.6 points; measured, it
  does not (−4.3 [−8.7, 0.0]). So with constant rates her model rates asking at once higher than
  asking later, and values an ask too highly (it counts the answer on every later repair); a
  planner using it would lean toward asking early. Her planner itself was not run on these rates. Measured, "repair first, ask if that
  fails" is as good at the end and skips the ask for the 17.7% that plain repair fixes.
  (Same formula fed the measured rates reproduces the measured curves within 2.7 points.)
- What to change, as a wrapper (`src/` unchanged), like `repro/adapters/attempt_rates.py` for plain
  repair: index the rate after an ask by repairs since the ask, `a_1` for the first repair after
  it (0.31–0.35 realistic user, 0.62–0.67 whole description) and a lower rate after that
  (0.05–0.06 realistic, 0.08 whole description). A11's higher ask threshold for the POMDP rested
  on the constant rate and should be rerun with these rates. Built:
  `repro/adapters/ask_rates.py`, `AskRateController(kind, priors, has_hints, break_ties, plain=(p1,
  p2, p3), ask_first=a1, ask_later=a2)`. With `plain=(p,p,p)` and both ask rates set to her mixture,
  it decides exactly as her controller (`repro/tests/test_ask_rates.py`).
- **A13 (12-05): her planner on Q10's recorded paths, with both models.** Replayed with 3 calls and
  one ask (`repro/experiments/2026-12-05_A13_hec_rounds_replay/results.md`):
  - Realistic user, at her human cost (6.5 paper units), her planner with constant rates asks at
    the first failure every time. With rates by round and since the ask, it asks only after a
    failed repair, i.e. her `fixed_escalation`.
  - Of the two fixed policies, `fixed_escalation` beats asking at once in fast and in her column
    at every human cost (her column, at 6.5: +1.66 [+0.13, +3.31]).
  - With the whole description, asking at once is better, and both planners do that.
  - Which planner scores higher is open: hers also repairs code that passed its visible tests,
    which was never recorded (17–19% of episodes), and against an upper bound on those episodes
    the difference is not resolved.
- **A14 (12-05): why the planners in Q12 lose to always-ask, and the planner wired into E6.**
  (`repro/experiments/2026-12-05_A14_q12_decisions/results.md`)
  - Her controller reproduces all 4,995 recorded planner decisions. The planners' extra repairs
    are all repairs of code that passed its visible tests, each after an ask and a repair. On
    failing code after an answer they repair as often as always-ask.
  - `false_pass = 0.281` fits first attempts (train 0.280) but not repaired code: wrong repair
    outputs pass their visible tests 6.8% of the time (2,840 outputs). With 0.281, a pass after a
    repair looks 0.44 likely correct instead of 0.76, so repairing it again looks worth it.
    `AskRateController(..., false_pass_repaired=0.068)` uses the second rate for changed code.
  - In E6: `run.py evaluate --policies pomdp_rounds one_step_voi_rounds --ask-rates
    repro/experiments/2026-12-05_A14_q12_decisions/eval/ask_rates_train.json`. With constant
    rates its trajectories are identical to `pomdp` / `one_step_voi`. Not yet run live.
- Limits: train split (HumanEval, likely seen in training); the user is the same 32B; the
  intact-description control has 20 failed attempts, too few for rates.

The plan before the decision (kept for the record):

- Cost C_human as its own axis, swept against C_ver; prediction: asking pays only when
  C_human is small relative to C_ver and repair success is low.
- Needs problems where a hint carries real information: HumanEvalComm-style
  underspecified rewrites, or hints derived from LCB problems (to be designed). LCB as is
  has no hints, which is why ASK is off in E0–E5.
- What exists in Tara's code: a simulated helper, not a person. A task can carry a
  `human_hint` (and a `distractor_hint`); asking returns the real hint with probability
  `human_reliability`, else the distractor, and the hint goes into the next repair prompt
  (the adapter's repair prompt already has a slot for it). Her fitter does not estimate
  the hint dynamics (`human_reliability`, `helpful_repair`, `misleading_repair` are
  assumed); E6 needs training runs with asks to fit them like the other rates.
- First step (12-02): a pilot that measures whether a hint raises repair success at all,
  on F1's failed attempts at post-release problems, with a simulated user who knows one
  hidden failing test (HumanEvalComm's evaluator design, adapted). Spec, tradeoffs vs
  HumanEvalComm, and the decision rule: `repro/ask/HINT_PILOT_SPEC.md`. Smoke: Q1.
- Results (12-02/03, 32B, pilot status):
  - **Q2:** on intact LCB no hint helps. Repair success is 4.8% without a hint. The
    differences are −1.4 points with a failing test as the hint and +1.0 with a forced
    dialogue, and both CIs exclude the roughly +14 points that the assumed
    `helpful_repair` 0.65 implies. By the spec's rule, E6 on intact LCB gives
    "never ask".
  - **Q3:** under HumanEvalComm's own protocol the 32B almost never asks on its own
    (3/775 HumanEvalComm descriptions, 0/412 LCB items, even with 90% of the
    statement removed). So ASK has to be the controller's decision, not the model's.
  - **Why:** Q2's hints were a counterexample or answers about requirements, under a
    repair prompt that says only "fix this failing test". Prior work that gains from
    help gives a diagnosis of what the code does wrong (Olausson et al., ICLR 2024:
    GPT-4 repair 33.3% → 52.6%). Details in Q2 `results.md`.
  - **Q4, wording:** a separate "ask or NO_QUESTIONS" step makes the 32B ask in 43%
    of repairs, while telling it a knowledgeable user is available does not (0%). But
    asking still doesn't raise repair success (−0.5 points). Warning in the repair
    prompt that the failing test may be a symptom adds at most about 2 points.
- Owner: Iris.

### Open questions (12-03)

"Help that carries missing information" below is what the HumanEvalComm decision (I17)
takes up; the other questions stay open.

What the pilots establish, all with the 32B, one repair round, 104 failed attempts at
39 post-release problems:
- Repairs of failed attempts rarely succeed (4.8%). Almost all failures are wrong answers
  (198/208 hint tests), i.e. wrong algorithms, not crashes or formatting.
- A failing hidden test, answers about the requirements, and prompt wording each move
  repair success by at most about 2 points. The +14 points given by Tara's default
  hint rates (`helpful_repair` 0.65) are outside every CI.
- The model asks only when asking is a separate step. Left to choose between code and
  questions, it writes code.

What they do not test, as starting points for what to try next:
- **Help that carries missing information.** On intact LCB the statement is complete, so
  there may be nothing to ask about. Q3 built LCB items with 30/50/90% of the statement
  removed (`load_items` in `repro/ask/humanevalcomm.py`), and pass@1 falls from 26.2% to
  1.9%. A user who knows the full statement could restore it. This is the setting
  HumanEvalComm was designed for, and the controller (not the model) can decide when to
  ask.
- **Diagnostic help** (Olausson et al.): someone who understands the problem explains what
  the code does wrong. This needs a reference. LCB has no solutions, and F1 has a correct
  candidate for only 4 of the 39 pilot problems (6 of 104 attempts). The alternatives are
  a stronger model acting as the user, or older LCB problems, which have higher pass rates
  but are possibly contaminated.
- **A stronger simulated user.** The user is the 32B itself, prompted with HumanEvalComm's
  evaluator text, which is about requirements, not bugs.
- **More than one repair round**, and whether help after a second failure behaves
  differently. Partly tested in Q5 (no help given): 3 code-only rounds reach 5.8%; 3 rounds
  in one chat with reasoning reach 9.1%, not significantly better. Help after a second
  failure: tested on HumanEvalComm in Q10 (12-04, above): the first repair after the answer
  works as well after one or two failed repairs as at once.
- **Restart instead of repair.** If failed attempts are mostly wrong algorithms, a fresh
  sample may beat any repair, with or without help (E4, RESAMPLE).
- **Using the negative result.** Fitting the hint rates from Q2/Q4 instead of assuming
  them makes a controller with ASK never ask on this benchmark. That is a valid E6 result,
  and a sweep over assumed `helpful_repair` shows how good help would need to be to pay.

Where to read more: the Q2 `results.md` "Interpretation" section (prior work and why the
help may be the wrong kind), the Q3 and Q4 `results.md` files, and
`repro/ask/HINT_PILOT_SPEC.md` (design, and how it compares with HumanEvalComm).

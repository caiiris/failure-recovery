# E6 / ASK on HumanEvalComm: decision, evidence, controlled design

Decision I17 in [`repro/INTEGRATION.md`](../INTEGRATION.md), taken 2026-12-03. This file is the
place to read why, what we read, and how the ask experiments are controlled. Status:
**Q9 (12-04, T = 0.7) done: `ask_q` − `none` = +17.7 [11.5, 24.3] points, above the 6.5 bar** (ceiling `ask` +49.3). Q8 (T = 0.2 by mistake) is superseded. See `repro/experiments/2026-12-04_Q9_hec_ask_train_t07_32b/results.md`. E6 proper: smoke done (Q11), full run Q12 launched 12-04 21:30 (section 5b).

## 1. The decision

The ask action (Tara's `ask`, our E6) is studied on **HumanEvalComm (HEC)**, not on LiveCodeBench.

| | |
|---|---|
| Problems | the 164 HumanEval problems, minus the 7 whose EvalPlus suite we cannot turn into visible asserts: **157 problems** |
| What the agent sees | one description per task: HEC's damaged versions (ambiguous `1a`, inconsistent `1c`, incomplete `1p`, and the combinations `2ac`, `2ap`, `2cp`, `3acp`) or the intact `original` |
| Visible tests | humanevalplus's (first 3 EvalPlus inputs = the original HumanEval inputs), calling whatever function the description defines |
| Hidden tests | the full EvalPlus (HumanEval+) suite; label = visible AND hidden, as for every other dataset |
| Ask | Tara's mechanism unchanged: with probability `human_reliability` the agent's next repair gets `human_hint` = the original HumanEval description, otherwise her default distractor |
| State and actions | the same as on LCB (test, debug, rollback, ask, submit); only fitted rates differ |
| Split | by problem, identical to `prepare --dataset humanevalplus` (118 train / 39 eval problems); all variants of a problem are on the same side |
| Main setting | unchanged: **LCB post-release** stays the clean setting and the paper comparison (E0–E5). HEC is a secondary, contamination-flagged setting for the one action LCB cannot test |

Why HEC: it is the standard benchmark for clarifying questions in code generation (TOSEM 2025,
used by ClarifyCoder, Pareto-Dominant Clarification, and others), so our ask numbers can be
compared with published ones. Asking and coding happen on the **same problem**: the damage removes
information that the tests need, and the simulated user holds exactly that information. On LCB
there is nothing to ask about (Q1–Q6 below), so an ask action there measures nothing.

## 2. How we got here (alternatives and tradeoffs)

| Option | For | Against | Outcome |
|---|---|---|---|
| Ask on LCB post-release as is (Q1, Q2, Q4) | clean, same problems as E0–E5 | the descriptions are complete; nothing for a user to clarify. Measured gain ≈ 0 | rejected as the E6 benchmark; kept as a negative result |
| LCB with words removed (Q3 `lcb_remove*`) or a ClarifyCodeBench-style damaged LCB | clean problems, same pool as E0–E5 | home-made damage; not comparable with any paper; another dataset to maintain | rejected ("no infinite datasets") |
| Pre-release LCB (Q6 pool) | more failures within reach | still nothing to clarify; contamination as well | not an ask benchmark |
| A new dataset per action | each action gets its best case | actions would live on different problems, so the controller's state would not be shared ("cohesion across the state space") | rejected |
| **HEC + HumanEval+ tests** | industry standard, real information gap, user's knowledge well defined, tests strong (EvalPlus) | HumanEval is old and public (contamination, §4); easy problems for a 32B | **adopted**, with the controls in §5 |

Two concerns raised in the discussion shaped the design:

- **Easy and hard problems are not the same.** Asking on a problem the model can already solve
  is not the same as asking on one it cannot. Every HEC problem has an `original` task, so we can
  measure, per problem, whether the model solves the intact version, and stratify by it (§5).
- **Contamination.** Handled by the `original` control and by stratifying, not by assuming it away (§4).

## 3. What we already know

Our runs (details in [`repro/EXPERIMENT_LOG.md`](../EXPERIMENT_LOG.md), thread 7):

- Q1–Q2, Q4 (LCB post-release, 32B): hints from a simulated user who sees a failing hidden test or
  the problem do not raise repair success; best ask policy about +2 points over a plain repair.
- Q3 (HEC protocol of the paper, 32B, no tests shown): pass rate on intact HumanEval 87.2%; on
  damaged descriptions 1a 50.0%, 1c 57.3%, 1p 20.1%, 2ac 22.8%, 2ap 17.6%, 2cp 14.7%, 3acp 23.1%.
  The model almost never asked a question when allowed to.
- Q5–Q6: repair on failed first attempts works where failures are within reach (pre-release LCB
  15.5%) and hardly at all where they are not (post-release 4.8%); a fresh attempt does as well.
- A3/A4: under Tara's costs, asking pays only if it raises the next repair's success by more than
  **c_a / 20 = 6.5 points**; a repair pays above 4.5%.

So the question for E6 is not "can the model ask" (it does not, unprompted) but "when the
controller decides to ask, does the answer change the outcome by more than 6.5 points, and on
which problems".

## 4. Contamination

Dates: HumanEval 2021-07 ([2107.03374](https://arxiv.org/abs/2107.03374)); HumanEval+ 2023-05;
EvoEval 2024-03; HEC 2024-06 ([2406.00215](https://arxiv.org/abs/2406.00215)); HumanEval_T and
HumanEval Pro 2024-12. Qwen2.5-Coder was released 2024-09/11, after all of these but the last two.

Evidence that HumanEval is in pretraining data:
- [Matton et al. (EMNLP 2024)](https://aclanthology.org/2024.findings-emnlp.772.pdf): HumanEval solutions
  appear on GitHub (median 99 copies per problem).
- [Riddell et al. (ACL 2024)](https://aclanthology.org/2024.acl-long.761.pdf): 12.2% of HumanEval solutions found in the Pile.
- [HumanEval_T](https://arxiv.org/abs/2412.01526): every model scores 5–14 points lower on rewritten problems.
- [Qwen2.5-Coder report](https://arxiv.org/abs/2409.12186): 10-gram decontamination against HumanEval/MBPP,
  which removes verbatim copies, not paraphrases or solutions elsewhere.
- [ClarifyCoder](https://arxiv.org/abs/2504.16331) flags contamination of CodeQwen on HEC.

Our own check (Q3): on the 54 `1p` descriptions that hide the function name, the 32B used the
original name 0 times; its 10 passes are all explainable from text left in the description. So
the model is not simply recalling the problem from its name, but a contaminated model can still
fill gaps from memory. How the design limits the damage:

1. The `original` task of each problem measures how much the model knows already.
2. Results are stratified by whether the original is solved (§5); a memorizing model would solve
   damaged versions without help, which shows up as a small ask effect, not a false positive.
3. The main ask contrast is a difference against the `original` placebo (§5), so a general
   "more text helps" effect cancels.
4. HEC results are reported as a secondary setting with this caveat; the paper comparison stays on LCB post-release.

## 5. Controlled design (Q8, train split only)

Runner: [`repro/ask/hec_pilot.py`](hec_pilot.py). Tasks: `repro.adapters.run prepare --dataset humanevalcomm`
(builder [`repro/adapters/humanevalcomm_tasks.py`](../adapters/humanevalcomm_tasks.py)). Eval-split
tasks are not touched until the controllers are compared (E6 proper).

**What is held fixed.** Tara's agent prompts (`LocalQwenAgent`) with the decoding of the LCB runs and Q2–Q7 (T = 0.7, 4000 tokens;
Q8 v1 ran at T = 0.2 by mistake), her visible-feedback format
(`{"visible_test_result", "simulated_human_hint"}`, exactly what `run_real` passes), her runner and
offline grading (`grade_available_tests`), the same model (Qwen2.5-Coder-32B on vLLM). Hint text
is fixed per task (`human_hint` in the task file).

**Per task and sample** (3 samples): one first attempt. If the visible tests fail (the only failures
a controller can see), four repairs from the same code (`ask_q` added 12-04, before the T = 0.7 rerun Q9):

| Condition | What changes | Seed |
|---|---|---|
| `none` | repair with visible feedback, empty hint | s + 1 |
| `ask` | the same, plus `human_hint` (the useful draw) | s + 1 (paired with `none`) |
| `fresh` | a new first attempt, no feedback (resampling baseline) | s + 2 |
| `ask_q` | **realistic user**: the agent writes clarifying questions (the LCB pilots' forced-ask prompt); the simulated user (the same 32B at T = 1.0, HumanEvalComm's evaluator prompt, as in Q2–Q4) sees the original description and answers only those questions; the questions and answers are the hint | questions s + 3, answer s + 4, repair s + 1 |

**Two-by-two within HEC.** Description (original vs damaged) × repair (`none` vs `ask`). On the
original description the hint restates the prompt: a **placebo** that measures "more text / a
second look" without new information. The ask effect we care about is the difference in differences:

  (ask − none | damaged) − (ask − none | original).

**Difficulty control.** A problem is *within reach* if its original-description first attempts
are correct in at least half the samples, else *beyond reach*. Every cell is reported in both
strata, so asking on easy problems is never pooled with asking on hard ones.

**Statistics.** 95% percentile bootstrap, resampling problems (all variants and samples of a
problem together; 1,000 draws). Variants of one problem share tests and solution, so they are not
independent tasks.

**Pre-registered decision rule.** Ask is worth modelling as a real action on HEC if the CI of
(ask_q − none) on damaged descriptions lies above **6.5 points** (A4 bar). Below the bar: report
ask as not paying at Tara's costs; above: E6 sweeps C_human against C_ver on the eval split.
`ask` (the whole description, unasked) is reported as the ceiling; the gap between `ask` and
`ask_q` is how much a realistic user loses. (Q8 v1, at T = 0.2 and without `ask_q`, applied the
rule to `ask`.)
The result also reports ask − fresh (does the answer beat simply resampling?) and the
placebo-corrected effect by stratum. Expected direction from the literature (§6): a large effect
on damaged descriptions within reach, little beyond reach.

**Into Tara's model.** On train only: `repair_success` = success of `none`, `helpful_repair` =
success of `ask_q` (`ask` as the optimistic end of the sweep), both on failed damaged-description attempts. `misleading_repair` and
`human_reliability` are not measured here (her distractor is generic text); they stay swept
parameters. Her fitter currently lists `human_hint` dynamics as unsupported, so these rates enter
E6 as fixed parameters, documented with their CIs.

**Known limits.**
- In `ask`, the hint is the whole original description: a best case, the upper end of what a user can give
  (simulated users that answer too completely overstate gains;
  [FallibleUser](https://doi.org/10.1145/3832783.3834622),
  [Ask Precisely, Assume Wisely](https://arxiv.org/abs/2611.18905)). `human_reliability` < 1 is how
  the controller study discounts it, and `ask_q` measures a user who only answers questions.
  `ask_q`'s user is the coder model itself and may still answer too much; the summary reports
  answer length, format failures and code in answers.
- Visible tests come from the intact problem, so they already reveal part of what the damage removed
  (for `1c`, which of two conflicting statements is right). This is the same for every condition.
- At T = 0.2 (Q8 v1) a fresh attempt was often the same code, so `fresh` was a weak
  resampling baseline. The rerun uses T = 0.7.
- HEC's `2ap`, `2cp`, `3acp` exist for few problems (53, 27, 12 in train); report them, but base
  the decision on all damaged tasks pooled and on `1a`/`1c`/`1p` separately.

**Task counts** (train / eval): original, 1a, 1c, 1p 118 / 39 each; 2ac 116 / 39; 2ap 53 / 16;
2cp 27 / 7; 3acp 12 / 1. 680 train tasks, 219 eval tasks. No variant was dropped by the
reference check (canonical solution aliased to the variant's function name).

**Cost and launch (not yet run).** About 2,000 first attempts and up to 3 repairs per failure,
roughly 5,000 short calls: on the order of an hour of one A100-80GB including vLLM start.

    .venv/bin/python -m repro.adapters.run prepare --dataset humanevalcomm --out repro/data/humanevalcomm_tasks
    modal run --detach repro/modal/ask_pilot.py::hec_main --tasks repro/data/humanevalcomm_tasks --out /results/ask_hec_pilot_32b

## 5b. E6 proper (eval split): how to run

Status 12-04, 21:40: smoke passed (Q11), full run launched (Q12, running). Iris is finishing Q12 (not up
for handoff; steps in `repro/experiments/2026-12-04_Q12_e6_hec_eval_32b/results.md`). Details in
`EXPERIMENT_LOG.md` thread 7, 16:37 to 17:19 and 21:40.

- **User: the realistic one.** `evaluate --ask-user realistic --ask-success 0.354` (Q9's
  `ask_q` protocol, `repro/adapters/realistic_user.py`). The default `--ask-user hint` hands over
  the whole original description (the ceiling, 0.670); run it only as the upper-end comparison.
  An ask costs the human's answer plus the agent's question call (one model call).
- **Policies:** `fixed_retry` (never ask), `fixed_escalation` (ask after a failed repair),
  `always_ask` (ask at the first visible failure, `repro/adapters/ask_policies.py`),
  `one_step_voi`, `pomdp`.
- **Priors: measured on the train split** (blocker resolved 12-04).
  `python -m repro.ask.hec_priors --tasks-dir repro/data/humanevalcomm_tasks --model <model> --out <run>/fit/measured_priors.json`
  writes Q9's train rates (first-try correct 0.557, false pass 0.281, plain repair 0.178) with
  their counts, the split hash and the train task ids. `evaluate --measured-priors <file>` refuses
  the file if the split, model, decoding or task disjointness does not match.
- **Launch:** `modal run --detach repro/modal/recovery.py::e6_main --measured-priors <file> --out /results/<name>`.
  It sends the local task files and runs `evaluate` on the 219 eval tasks once per human cost
  (0.5, 1.3, 3, 5) with `--repeats 3`. Needs Modal client 1.7 or later.
- **Analysis:** `python -m repro.analysis.e6_live extract --raw <download>/eval --out <run>/eval/episodes.jsonl.gz`,
  then `summarize`. The raw trajectories contain HumanEvalComm's descriptions and stay out of the
  repository; `extract` keeps actions, codes, questions, answers and outcomes only.
- **What 39 problems can show** (Q9's train trajectories resampled at eval size): the gain from
  asking on the fix rate is resolved (+17.5 [6.5, 29.8] points), but utility differences between
  policies are not (always vs never ask: +0.36 [−0.23, +1.07] per episode at human cost 1.3).
  Report when each controller asks and A5's threshold curve
  (`repro/experiments/2026-12-04_A5_e6_cost_sweep/`), not a ranking of controllers by utility.
- **Open (team):** a small human check of the simulated user vs reporting a threshold curve
  (`PROJECT_PLAN.md` step 5).

## 6. Literature (2024–2026), what it says for this design

| Paper | Setting | Result relevant here |
|---|---|---|
| [HumanEvalComm](https://arxiv.org/abs/2406.00215) (TOSEM 2025) | HumanEval with damaged descriptions; LLM plays the user with the original | the benchmark: how often models ask, how good the questions are, pass rates after the answer |
| [Ambig-SWE](https://arxiv.org/abs/2502.13069) (ICLR 2026) | underspecified SWE-bench | with interaction 40 → 61.4% vs 68% with the full spec; Qwen3-Coder never asks under any prompt |
| [Ask or Assume?](https://arxiv.org/abs/2603.26233) | SWE agents | a separate agent deciding when to ask: 69.4% vs 61.2% single agent, 70.8% full spec |
| [Pareto-Dominant Clarification](https://arxiv.org/abs/2610.04089) | **Qwen2.5-Coder-7B on HEC** | trained when-to-ask policy, 0.690 → 0.778; GPT-4o-mini as the user |
| [ClarifyCoder](https://arxiv.org/abs/2504.16331) | HEC | models trained to ask do ask more, no pass@1 gain; flags contamination |
| [ClarifyCodeBench](https://arxiv.org/abs/2607.00711) | damaged LCB v6 | the "damage LCB ourselves" alternative, rejected above |
| [CONTRA](https://arxiv.org/abs/2610.01769) | code clarification | only behaviour-changing questions help; +1.2 pass@1 |
| [CIGAsk](https://arxiv.org/abs/2609.24290), [AskBench](https://arxiv.org/abs/2602.11199), [SAGE](https://arxiv.org/abs/2511.08798), [CollabLLM](https://proceedings.mlr.press/v267/wu25i.html) (ICML 2025) | when to ask | training or uncertainty signals for deciding when to ask |
| [Value of Information](https://aclanthology.org/2026.acl-long.1987.pdf) (ACL 2026) | when to ask | ask when the expected value of the answer exceeds its cost: the rule our controller implements with c_a |
| [When Does Feedback Help?](https://arxiv.org/abs/2612.02313) | gpt-oss-120b, LCB-Pro | ground-truth hints +40.4 points on medium, +5.3 on hard; best-of-N beats feedback on hard. Why we stratify and keep `fresh` |
| [ConvCodeWorld](https://arxiv.org/abs/2502.19852) (ICLR 2025) | expert feedback from the reference | Qwen1.5-32B 32.0 → 47.4; strong feedback helps a lot |
| [Olausson et al.](https://arxiv.org/abs/2306.09896) (ICLR 2024) | self-repair | human diagnoses 33.3 → 52.6%; feedback quality is the bottleneck |
| [FallibleUser](https://doi.org/10.1145/3832783.3834622), [Ask Precisely, Assume Wisely](https://arxiv.org/abs/2611.18905) | simulated users | over-helpful simulators overstate gains; our hint is a best case |
| [HiSentinel](https://arxiv.org/abs/2609.39957) | intervention before execution | a separate monitor decides when to intervene, like our controller |

Takeaways for us: (1) gains from asking are real when information is missing and the answer is
strong, and small when the description is already complete (our LCB result); (2) whether to ask
is the hard part, which is the controller's job; (3) gains shrink on problems beyond the model's
reach and simulated users exaggerate them, hence the strata, the `fresh` baseline and the
`human_reliability` sweep.

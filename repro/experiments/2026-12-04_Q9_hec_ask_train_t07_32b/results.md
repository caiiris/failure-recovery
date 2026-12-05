# Q9: Q8 rerun at T = 0.7 with a realistic user

| | |
|---|---|
| Date | 2026-12-04 |
| Owner | iris |
| Component | ask |
| Status | pilot (train split only; numbers for the E6 controllers) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 7, entries "2026-12-04 14:31" (launch) and "2026-12-04 15:22" (results) |
| Code | `25cd7d3` plus uncommitted changes in `code.diff` |

## What and why

Q8 found that the simulated user's answer helps repair far above the bar, but it ran at
T = 0.2 instead of the T = 0.7 / 4,000 tokens of the LCB runs and Q2–Q7, and its user
handed over the whole original description unasked. Q9 redoes Q8 at the shared decoding
and adds `ask_q`, a realistic user who only answers the agent's own clarifying questions.

What it checks (pre-registered in `repro/ask/HEC_SPEC.md` section 5): on failed attempts at
damaged descriptions, does `ask_q` raise repair success by more than the 6.5-point bar
(human cost 1.3 / reward swing 20) over a plain repair? `ask_q` is the estimate for E6;
`ask` (whole description) is the ceiling. Failure would be a CI for `ask_q − none` that
reaches below 6.5.

## Setup

Model, data, split and hyperparameters are in `config.json`. Same as Q8 except:
- Decoding T = 0.7, 4,000 tokens for the agent (the shared setting); questions 1,024 tokens.
- Fourth condition `ask_q`: the agent writes clarifying questions with the LCB pilots'
  forced-ask prompt; the simulated user (same 32B, T = 1.0, HumanEvalComm's evaluator
  prompt, as in Q2–Q4) sees the questions, the damaged and the original description, and
  answers. The repair gets the questions and answers.
- New output path, so nothing is resumed from Q8.

Conditions, all applied to the same failed first attempt (paired; `none` and every ask
condition share the repair seed):

| Condition | Repair prompt gets |
|---|---|
| `none` | the failed code and its visible-test feedback |
| `ask` | the same, plus the whole original description (ceiling) |
| `ask_q` | the same, plus the agent's questions and the user's answers |
| `fresh` | nothing: a new attempt from the damaged description |

Repairs run only on attempts that fail a visible test, as the controller would see them
(537 of 1,686 damaged-description attempts). Another 209 pass the visible tests but fail
hidden ones; they are not repaired.

## Command

Run from the repository root:

```bash
python -m repro.adapters.run prepare --dataset humanevalcomm --out repro/data/humanevalcomm_tasks
modal run --detach repro/modal/ask_pilot.py::hec_main --tasks repro/data/humanevalcomm_tasks --out /results/ask_hec_q9_t07_32b
modal volume get fr-results ask_hec_q9_t07_32b/eval <run>/
modal volume get fr-results ask_hec_q9_t07_32b/logs <run>/
```

## Results

118 train problems, 3 samples, 2,040 rows (`eval/trajectories.jsonl`). Rates are % of
failed attempts fixed (strict: visible and all hidden tests), 95% CIs from 1,000 bootstrap
draws over problems. From `eval/summary.json` unless noted.

**Damaged descriptions, 537 failed attempts on 86 problems:**

| Condition | Fixed | vs `none` |
|---|---|---|
| `none` (plain repair) | 17.7% [12.8, 23.8] | |
| `fresh` (new attempt) | 4.3% [2.4, 6.6] | |
| `ask_q` (realistic user) | 35.4% [28.9, 43.0] | **+17.7 [11.5, 24.3]** |
| `ask` (whole description) | 67.0% [56.9, 77.8] | +49.3 [39.2, 59.9] |

- **Pre-registered decision: `ask_q` is above the bar.** The CI's lower end, 11.5, is above
  6.5. The realistic user keeps about a third of the ceiling's gain (17.7 of 49.3 points).
  (`ask_q`'s 35.4% being exactly twice `none`'s 17.7% is a coincidence: 190 vs 95 of 537.)
- By reach (problems the model solves when the description is intact in ≥ 50% of samples):
  within reach, 413 attempts on 73 problems, `ask_q − none` +20.3 [12.6, 28.6]; beyond
  reach, 124 attempts on 13 problems, +8.9 [2.2, 17.8].
- By damage category (from the trajectories, no CIs; small cells):

  | Category | Failed attempts | `none` | `ask_q` | `ask` |
  |---|---|---|---|---|
  | 1a ambiguous | 111 | 24% | 44% | 75% |
  | 1c inconsistent | 38 | 21% | 32% | 24% |
  | 1p incomplete | 124 | 5% | 39% | 73% |
  | 2ac | 157 | 31% | 35% | 65% |
  | 2ap | 51 | 2% | 16% | 59% |
  | 2cp | 41 | 5% | 37% | 88% |
  | 3acp | 15 | 20% | 20% | 60% |

  The realistic user helps most where information is missing (1p, 2cp) and least when
  ambiguity and inconsistency combine (2ac, 3acp).
- End to end on all 1,686 damaged-description attempts (first attempt, then one repair
  after a visible failure; from the trajectories): first attempt 55.8%; plain repair 61.4%;
  `ask_q` 67.0%; `ask` 77.1%; `fresh` 57.1%.
- A fresh attempt is the worst recovery here (4.3%), unlike on LCB, where it matches repair
  (Q7, A4). A new attempt from the same damaged description repeats the misunderstanding;
  the visible-test feedback in a repair at least shows the intended behavior.
- The simulated user's own rating of the agent's questions: 229 good (3), 261 fair but
  unable to recover the requirement (2), 47 no questions (1).

**Rates for Tara's controller (train split, E6):**

| Parameter | Default | Measured |
|---|---|---|
| `repair_success` | 0.40 | 0.177 [0.128, 0.238] |
| P(fixed after asking), realistic user | 0.75 × 0.65 + 0.25 × 0.20 = 0.54 | 0.354 [0.289, 0.430] |
| P(fixed after asking), whole description | | 0.670 [0.569, 0.778] |

The measured 0.354 already averages over the user's good and bad answers. Her `Priors`
computes P(fixed after asking) = `human_reliability` × `helpful_repair` + (1 −
`human_reliability`) × `misleading_repair`. So plug it in as `helpful_repair` = 0.354 with
`human_reliability` = 1, or as `helpful_repair` ≈ 0.405 with her defaults (0.75, 0.20).
`summary.json`'s note ("assumes the useful hint draw") would count the unreliability twice;
the note is corrected in `hec_pilot.py` for later runs.

**What it means for the cost of asking.** In Tara's units (+10 / −10), with the realistic
user an ask costs the human's answer (her default 1.3) plus the agent's question-writing call,
one model call (0.9). Asking after a visible failure is then worth 20 × 0.177 − 1.3 − 0.9 =
**+1.3** (CI for the value: +0.1 to +2.7). Break-even human cost is 2.6 [1.4, 4.0], down from
about 7–9 with Q8's whole-description user, which needs no question call. At human cost 1.3,
asking pays if P(fixed after asking) is above 0.177 + 2.2 / 20 = 0.287. So whether the E6
controller should ask depends on the human cost: at 1.3 it should ask after a visible failure
on these problems, by a thin margin; at 3 it should not. (A first version of this paragraph
left out the question call and gave +2.2 and 3.5; corrected after an audit.)

## Checks

- Every row records T = 0.7 / 4,000 tokens; 2,040 rows (680 tasks × 3), all status ok, no call
  errors. 8 of 2,220 repair calls hit the 4,000-token limit.
- Q8 at T = 0.2 vs Q9 at T = 0.7: plain repair 18.3% vs 17.7%, whole description 64.9% vs
  67.0%, `ask − none` +46.6 vs +49.3. Temperature barely moved Q8's results.
- User answers: 93.2% parse in HumanEvalComm's format. `answer_has_code` (40.4%) is a loose
  flag. I read the flagged answers: they hold inline snippets such as "`count_up_to(0)`
  should return `[]`", taken from the original description's examples. None contains an
  implementation (no indented `return`, loop or `if` lines in any of the 218). Flagged
  answers help more (+26.6 vs +11.6 points over `none`), consistent with being more specific.
- `none` and each ask condition start from the same code with the same repair seed, so
  `ask_q − none` is a paired difference.

## Caveats

- **The user is simulated by the same model.** It sees the original description and answers
  well when the question is good. Real users are slower, vaguer and sometimes wrong
  (FallibleUser; Ask Precisely, Assume Wisely). Treat 0.354 as optimistic and sweep it in E6
  down to 0.177; at human cost 1.3 asking pays above 28.7% (with the question call). In 47 asks (8.8%) the user
  returned empty answers to reasonable questions (+0.0 points there); the gain tracks question
  quality (good +29.7, fair +10.3). Whether to use a different or degraded user, or a small
  human check: `EXPERIMENT_LOG.md` 2026-12-04 15:25.
- **The placebo cell is too small.** Only 20 failed attempts on intact descriptions (7
  problems, all beyond reach), so "asking helps only when the description is damaged"
  isn't tested: `ask_q` +10.0 [0, 23.8] there; effect beyond placebo +7.7 [−6.9, 20.2].
  The controller won't know whether a description is damaged.
- **Only first-attempt failures.** The controller may ask after a failed repair; the effect
  there is not measured.
- **Contamination.** HumanEval (2021) is very likely in Qwen2.5's training data (`HEC_SPEC.md`
  section 4). The original-description pass rate is 88.7%. The damage is new, but the model
  may recognise the problem once the description is clarified, which could inflate `ask`
  and `ask_q`.
- Train split only. The eval split (39 problems) is untouched and reserved for the E6
  controllers.

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `code.diff` | uncommitted changes at launch |
| `split_manifest.json` | task-file manifest |
| `eval/trajectories.jsonl` | one row per (task, sample): first attempt, the four repairs, questions and user answers |
| `eval/summary.json` | `hec_pilot_v2` summary (CIs, decision, rates for Tara) |
| `logs/vllm.log` | server log |
| `logs/modal_app.log` | Modal app log tail |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

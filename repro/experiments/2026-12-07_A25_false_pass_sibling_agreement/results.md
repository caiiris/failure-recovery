# A25: Can agreement between first attempts detect wrong code that passes the visible tests?

| | |
|---|---|
| Date | 2026-12-07 |
| Owner | iris |
| Component | analysis |
| Status | pilot |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, entry "2026-12-07 02:50" |
| Code | `f09b0cf` plus `repro/analysis/sibling_agreement.py` and its test (uncommitted when run) |

## What and why

In R5, a wrong first attempt that passes the visible tests is not recovered by any rule or by
the POMDP (0 of 314 on HumanEvalComm, 0 of 109 on `lcb_user`; one ablation, `pomdp_constant`,
fixes 1 of 109 at G = 0): the agent's only observation says "pass". Two questions:

1. What would an observation that detects these cases be worth, in paper units?
2. Is a cheap one available? The simplest candidate: draw the first attempt again and check
   whether the attempts return the same values on the same inputs.

What it checks: whether the blind spot can be closed without new information from outside.
It would count as "yes" if a flag from sibling agreement were right often enough to act on:
giving up on a flag pays only if P(wrong | flag) > (50 + G) / 100, before the flag's own cost.

## Setup

No model calls. Inputs: R5's tape (each task's 3 first attempts, same prompt, different seeds,
with their visible and hidden grades) and R5's episodes. Each attempt is executed on

- **hidden inputs**: the inputs of the hidden tests (HumanEvalComm: all EvalPlus inputs;
  `lcb_user`: the 12 private tests). The agent never has these. They show what agreement
  between these 3 attempts reveals with the grader's own inputs. This is a reference, not a
  strict bound: other inputs could still separate two attempts that fail the same hidden tests.
- **mutated inputs**: up to 10 small changes of each visible-test input (about 23 per task).
  The agent could build these itself; no expected value is needed.

Return values are compared after rounding floats to 6 significant digits; any exception counts
as one value. Detectors, for an attempt that passes the visible tests:

| Name | Flags the attempt when |
|---|---|
| `vis` | a sibling fails the visible tests |
| `mut` | a sibling fails the visible tests or returns a different value on a mutated input |
| `hid` | a sibling returns a different value on a hidden input |

`_1` uses one sibling (mean over the two), `_2` both (flag if either differs). Cost of a
sibling: one fresh attempt and one test, 6.5. Bootstrap over problems, 2,000 resamples, 95%.

## Command

Run from the repository root:

```bash
E=repro/experiments/2026-12-07_A25_false_pass_sibling_agreement
R=repro/experiments/2026-12-05_R5_e1_full_32b/eval
# the tape was downloaded from the Modal volume fr-results to repro/data/e1/r5_tape (not in git)
.venv/bin/python -m repro.analysis.sibling_agreement run --tape repro/data/e1/r5_tape/hec/tape \
    --tasks-dir repro/data/e1/hec --out $E/outputs/outputs_hec.json.gz
.venv/bin/python -m repro.analysis.sibling_agreement run --tape repro/data/e1/r5_tape/lcb_user/tape \
    --tasks-dir repro/data/e1/lcb_user --out $E/outputs/outputs_lcb_user.json.gz
.venv/bin/python -m repro.analysis.sibling_agreement analyze --outputs $E/outputs/outputs_hec.json.gz \
    --episodes $R/episodes_hec.jsonl.gz --out $E/eval/agreement_hec.json > $E/eval/agreement_hec.txt
.venv/bin/python -m repro.analysis.sibling_agreement analyze --outputs $E/outputs/outputs_lcb_user.json.gz \
    --episodes $R/episodes_lcb_user.jsonl.gz --out $E/eval/agreement_lcb_user.json > $E/eval/agreement_lcb_user.txt
```

## Results

All numbers from `eval/agreement_hec.txt` and `eval/agreement_lcb_user.txt`.

**1. What a perfect detector is worth** (flag means give up; per episode, over `test_only`):

| G | HumanEvalComm | `lcb_user` |
|---|---|---|
| 0 | 5.8 [4.3, 7.5] | 6.9 [5.2, 8.7] |
| 25 | 2.9 [2.1, 3.8] | 3.4 [2.6, 4.4] |
| 50 | 0 | 0 |

This is the gain from giving up instead of submitting; it is not the value of fixing these
episodes. For scale, the planner's largest gain over the best fixed rule in R5 is 1.7, at
G = 25 on HumanEvalComm, where the perfect detector is worth 2.9. A perfect detector could
cost up to 8.0 (HumanEvalComm) or 13.6 (`lcb_user`) per use at G = 0 and still pay.

**2. The errors are shared between attempts.** For a wrong attempt that passes the visible tests:

| | HumanEvalComm | `lcb_user` |
|---|---|---|
| wrong passing attempts | 314 | 109 |
| a sibling is also wrong and passing | 86% | 64% |
| a sibling is the same code | 38% | 9% |
| two wrong passing siblings return the same value on every hidden input | 84% | 64% |
| leaving out identical code: a sibling is also wrong and passing | 77% (388 pairs) | 61% (198 pairs) |
| leaving out identical code: same value on every hidden input | 71% | 58% |

The sharing is partly low sampling diversity (identical code) and partly task-level: without
conditioning, a first attempt is wrong and passing in 11.6% and 13.7% of episodes. On
HumanEvalComm it is not specific to damaged descriptions: a sibling is also wrong and passing
in 74% of pairs on the original descriptions (31 wrong passing attempts of 441 passing, 7.0%)
and 87% on the damaged ones (283 of 1,523, 18.6%).

**3. Detectors** (n = 1,964 passing attempts on HumanEvalComm, 401 on `lcb_user`):

| | Detector | Catches (of wrong) | False alarms (of correct) | P(wrong given flag) | P(wrong given no flag) |
|---|---|---|---|---|---|
| HumanEvalComm | `vis_2` | 0.09 [0.05, 0.13] | 0.04 [0.03, 0.05] | 0.29 [0.17, 0.42] | 0.15 |
| | `mut_2` | 0.29 [0.19, 0.40] | 0.08 [0.06, 0.11] | 0.41 [0.27, 0.54] | 0.13 |
| | `hid_2` | 0.39 [0.28, 0.50] | 0.07 [0.05, 0.08] | 0.53 [0.42, 0.63] | 0.11 |
| `lcb_user` | `vis_2` | 0.44 [0.32, 0.60] | 0.13 [0.08, 0.19] | 0.56 [0.43, 0.69] | 0.19 |
| | `mut_2` | 0.66 [0.52, 0.80] | 0.23 [0.16, 0.32] | 0.51 [0.40, 0.64] | 0.14 |
| | `hid_2` | 0.76 [0.63, 0.89] | 0.15 [0.10, 0.21] | 0.66 [0.55, 0.76] | 0.10 |

Without a flag, P(wrong given pass) is 0.16 on HumanEvalComm and 0.27 on `lcb_user`.

**4. Value of acting on a flag by giving up**, per episode, G = 0 (the most favourable price):

| | Detector | If the flag were free | Net of the siblings' cost |
|---|---|---|---|
| HumanEvalComm | `mut_2` | −0.8 [−1.9, 0.3] | −10.3 [−11.6, −9.0] |
| | `hid_2` | 0.3 [−0.6, 1.2] | −9.2 [−10.2, −8.2] |
| `lcb_user` | `vis_1` | 0.6 [−0.3, 1.5] | −2.7 [−3.7, −1.7] |
| | `mut_2` | 0.3 [−1.8, 2.4] | −6.3 [−8.5, −4.1] |
| | `hid_1` | 2.1 [0.9, 3.4] | −1.2 [−2.4, 0.1] |
| | `hid_2` | 2.5 [0.7, 4.3] | −4.0 [−5.9, −2.1] |

At G = 25 and 50 no detector gains even when free (the flag would have to be right 75% and
100% of the time): every point estimate is negative, and only `hid_1` on `lcb_user` at G = 25
has an interval that reaches 0 (−0.9 [−2.0, 0.3]).

**5. Picking instead of giving up.** Among tasks with a passing attempt, submitting from the
largest group of passing attempts that agree on the mutated inputs is correct as often as a
random passing attempt: 0.834 against 0.834 on HumanEvalComm (difference CI [−0.003, 0.004],
690 tasks), 0.672 against 0.672 on `lcb_user` (161 tasks). On `lcb_user`, in all 17 tasks where
three passing attempts split 2 to 1, both groups have the same correctness (9 both correct,
8 both wrong).

**Reading.**

- HumanEvalComm: the three attempts mostly share one error, so drawing again mostly reproduces
  it, and even with the hidden inputs agreement catches 39%. This fits a missing-information
  cause on the damaged descriptions, but we did not measure the cause, and the sharing is also
  high on the original descriptions. Whether asking after a pass would fix these was not run.
- `lcb_user`: the errors differ more between attempts, and with good inputs agreement catches
  76%. With inputs the agent can make itself the flag is right about half the time. That is
  twice the base rate, but the only response E1 has is to give up, which needs more than 50%
  at G = 0 and 75% at G = 25, and the siblings cost more than the flag returns.
- So detecting the blind spot is worth 6 to 7 points at G = 0 (3 at G = 25), and this
  detector (3 samples, naive inputs, give up on a flag) does not earn it at E1's prices. With
  agent-made inputs the free-of-cost gain at G = 0 is unresolved (intervals include 0), not
  shown negative; it is the siblings' cost that makes the net clearly negative. The gap between
  `mut` and `hid` on `lcb_user` suggests better inputs would help; a response that repairs
  instead of quitting would change the arithmetic. Neither was tested.

## Checks

- The runner reproduces the tape's hidden grade for 2,648 of 2,654 attempts on HumanEvalComm and
  760 of 764 on `lcb_user` (the rest ran out of the 30 s budget or sit at a time limit; 43 and 31
  attempts have incomplete hidden outputs and are compared on the inputs that ran).
- Two correct siblings return different values on a hidden input in 4 of 1,581 pairs on
  HumanEvalComm and 0 of 270 on `lcb_user`.
- Counts match R5: 314 and 109 wrong passing first attempts; 2,697 and 795 episodes.
- Mutated inputs could not be built for 30 HumanEvalComm tasks (visible-test arguments that
  are not literals); none of them has a wrong passing attempt.
- `repro/tests/test_sibling_agreement.py` (14 tests): comparison of values, mutated inputs, the
  subprocess on good, wrong, slow and broken code, detector rates, values, majority picks and the
  identical-code exclusion on hand-checked cases. Not covered by tests: `run` end to end on real
  task files (checked instead by the grade reproduction above).

## Caveats

- A time limit hit under load can differ between two runs of different code and count as a
  disagreement (86 of 36,814 mutated-input calls of correct HumanEvalComm attempts timed out).
- Three attempts per task at temperature 0.7. More samples or a different model as the sibling
  were not tried.
- The mutated inputs are naive and can break a task's input constraints, where two correct
  programs may differ (false alarms: 9 of the 17 split tasks on `lcb_user`). Inputs written by
  the model were not tried (needs model calls); `hid` bounds what better inputs could do with
  these 3 attempts.
- The value assumes the flag's only use is to give up, and that siblings cost E1's prices
  (fresh attempt 4.5, test 2). In R5's `probe_repair_pass` episodes, repairing passing code fixed
  9 of 108 (HumanEvalComm) and 4 of 109 (`lcb_user`) wrong passing attempts, so repair on a flag
  would not change the sign.
- Asking after a flag was not measured (needs GPU). On HumanEvalComm that is the open case.
- R5 is `pilot` (unaudited), so this is too.
- Model-written code ran in a plain subprocess with time limits, as in the harness runner.

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `outputs/outputs_{hec,lcb_user}.json.gz` | per attempt: grades and a hash of each return value (no task text) |
| `eval/agreement_{hec,lcb_user}.json` | all rates, values and intervals |
| `eval/agreement_{hec,lcb_user}.txt` | the same as tables |
| `logs/` | run stage logs |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

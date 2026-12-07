# A26: E1 headline against pass-gated ask rules, and headroom

| | |
|---|---|
| Date | 2026-12-07 |
| Owner | iris |
| Component | analysis |
| Status | pilot |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, entry "2026-12-07 03:36" |
| Code | `repro/analysis/e1_baseline_checks.py` and its test (uncommitted when run) |

## What and why

An outside review of the paper asked whether the ask rules submit code they know fails, which
would make them weak baselines, and how much room is left above the planner. Both can be
answered from R5's exported episodes with no model calls.

What it checks: R5's primary result (POMDP minus the cross-fitted best rule, +1.7 [0.9, 2.5] on
HumanEvalComm at G = 25). It fails if the margin is no longer clearly above 0 once the ask
rules stop submitting unverified code.

These comparisons were chosen after seeing R5's results. They are descriptions, not
preregistered tests.

## Setup

- **Unverified submit:** the episode ends with `submit` and the action before it is not a passing
  test. `always_ask` and `fixed_escalation` do this when the action budget runs out
  (`src/real_policies.py`: `"debug" if repairs_left else "submit"`, and `submit` at
  `remaining == 0`). `fixed_retry` and `fixed_resample` give up instead.
- **Gated rule:** the same rule, but it gives up instead of an unverified submit. Every earlier
  action is identical, so its utility is exact: −G − action cost. No replay or model call.
- **Hindsight:** per task, repeat and G, the best utility reached by any saved policy's episode.
  It uses the hidden grade, so no agent can reach it; it bounds what choosing among saved paths
  could give.
- **Clairvoyant:** knows whether the first attempt is correct; submits it or gives up at once.
- Unit = problem, 95% bootstrap over problems, paired by (task, repeat), as in `e1_summary`.

## Command

```bash
E=repro/experiments/2026-12-07_A26_e1_gated_rules_and_headroom
R=repro/experiments/2026-12-05_R5_e1_full_32b/eval
.venv/bin/python -m repro.analysis.e1_baseline_checks --episodes $R/episodes_hec.jsonl.gz --out $E/eval/checks_hec
.venv/bin/python -m repro.analysis.e1_baseline_checks --episodes $R/episodes_lcb_user.jsonl.gz --out $E/eval/checks_lcb_user
```

## Results

From `eval/checks_hec.txt` and `eval/checks_lcb_user.txt`.

**1. The ask rules submit unverified code.** Share of episodes: `always_ask` 3.9% and
`fixed_escalation` 4.3% on HumanEvalComm; 19.0% and 21.5% on `lcb_user`. The other rules: 0
(except `submit_untested`, by design). The POMDP: 0 at G = 0 and 25; 20.2% on HumanEvalComm and
100% on `lcb_user` at G = 50, where it chooses to (submitting wrong code costs the same as quitting).

**2. Utility of the ask rules, as run and gated:**

| | G | `always_ask` | gated | `fixed_escalation` | gated | POMDP |
|---|---|---|---|---|---|---|
| HumanEvalComm | 0 | 18.9 | 20.6 | 18.9 | 20.5 | 22.5 |
| | 25 | 16.7 | 17.5 | 16.7 | 17.2 | 17.8 |
| | 50 | 14.5 | 14.3 | 14.5 | 13.9 | 14.7 |
| `lcb_user` | 0 | −13.7 | −4.7 | −14.2 | −3.7 | 9.5 |
| | 25 | −18.2 | −14.0 | −18.8 | −13.6 | −2.9 |
| | 50 | −22.8 | −23.3 | −23.3 | −23.6 | −13.3 |

**3. POMDP minus the best rule, HumanEvalComm** (on `lcb_user` every version is 0.0):

| Comparator | G = 0 | G = 25 | G = 50 |
|---|---|---|---|
| Cross-fitted best rule, rules as run (R5's primary) | 0.0 | 1.7 [0.9, 2.5] | 0.8 [−0.1, 1.7] |
| Cross-fitted best rule, gated rules added | 0.0 | 0.7 [−0.1, 1.5] | 0.8 [−0.1, 1.7] |
| `always_ask` as run | 3.6 [2.0, 5.4] | 1.1 [0.2, 2.0] | 0.2 [−0.8, 1.3] |
| `fixed_escalation` as run | 3.6 [1.8, 5.6] | 1.1 [0.6, 1.6] | 0.2 [−0.1, 0.6] |
| `always_ask` gated | 1.9 [0.6, 3.2] | 0.3 [−0.5, 1.2] | 0.4 [−0.6, 1.5] |
| `fixed_escalation` gated | 2.0 [0.5, 3.5] | 0.6 [0.4, 0.8] | 0.8 [0.5, 1.0] |

- R5's primary number is reproduced exactly (1.7 [0.9, 2.5]).
- It is larger than the margin over either ask rule alone (1.1), because the two rules are nearly
  tied and the cross-fit alternates between them by fold.
- With gated rules in the rule set, the cross-fit picks a gated ask rule on every fold at G = 25
  and the margin is 0.7 [−0.1, 1.5]: no longer clearly above 0.
- So R5 does not show that the planner beats a well-built ask rule on HumanEvalComm. It shows the
  planner is at least as good as every rule in every setting without being given the rule.

**4. On `lcb_user` the ask rules still lose after gating:** POMDP minus gated `always_ask` is 14.2
[12.1, 16.3], 11.1 [9.2, 13.0] and 10.0 [7.9, 12.1] at G = 0, 25, 50 (as run: 23.2, 15.4, 9.5).

**5. Headroom above the POMDP:**

| | G | Hindsight − POMDP | Clairvoyant − POMDP |
|---|---|---|---|
| HumanEvalComm | 0 | 7.0 [6.2, 8.0] | 7.9 [6.3, 9.5] |
| | 25 | 8.8 [7.5, 10.2] | 2.8 [0.8, 4.6] |
| | 50 | 9.4 [7.9, 10.9] | −4.0 [−6.0, −2.0] |
| `lcb_user` | 0 | 5.3 [4.3, 6.4] | 8.9 [7.2, 10.6] |
| | 25 | 7.5 [5.9, 9.2] | 5.4 [4.6, 6.3] |
| | 50 | 8.9 [6.6, 11.2] | 0.0 |

Knowing which saved path to take is worth 5 to 9 points; the planner's largest margin over a
rule set is 1.7. (Clairvoyant is negative at G = 50 on HumanEvalComm because it cannot repair.)

**6. Eq. 1 of the paper** (`eq1_p3`, inputs from A18): with p1 and p2 fixed, the model predicts
p3 = 1.2% on both sets (HumanEvalComm π = 0.23, r = 0.77; `lcb_user` π = 0.10, r = 0.54).
Observed: 1.2% [0.3, 2.5] on `lcb_user`, 2.9% [1.3, 4.7] on HumanEvalComm. The two-kinds model
fits `lcb_user` and under-predicts round 3 on HumanEvalComm.

## Checks

- Reproduces R5's primary differences at all six settings (0.0, 1.7 [0.9, 2.5], 0.8 [−0.1, 1.7];
  0.0 three times) and the chosen rules by fold.
- `repro/tests/test_e1_baseline_checks.py` (4 tests): the gate on verified, unverified and
  give-up episodes, headroom rows, Eq. 1 against a closed form, a toy set end to end.

## Caveats

- Post hoc. The gated rules were defined after seeing the results, to answer a reviewer.
- A gated rule that used its last action to test instead of repairing might do better still; not
  scored (needs test results the tape may not have).
- The gate also gives up on code that would have been correct (it cannot know). That is why it
  lowers the ask rules slightly at G = 50.
- Hindsight is not an achievable policy.
- R5 is `pilot` (unaudited), so this is too.

## Files

| Path | What |
|---|---|
| `config.json` | setup |
| `eval/checks_{hec,lcb_user}.json` | all numbers and intervals |
| `eval/checks_{hec,lcb_user}.txt` | the same as text |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

# A16: E6 with a priced give-up, swept from 0 to 50 (offline, Q12 and Q13)

| | |
|---|---|
| Date | 2026-12-05 |
| Owner | iris |
| Component | analysis |
| Status | pilot (uncommitted code) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, entries "2026-12-05 14:05" and "2026-12-05 14:42" |
| Code | `8fbe2b6` plus `give_up_value` in `repro/adapters/costs.py`, `--penalties` and the test-and-quit rule in `repro/analysis/e6_give_up.py`, the repaired-code false-pass fix in `repro/adapters/ask_rates.py`, tests in `repro/tests/test_e6_give_up.py` and `test_ask_rates.py` |

## Question

A15 gave give-up the paper's value, 0. Leaving a task unsolved may cost something, though: the user still needs working code. Price it at G paper units, so give-up is worth −G. At G = 50 (= C_ver), giving up is no better than submitting failing code, so G = 50 is her column without give-up (Q12 and Q13 as run). Between the two ends, where does asking start to beat quitting?

## Method

- `PaperPriors.give_up_value` (default 0, so every existing result is unchanged) is the planner's value of giving up. Here it is −G/5 in her units.
- A15's walk was rerun with G = 0, 10, 20, 30, 40, 50. A give-up scores −G minus the actions already paid. Everything else is as in A15. At G = 50 every policy reproduces its as-run utility, which checks the sweep.
- Between G = 30 and 40 the planners start to mix quitting and trying, and those episodes leave the recording. So the comparison uses the fixed rule the planners turn into, "test once, submit on a pass, give up on a failure" (test-and-quit). It is scored exactly from each episode's first attempt. Each ask or repair rule is compared with it on that rule's own episodes, so the pairs share the first attempt.
- Tasks complete at every cost, damaged descriptions, 95% bootstrap over problems.

## Results

`eval/sweep_Q13.txt` (main) and `eval/sweep_Q12.txt`; per-G tables in `eval/give_up_*_G*.txt`.

**Each rule minus test-and-quit, Q13** (paper units; positive means the rule beats quitting):

| Human cost | Rule | G = 0 | G = 20 | G = 50 |
|---|---|---|---|---|
| 0.5 | always ask | −1.66 [−4.21, +0.44] | −0.08 [−2.33, +1.83] | +2.30 [−0.06, +4.46] |
| 0.5 | fixed escalation | −2.98 [−6.88, −0.03] | −0.68 [−3.78, +1.81] | +2.77 [+0.15, +5.58] |
| 1.3 | always ask | −2.33 [−5.70, +0.54] | −0.48 [−3.38, +2.12] | +2.30 [−0.46, +5.08] |
| 1.3 | fixed escalation | −2.89 [−6.17, −0.04] | −0.94 [−3.84, +1.47] | +1.98 [−0.72, +4.72] |
| 3 | always ask | −3.56 [−7.22, −0.51] | −1.81 [−5.02, +0.75] | +0.80 [−2.14, +3.22] |
| 3 | fixed escalation | −3.95 [−7.99, −0.88] | −1.95 [−5.33, +0.65] | +1.05 [−1.87, +3.63] |
| 5 | always ask | −5.51 [−10.56, −1.19] | −3.59 [−7.76, −0.00] | −0.71 [−4.07, +2.11] |
| 5 | fixed escalation | −6.06 [−11.05, −1.74] | −4.05 [−8.39, −0.46] | −1.04 [−4.57, +1.85] |

- The differences move linearly with G, since only episodes that end on a failure change. Against test-and-quit, the ask rules gain 0.08–0.12 per unit of G, and never-ask with repairs (fixed retry) about 0.04.
- Where asking draws even with quitting (point estimates, Q13): about G = 20 (always ask) to 30 (fixed escalation) at human costs 0.5 and 1.3; about 40 at cost 3; above 50 at cost 5. Q12: about 12 to 29 at cost 0.5, 21 to 23 at 1.3, 40 to 46 at 3, 44 to 51 at 5.
- Resolved ends: quitting beats both ask rules at G = 0 for costs 3 and 5, and fixed escalation at every cost. At cost 5, quitting beats both rules up to G = 10 (always ask at G = 20 only borderline, upper end −0.00). At G = 50, fixed escalation beats quitting at cost 0.5 (+2.77 [+0.15, +5.58]; Q12 always ask +3.78 [+0.18, +8.03]). Everything in between is unresolved.
- Never-ask with repairs (fixed retry) is at or below test-and-quit at every G and cost (point estimates −2.47 to +0.09). It is resolved only at low G; at G = 50 it is −0.98 to +0.09.
- The planners' own switch: one-step VoI quits at the first failure up to G = 30 at costs 1.3, 3 and 5 (up to 20 at 0.5), and starts to try at G = 40. Her POMDP and `pomdp_rounds` leave the recording at most G values and are not scored there.
- `pomdp_rounds` after the false-pass fix (0.068 only for repairs of failing code): at G = 0 it quits at the first failure like the others at costs 1.3, 3 and 5 (21.55, 21.43, 21.46) and no longer repairs a passing first attempt. At cost 0.5 and G = 0 it does something new at the first failure, which leaves the recording. At cost 3 it is scoreable up to G = 30 (19.40, 18.26, 17.12 at G = 10, 20, 30). Before the fix it wanted to repair passing first attempts at low G. Only its rows changed.

## Reading

- The value of asking on HumanEvalComm depends on what an unsolved task costs. If leaving a task unsolved costs nothing (G = 0, the paper's convention), testing once and quitting beats asking. If it costs as much as a reviewed wrong answer (G = 50, her column), asking beats quitting when the human is cheap. The crossover is around G = 20–30 for a cheap human and rises with the human's price.
- With 36–39 problems, most of the range between the ends is unresolved. These data support "it depends on G, with a crossover near 20–30 for a cheap human". They do not support a single answer for E6.
- For the report: present E6 as a function of G, or state G as an assumption, rather than choosing between "no give-up" (Q12, Q13) and "give-up worth 0" (A15).

## Caveats

- Offline from Q12 and Q13; her column only; the same limits as A15 (no live give-up run, though the runner now takes `--give-up-penalty`; simulated user, pilot runs, Q13 incomplete).
- Test-and-quit is scored exactly. The planners between G = 30 and 40 are not, because they leave the recording.
- The cost runs differ in their first attempts (Q12: 86% identical), so the planner's switch and the crossovers are compared across runs only loosely.

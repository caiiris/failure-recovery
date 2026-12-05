# Q4: Is it the wording? Deeper-problem repair prompt and ask prompts, Qwen2.5-Coder-32B

| | |
|---|---|
| Date | 2026-12-03 |
| Owner | iris |
| Component | ask |
| Status | pilot (uncommitted code) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 7, entry "2026-12-03 02:35: Q4, wording checks" (launch: "2026-12-03 01:50") |
| Code | `a1d629d` plus uncommitted changes in `code.diff` (includes the new, untracked `repro/ask/` files) |

## What and why

On Q2's 104 failed attempts, does telling the model the failing test may be a symptom of
a wrong approach raise repair success, and does telling it a knowledgeable user is
available (or giving it Okanagan's separate question step) make it ask?

What it checks: Q2 found no hint helps and the model never chose to ask. Q2's
`results.md` (section "Interpretation") argues this may come from the wording: the repair
prompt only says "fix this failing test", and the ask prompts never say a user who knows
more is available. If `deeper` beats Q2's `none`, the shared repair prompt is costing
repair success; if the model asks under `clarify_hec_user` or `okanagan`, Q2's 0/208 was
the prompt, not the model.

## Setup

Same pool, model, decoding, seeds and grading as Q2 (`config.json`; design in
`repro/ask/HINT_PILOT_SPEC.md`). New conditions in `repro/ask/hint_pilot.py`:

| Condition | Compared with (Q2) | Change |
|---|---|---|
| `deeper` | `none` | the repair prompt gets `DEEPER` before "Fix the code.": the failing test may be only a symptom; hidden tests exist, so fixing this input is not enough; if the approach is wrong, write a new solution with a correct approach |
| `test_hint_deeper` | `test_hint` | the same paragraph, with the test hint |
| `clarify_hec_user` | `clarify_hec` | the repair context ends with "A user who knows exactly how the solution must behave, including on tests you cannot see, is available to answer clarifying questions." |
| `okanagan` | `clarify_hec`, `clarify` | HumanEvalComm's Okanagan question prompt verbatim (`OK_PROMPT_CLARIFY_Q`, `NO_QUESTIONS` allowed) with the repair context as the problem; asked = no "no_questions" in the reply (their test); questions go to the user and into the repair's hint slot as in `clarify` |

The repair seed equals Q2's for the same attempt and sample, so each new condition is
paired with Q2's rows. Q2's `none` and `test_hint` rows are not rerun.

## Command

Run from the repository root:

```bash
modal deploy repro/modal/ask_pilot.py
python -c "import modal; from pathlib import Path; modal.Function.from_name('fr-ask-pilot','run').spawn(Path('repro/experiments/2026-12-02_Q1_hint_pilot_smoke_7b/eval/pool.jsonl').read_text(), '/results/ask_q4_wording_32b', 2, 16, 'deeper,test_hint_deeper,clarify_hec_user,okanagan', 0)"
modal volume get fr-results ask_q4_wording_32b/eval/trajectories.jsonl repro/experiments/2026-12-03_Q4_ask_wording_32b/eval/
```

Local smoke before launch (7B, 2 attempts, all four conditions): runs end to end; not kept.
Combined summary with Q2's rows:

```bash
cat repro/experiments/2026-12-02_Q2_hint_pilot_32b/eval/trajectories.jsonl \
    repro/experiments/2026-12-03_Q4_ask_wording_32b/eval/trajectories.jsonl > /tmp/q2q4.jsonl
.venv/bin/python -m repro.ask.hint_pilot summarize /tmp/q2q4.jsonl \
    --out repro/experiments/2026-12-03_Q4_ask_wording_32b/eval/summary_with_q2.json
```

## Results

From `eval/summary_with_q2.json` (Q4's rows plus Q2's, same seeds): 208 repairs per
condition (104 attempts × 2 samples), 39 problems; CIs bootstrap over problems.

| Condition | Repair success [95% CI] | Difference [95% CI] | Asked | Hint test now passes |
|---|---|---|---|---|
| `none` (Q2) | 4.8% [1.4, 9.4] | | | 20.7% |
| `deeper` | 6.2% [2.3, 11.3] | vs `none`: +1.4 [−2.4, +5.7] | | 29.8% |
| `test_hint` (Q2) | 3.4% [0.9, 6.7] | vs `none`: −1.4 [−4.6, +1.4] | | 24.0% |
| `test_hint_deeper` | 6.7% [2.4, 11.8] | vs `test_hint`: +3.4 [+0.5, +6.5]; vs `none`: +1.9 [−0.5, +4.8] | | 29.8% |
| `clarify_hec` (Q2) | 2.9% [0.5, 6.2] | vs `none`: −1.9 [−5.6, +1.4] | 0/208 | 25.0% |
| `clarify_hec_user` | 2.9% [0.5, 6.1] | vs `none`: −1.9 [−5.9, +1.0] | 0/208 (3 routed, all code with an explanation) | 21.2% |
| `okanagan` | 4.3% [1.5, 7.7] | vs `none`: −0.5 [−2.9, +2.0] | 90/208 (43%) | 25.5% |

- **Whether the model asks depends on how the choice is set up, not on being told a user
  is available.** Adding "a user who knows exactly how the solution must behave ... is
  available" to HumanEvalComm's code-or-ask prompt changed nothing: no questions in
  208 repairs. The 3 responses routed to the user were explanations followed by code,
  not questions. A separate step whose only job is "ask clarifying questions or return
  NO_QUESTIONS" (Okanagan's) made it ask in 90/208 repairs (43%; 13 of these also
  contained code).
- **Asking still does not help.** `okanagan` repairs succeed 4.3% of the time, against 4.8%
  with no hint. The user's answers contained the hint test's expected output in 11 of 90
  dialogues. Repairs after asking succeed more often (6.7%) than repairs where it
  declined (2.5%), but the model decides when to ask, so this compares different attempts,
  not the effect of asking.
- **The "deeper problems" paragraph helps a little at most.** Alone it adds +1.4 points (CI
  includes 0). With the test hint it adds +3.4 over the test hint alone, the only
  difference in Q2 and Q4 whose CI excludes 0; but that mostly cancels the test hint's
  own −1.4, and against no hint it is +1.9 (CI includes 0). With seven comparisons across
  Q2 and Q4, one interval excluding 0 is weak evidence. It does change behavior: repairs
  returning the original code unchanged fall from 26 to 11 (`none` → `deeper`) and from
  25 to 18 (`test_hint` → `test_hint_deeper`), and the hint test is fixed 29.8% of the
  time in both deeper conditions (20.7% and 24.0% without).
- **The overall conclusion of Q2 stands.** No wording tried here raises repair success by
  more than about 2 points; the +14 points given by Tara's default hint priors remain far
  outside every CI.

## Checks

- Rows: 832 = 104 × 4 × 2, no failed requests; pool identical to Q2's (same sha256).
- Pairing: repair seeds equal Q2's for the same attempt and sample (`request_seed`;
  unit test `test_deeper_shares_the_repair_seed`), so Q2's `none` and `test_hint` rows are
  valid baselines. They were generated in an earlier server session, so vLLM batching
  nondeterminism adds some noise to the pairing.
- `OK_PROMPT_CLARIFY_Q` equals their source (`repro/tests/test_humanevalcomm.py`).
- Truncated repairs (4,000 tokens): 4 `deeper`, 0 `test_hint_deeper`, 0 `clarify_hec_user`,
  4 `okanagan`.

## Caveats

- Same limits as Q2: one repair round, 39 problems, the 32B as its own simulated user with
  HumanEvalComm's evaluator prompt (which talks about requirements, not the bug).
- Only one wording of each change was tried.
- `okanagan` here differs from their agent in one way: their question step never sees the
  generated code (their template has no `{code}` slot); ours sees the failed code and the
  test feedback, like every other condition.

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `code.diff` | uncommitted code at launch |
| `eval/pool.jsonl` | the 104 failed attempts (same as Q2) |
| `eval/trajectories.jsonl` | one row per repair for the four new conditions |
| `eval/summary.json` | summary of the four new conditions alone (written on Modal) |
| `eval/summary_with_q2.json` | summary of Q2's and Q4's rows together, with the paired differences above |
| `logs/vllm.log` | vLLM server log |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

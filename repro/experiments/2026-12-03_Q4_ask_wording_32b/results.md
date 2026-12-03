# Q4: Is it the wording? Deeper-problem repair prompt and ask prompts, Qwen2.5-Coder-32B

| | |
|---|---|
| Date | 2026-12-03 |
| Owner | iris |
| Component | ask |
| Status | running |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 7, entry "2026-12-03 01:50: why no hint helped (wording and prior work); Q4 launched" |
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

## Results

(Pending.)

## Checks

## Caveats

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `code.diff` | uncommitted code at launch |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

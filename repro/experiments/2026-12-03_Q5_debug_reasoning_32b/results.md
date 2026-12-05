# Q5: Does repair improve with reasoning before code and memory of earlier attempts? Qwen2.5-Coder-32B

| | |
|---|---|
| Date | 2026-12-03 |
| Owner | iris |
| Component | ask |
| Status | pilot (uncommitted code) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 7, "2026-12-03 19:25: Q5, results" (launch: "2026-12-03 16:25") |
| Code | `561868d` plus uncommitted changes in `code.diff` |

## What and why

Every repair prompt in R3, Q2 and Q4 says "output ONLY code" and shows only the latest
code, so the model cannot think about the bug and cannot see what it already tried. Q2
and Q4 found repair success around 5% whatever hint or wording was used. If debugging
cannot be made to work, E1 and E7 compare controllers that all end up testing and
submitting. This run tests the two levers not tried yet.

What it checks: whether reasoning before code (`reason`), more rounds of the current
repair (`multi_none`), or more rounds as one chat with reasoning (`multi_reason_history`)
raises repair success. Rule fixed before the results: an improvement counts if its 95% CI
over problems excludes 0; with three new comparisons, one that barely excludes 0 is weak.

## Setup

Q2's 104 failed first attempts (F1, 32B, 39 post-release LCB-medium problems), 2 samples
each, same model, decoding (T 0.7, 4000 tokens per call) and grading as Q2. Conditions
(`repro/ask/hint_pilot.py`):

| Condition | Rounds | Prompt |
|---|---|---|
| `none` (Q2) | 1 | adapter repair prompt: problem, previous code, first failing public test, "Fix the code. Output ONLY ..." |
| `reason` | 1 | same, but the last instruction asks to explain step by step why the code fails on the test, then give the code (last code block is used) |
| `multi_none` | up to 3 | `none`'s prompt each round, a fresh message with only the latest code and its feedback; stop when public tests pass (Tara's collection loop) |
| `multi_reason_history` | up to 3 | one chat: round 1 as `reason`, later rounds "Your new code still fails ..." with the new feedback plus the reasoning instruction |

Round 1 uses Q2's repair seed, later rounds seed + 10k. Success = the final code passes all
public tests and all hidden tests except Q2's hint test (same tests as Q2).

## Command

```bash
modal deploy repro/modal/ask_pilot.py
python -c "import modal; from pathlib import Path; modal.Function.from_name('fr-ask-pilot','run').spawn(Path('repro/experiments/2026-12-02_Q1_hint_pilot_smoke_7b/eval/pool.jsonl').read_text(), '/results/ask_q5_debug_32b', 2, 16, 'reason,multi_none,multi_reason_history', 0)"
cd /tmp && modal volume get fr-results ask_q5_debug_32b && cp ask_q5_debug_32b/eval/* <run>/eval/ && cp ask_q5_debug_32b/logs/vllm.log <run>/logs/
cat repro/experiments/2026-12-02_Q2_hint_pilot_32b/eval/trajectories.jsonl <run>/eval/trajectories.jsonl > /tmp/q2q5.jsonl
.venv/bin/python -m repro.ask.hint_pilot summarize /tmp/q2q5.jsonl --out <run>/eval/summary_with_q2.json
```

## Results

From `eval/summary_with_q2.json`: 208 repairs per condition (104 attempts × 2), 39
problems, CIs bootstrap over problems (B = 1000).

| Condition | Repair success [95% CI] | Difference [95% CI] | Success after round 1 / 2 / 3 | Problems ever solved |
|---|---|---|---|---|
| `none` (Q2) | 4.8% [1.4, 9.4] | | 4.8 | 6 |
| `reason` | 4.3% [1.4, 8.2] | vs `none`: −0.5 [−4.3, +3.3] | 4.3 | 6 |
| `multi_none` | 5.8% [1.4, 11.4] | vs `none`: +1.0 [−1.0, +3.4] | 4.3 / 5.3 / 5.8 | 6 |
| `multi_reason_history` | 9.1% [3.8, 15.4] | vs `multi_none`: +3.4 [−1.8, +9.2]; vs `none`: +4.3 [−0.9, +10.1] | 5.8 / 9.1 / 9.1 | 10 |

- **Reasoning alone does nothing** (−0.5 points). It fixes the shown test more often (30.8%
  vs 20.7%) without fixing more problems.
- **More rounds of the current repair add about a point.** 118 of its 563 repairs return
  the code unchanged; the second and third rounds mostly repeat the first.
- **Reasoning with memory is the best condition so far, but not resolved.** 9.1% against
  5.8% for the same number of rounds without it, and 10 problems solved against 6. The
  gain appears in round 2 (5.8% to 9.1%), where the model sees its own first attempt and
  explanation. Both CIs include 0, so by the rule above this is not established.
- **Even the best condition is far from Tara's default repair-success prior of 0.40.**

## Checks

- Rows: 624 = 104 × 3 × 2, no failed requests; pool identical to Q2's (sha256).
- Pairing: round 1 shares Q2's seed (unit test `test_debug_round_one_shares_the_none_seed`).
  Same-prompt, same-seed rows still differ: `multi_none` round 1 is 4.3% vs `none` 4.8%,
  and `multi_reason_history` round 1 is 5.8% vs `reason` 4.3%. vLLM batching is not
  deterministic, so pairing removes less noise than it would with fixed outputs.
- No chat hit the context limit (0 `context_length` stops).
- Truncation (4,000 tokens): 4/208 `reason`, 16/563 `multi_none`, **74/538 (14%)
  `multi_reason_history`** repairs. Mostly long but sensible answers (6 end in a repeated
  line). A truncated reply has no closed final code block, so its code is an earlier
  quoted block or unusable.

## Caveats

- 39 problems, one model, problems the 32B mostly cannot solve (a fresh sample is correct
  1.9% of the time on them; thread 4, 2026-12-03 16:30).
- Truncation works against `multi_reason_history`; a larger token budget might help it but
  costs more per call, which the controller's cost model would have to price.
- One wording of the reasoning instruction.
- The comparison against `none` uses Q2's rows from another server session.

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `code.diff` | uncommitted code at launch |
| `eval/pool.jsonl` | the 104 failed attempts (same as Q2) |
| `eval/trajectories.jsonl` | one row per repair episode, with every round's code, public results and success |
| `eval/summary.json` | summary of Q5's rows alone (written on Modal) |
| `eval/summary_with_q2.json` | Q2's and Q5's rows together, with the paired differences above |
| `logs/vllm.log` | vLLM server log |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

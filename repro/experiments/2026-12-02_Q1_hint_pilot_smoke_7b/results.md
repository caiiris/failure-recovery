# Q1: ASK pilot: do hints help repair? Smoke test (7B, Ollama)

| | |
|---|---|
| Date | 2026-12-02 |
| Owner | iris |
| Component | ask |
| Status | smoke |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 7, "2026-12-02 21:45: Q1, hint pilot smoke" |
| Code | `a1d629d` plus uncommitted changes (`code.diff`) and the new, untracked `repro/ask/` |

## What and why

Before building ASK (E6) we need to know whether a hint helps a repair at all: Tara's
controller's default priors have an ask raise repair success from 0.40 to about 0.54, but nothing
we have run measures it. Spec, the HumanEvalComm comparison and the tradeoffs:
`repro/ask/HINT_PILOT_SPEC.md`.

What it checks: that the pilot runs end to end (pool, the four repair conditions, the
simulated user, grading with the hint test held out, the summary) on a few problems
with a local model. It does not measure the effect: the real pilot uses the 32B model
on all 104 attempts.

## Setup

- Pool: F1's 104 failed first attempts (32B) on 39 post-release LCB-medium problems
  (`eval/pool.jsonl`, same pool as the real pilot). This run: 4 problems, one attempt
  each, picked with seed 42.
- Repairs, questions and the simulated user: local Ollama `qwen2.5-coder:7b-instruct`
  (Q4_K_M). So a 7B model repairs the 32B model's code; repair success is expected
  to be near 0.
- Conditions `none`, `test_hint`, `clarify`, `clarify_optional`, one sample each.
  Decoding: repairs T = 0.7 / 4000 tokens, questions 1000 tokens, user T = 0 / 1000.
- Difference from the shared setup: the model (7B instead of 32B).

## Command

```bash
.venv/bin/python -m repro.ask.hint_pilot pool --gen-dir repro/experiments/2026-12-02_F1_lcb_medium_32b_modal/qwen25_32b \
    --out repro/experiments/2026-12-02_Q1_hint_pilot_smoke_7b/eval/pool.jsonl --workers 8
.venv/bin/python -m repro.ask.hint_pilot run --pool repro/experiments/2026-12-02_Q1_hint_pilot_smoke_7b/eval/pool.jsonl \
    --out repro/experiments/2026-12-02_Q1_hint_pilot_smoke_7b/eval/trajectories.jsonl \
    --model qwen2.5-coder:7b-instruct --base-url http://localhost:11434/v1 --limit 4 \
    --conditions none test_hint clarify clarify_optional --workers 1
.venv/bin/python -m repro.ask.hint_pilot summarize repro/experiments/2026-12-02_Q1_hint_pilot_smoke_7b/eval/trajectories.jsonl \
    --out repro/experiments/2026-12-02_Q1_hint_pilot_smoke_7b/eval/summary.json
```

## Results

From `eval/summary.json` and `eval/trajectories.jsonl` (16 repairs, 4 problems: 3620,
3677, 3748, 3786):

- Repair success 0/4 in every condition. The hint test passed after repair in 1/4 for
  `none` and `clarify_optional`, 0/4 for `test_hint` and `clarify`.
- The 7B model mostly ignores hints. With the same seed, the repaired code was
  identical to `none` for 3/4 attempts under `test_hint`, 2/4 under `clarify` and
  3/4 under `clarify_optional`. In 2/4 attempts the "repair" under `none` returned the
  original code unchanged.
- `clarify` (forced): questions in 4/4; the user answered in the required format 4/4,
  with no code in any answer, and rated every question set 3 (Good).
- `clarify_optional`: communication rate 0/4 (the model answered `NO_QUESTIONS` every
  time), so the user was never called.

## Checks

- Pool: all 104 F1 records that fail public and hidden tests regrade the same with
  the shared grader; 0 dropped.
- Prompt sizes 592–1511 tokens over all 28 calls (16 repairs, 8 question calls, 4 user
  calls), every response ended with `finish_reason` stop, so Ollama's context limit
  did not cut anything.
- `pytest repro/tests`: 55 pass, including 8 new tests in `test_ask_pilot.py` (parsing,
  hint-test choice, held-out grading, the clarify flow, no user call without
  questions, the summary).

## Caveats

- Pipeline check only: 4 problems, one sample, a 7B model on 32B failures. No number
  here says anything about whether hints help.
- The user's question ratings look inflated: one set of questions (3620) was generic
  ("what happens when all elements are the same?") and still got 3. HumanEvalComm
  reports the same bias for its LLM evaluator; question quality is not used for any
  decision.
- In 3620 the user went beyond answering the questions and diagnosed the bug ("does
  not account for the fact that the operations can be performed on each element at
  most once"). The prompt allows explaining the expected output; whether this counts as
  too much help is an open design question for E6 (spec section 5).
- First attempt: the run was first made with three conditions, where `clarify` used
  the optional-question prompt; the 7B asked 0/4 times, which is why `clarify` was
  changed to forced questions and the optional version kept as `clarify_optional`.
  Those 12 rows are kept in `logs/trajectories.first_attempt.jsonl` and are not used.
- This is pilot v1. Pilot v2 (Q2) uses HumanEvalComm's evaluator prompt verbatim at
  T = 1.0 with their parsing and routing, and replaces `clarify_optional` with
  `clarify_hec`, so the command above no longer runs on the current code. The v1 code
  was not saved: `repro/ask/` was untracked when this folder was created, so `code.diff`
  does not contain it.

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `eval/pool.jsonl` | 104 failed attempts with code, feedback and hint test (input for the real pilot too) |
| `eval/trajectories.jsonl` | 16 repairs: prompts' hints, raw questions, user replies, repaired code, per-test results |
| `eval/summary.json` | per-condition success, CIs, dialogue statistics |
| `logs/run.log` | console output |
| `logs/trajectories.first_attempt.jsonl` | discarded first attempt (see caveats) |
| `code.diff` | uncommitted tracked changes when the folder was created |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

# Q10: HumanEvalComm later rounds for Q9's failed attempts

| | |
|---|---|
| Date | 2026-12-04 |
| Owner | iris |
| Component | ask |
| Status | running (full run launched 21:30 on Modal; smoke run done) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 6, entry "2026-12-04 21:37" |
| Code | `4b8d7da` plus uncommitted and untracked files in `code.diff` |

## What and why

Q9 recorded one model call per visible failure, so the HumanEvalComm replay (A8, A12) can only
score one-call policies. Whether asking and repairing combine over several steps (repair, then
ask, then repair again) is exactly what we had no data for. Q10 continues Q9's own episodes
rather than starting new ones: same failed first attempts, same round-1 outputs, same model,
decoding, prompts and grader, so every new number is paired with Q9.

What it checks: per-round success of plain repair, repair with the realistic user's answer and
with the whole description, and of asking only after a plain repair has failed. A failure of the
setup would be Q9's labels not reproducing under the same grader.

## Setup

- Input: Q9's 557 rows with status ok whose first attempt failed its visible tests (train split,
  damaged and original descriptions).
- Tree per attempt (`repro/ask/hec_rounds.py`; Q9's nodes in brackets), every node repairs its
  parent's code with that code's visible-test result, and a branch stops at a visible pass:
  - none: [N1] → N2 → N3
  - ask first: [Q1] → Q2 → Q3 (realistic user), [C1] → C2 → C3 (whole description)
  - ask after one repair: N1 → NQ2 → NQ3 (questions about N1), N1 → NC2 → NC3
  - ask after two repairs: N2 → NNQ3, N2 → NNC3
  - One ask per episode, and the hint stays in every later repair, as in Tara's runner.
- Seeds: repair at depth k uses Q9's row seed + 10 + k in every branch (common random numbers);
  questions and answers use `realistic_hint`'s offsets from seed + 40 (about N1) / + 60 (about N2).
- Model Qwen2.5-Coder-32B-Instruct, vLLM 0.34.0, T 0.7, max tokens 4000 (Q9's decoding); the
  simulated user is the same model at T 1.0 (as Q9). A100-80GB on Modal (`fr-ask-pilot`).

## Command

```bash
# local check that the grader reproduces Q9's labels (no GPU)
.venv/bin/python -m repro.ask.hec_rounds verify --q9 repro/experiments/2026-12-04_Q9_hec_ask_train_t07_32b/eval/trajectories.jsonl \
    --tasks-dir repro/data/humanevalcomm_tasks --out /tmp/q10/verify_local.json
# smoke run, 2 problems (13 attempts)
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run --detach repro/modal/ask_pilot.py::rounds_main --out /results/ask_hec_q10_smoke --limit 2
# full run (verify in the container, then run, then a retry pass)
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run --detach repro/modal/ask_pilot.py::rounds_main
# download
modal volume get fr-results ask_hec_q10_rounds_32b/eval/rounds.jsonl repro/experiments/2026-12-04_Q10_hec_rounds_32b/eval/
# summary: per-round success along each path, per-node rates, paired differences, CIs over problems
.venv/bin/python -m repro.analysis.hec_rounds_summary --rounds repro/experiments/2026-12-04_Q10_hec_rounds_32b/eval/rounds.jsonl \
    --out repro/experiments/2026-12-04_Q10_hec_rounds_32b/eval/summary
```

## Results

Pending the full run.

## Checks

- Local regrade of Q9's nodes (first, none, ask_q, ask, fresh) with Q10's grader: 557 rows,
  2785 labels, 0 mismatches (`eval/verify_local.json`).
- In the container: 1 mismatch in 2785, `HumanEval/39#1p` `ask_q` correctness (visible result
  matches). `prime_fib` is compute-heavy and matched locally, so this is most likely a timeout under
  16 parallel graders. The tree only branches on visible results, which all match, so no node
  changes. New Q10 labels can have the same rare timing flips.
- Smoke run (13 attempts): 65 regraded Q9 labels match; 13 of 13 rows ok; no child of a visible
  pass; hint sources as designed (N: none, Q/C: inherited, NQ2/NNQ3: new questions about N1 / N2);
  the simulated user answered (`eval/smoke/rounds.jsonl`).
- Unit tests `repro/tests/test_hec_rounds.py` (3 pass): tree shape and stopping, parent / hint /
  seed per node, branch stops when N1 passes.

## Caveats

- The local Modal client (1.5.1) does not support the workspace's image builder 2026.10, so runs
  pin `MODAL_IMAGE_BUILDER_VERSION=2025.06`. The image was rebuilt with only vllm pinned (torch
  2.14.0, transformers 5.22.2 resolved); Q9's resolved versions were not recorded. Pairing does not
  depend on this, because every new node continues from Q9's recorded outputs, but rounds 2–3 are
  not bit-for-bit what Q9's image would have produced.
- Train split only (HumanEval, likely in the model's training data); simulated user is the same
  32B model.
- A first full launch was cancelled during the container regrade (launcher process killed), before
  any model call; the relaunch overwrote only `verify_container.json`.

## Files

| Path | What |
|---|---|
| `config.json` | setup |
| `code.diff` | uncommitted and untracked code at creation, against `4b8d7da` |
| `eval/verify_local.json` | local regrade of Q9's labels |
| `eval/verify_container.json` | the same in the container |
| `eval/smoke/rounds.jsonl` | smoke run rows (2 problems) |
| `eval/rounds.jsonl` | full run rows (after download) |
| `eval/summary.{txt,json}` | `repro/analysis/hec_rounds_summary.py` output (after download) |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

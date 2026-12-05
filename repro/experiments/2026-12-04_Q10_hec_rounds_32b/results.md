# Q10: HumanEvalComm later rounds for Q9's failed attempts

| | |
|---|---|
| Date | 2026-12-04 |
| Owner | iris |
| Component | ask |
| Status | pilot (uncommitted code at launch) |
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

From `eval/summary.txt`. Damaged descriptions: 537 failed attempts, 86 problems. 95% CIs by
bootstrap over problems.

**Correct after round 1 / 2 / 3, by path** (a path holds its code once it passes its visible tests):

| Path | Round 1 | Round 2 | Round 3 |
|---|---|---|---|
| plain repair (N) | 17.7% [12.8, 23.9] | 21.8% [15.7, 28.9] | 23.3% [16.9, 30.6] |
| realistic user's answer at once (Q) | 35.4% [28.4, 42.6] | 39.1% [31.6, 46.8] | 39.9% [32.5, 47.7] |
| whole description at once (C) | 67.0% [57.6, 77.0] | 70.2% [60.5, 80.5] | 70.9% [61.3, 80.8] |
| plain repair, then the answer (NQ) | 17.7% | 41.0% [33.2, 49.1] | 44.1% [36.5, 52.0] |
| plain repair, then the description (NC) | 17.7% | 65.9% [56.8, 75.3] | 67.2% [57.7, 76.7] |
| two plain repairs, then the answer (NNQ) | 17.7% | 21.8% | 45.1% [37.2, 53.7] |
| two plain repairs, then the description (NNC) | 17.7% | 21.8% | 64.6% [55.7, 74.2] |

**Per repair, given the parent failed its visible tests:**
- Plain repair: round 2 5.4% [2.8, 8.7] (n 407), round 3 2.1% [0.7, 4.0] (373).
- The repair right after an answer fixes about the same share whenever it comes: 35.4% at
  round 1 (Q9), 30.7% [23.4, 38.7] after one failed repair (NQ2), 33.5% [25.9, 42.6] after two
  (NNQ3). Whole description: 67.0%, 63.6%, 61.7%.
- **The repair after that does not keep the gain.** With the answer still in the prompt, the next
  repair fixes 6.8% [3.3, 11.6] (Q2) and 6.6% [3.9, 9.9] (NQ3), then 1.6% (Q3); with the whole
  description 12.7% (C2), 6.0% (NC3), 3.7% (C3). About the plain later-round rate.

**Paired differences after 3 rounds** (same attempts):
- answer after one plain repair − plain repair only: +20.9 [15.1, 27.1] points; description: +43.9 [34.4, 53.3].
- answer at once − answer after one plain repair: −4.3 [−8.7, 0.0]. After two: NQ − NNQ −0.9 [−4.7, 2.8].

Reading: asking later loses nothing in final success, and it is never needed for the 17.7% that
plain repair fixes first. The answer is worth one repair, not a lasting increase in the repair
rate. A11's POMDP threshold (asks up to a human cost of about 20) assumed the answer helps every
later repair as much as the first; it does not, so its higher threshold does not hold here. Tara's
model has the same assumption (one `helpful_repair` rate for every repair after an ask).

**Against Tara's model** (`eval/summary.png`, `eval/summary.txt` "measured vs Tara's constant-rate
model"). Her model uses one rate for every plain repair and one for every repair after an ask. With
those set to Q9's round-1 rates (0.177, 0.354, 0.670) and the false-pass rate of repair outputs
(0.086), correct after 3 rounds, model vs measured: plain 41.0% vs 23.3%; answer at once 68.6% vs
39.9%; plain repair then the answer 60.0% vs 44.1%; whole description at once 93.3% vs 70.9%. The
model puts asking at once 8.6 points above asking later; measured it is 4.3 points below
([−8.7, 0.0]). Check: the same formula fed the measured per-node rates reproduces every measured
curve within 2.7 points. Write-up for her model: `repro/INTEGRATION.md` section 4, "Q10".

![measured vs constant-rate model](eval/summary.png)

Original descriptions (placebo, 20 failed attempts, 7 problems): too few for rates; every CI spans
most of 0–50%. Asking with the whole description does nothing there, as expected (C path 5.0%
after 3 rounds vs 10.0% plain).

A12 with these chains (3 repair calls, no ask): see A12, "HumanEvalComm with Q10".

## Checks

- Local regrade of Q9's nodes (first, none, ask_q, ask, fresh) with Q10's grader: 557 rows,
  2785 labels, 0 mismatches (`eval/verify_local.json`).
- In the container: 1 mismatch in 2785, `HumanEval/39#1p` `ask_q` correctness (visible result
  matches). `prime_fib` is compute-heavy and matched locally, so this is most likely a timeout under
  16 parallel graders. The tree only branches on visible results, which all match, so no node
  changes. New Q10 labels can have the same rare timing flips.
- Full run (finished 22:27): 557 of 557 rows ok, unique by (task, sample); the in-run regrade of
  Q9's N1 / Q1 / C1 matches Q9 on every row (the `HumanEval/39` flip did not recur); no node after
  a visible pass, and every tree complete (the summary raises otherwise). 3702 generation calls,
  27 ended on the token limit (0.7%). The simulated user's reply failed HumanEvalComm's parser in 51 of
  813 asks (6.3%; Q9: 6.8%); as in Q9, those repairs got the agent's questions with an empty answer.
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
| `eval/summary.{txt,json}` | `repro/analysis/hec_rounds_summary.py` output, including the model comparison |
| `eval/summary.png` | success by round, measured vs Tara's constant-rate model |
| `logs/vllm.log`, `logs/modal_launch.log` | server and launcher logs |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

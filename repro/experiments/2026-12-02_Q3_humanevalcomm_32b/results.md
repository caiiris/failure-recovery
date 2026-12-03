# Q3: HumanEvalComm protocol, Qwen2.5-Coder-32B: replication and LiveCodeBench

| | |
|---|---|
| Date | 2026-12-02 |
| Owner | iris |
| Component | ask |
| Status | pilot (uncommitted code) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 7, entry "2026-12-02 23:55: Q3, HumanEvalComm protocol on the 32B" |
| Code | `a1d629d` plus uncommitted changes in `code.diff` (includes the new, untracked `repro/ask/` files) |

## What and why

Following HumanEvalComm's code, how often does the 32B ask clarifying questions, and how
do answers change Pass@1, on HumanEvalComm and on post-release LCB problems with words
removed?

What it checks: whether the model we use for recovery ever chooses to ask when it is
allowed to, under the published protocol, and whether that changes on our LCB problems.
If the 32B asked on a fair share of the modified descriptions, a model-initiated ASK
would be worth modeling; if it almost never asks, ASK has to be a controller decision
(Q2's `clarify`), not something we can leave to the model.

## Setup

Model, data, split and hyperparameters are in `config.json`. The code is
`repro/ask/humanevalcomm.py`, a port of HumanEvalComm's code at commit 794a91f
(`external/human-eval-comm`, gitignored). Per description:

1. The coder gets their round-1 prompt (`config.yaml` phase1 `prompt1`, "either generate
   Python3 code ... or ask clarifying questions") plus the description. For the original
   descriptions it gets their code-only `ORIGINAL_PROMPT_START_0` instead, as in their
   main loop.
2. Routing is their rule (`response_2_code_if_no_text`): a response that starts with a code
   block is code; anything else goes to the evaluator.
3. The evaluator (phase2 `prompt1`) sees the questions, the modified and the original
   description, and returns `QUALITY` and `ANSWERS`, parsed with their regexes.
4. The coder continues the chat with `answer + PROMPT_2ND_ROUND`; the code is the first code
   block. If it is empty, the round-1 response's first code block is graded, as in their
   analysis step.
5. HumanEval: their test runner, ported verbatim (3 s per test, `candidate(` renamed back,
   `print(` commented out). LCB: the shared grader on public + first 12 private tests.

Metrics are theirs: communication rate = share of round-1 responses with no code block;
good question rate = share rated 3; Pass@1 = all tests pass; test pass rate = mean share
of tests passed. 95% CIs bootstrap over problems; their t-test against the originals.

LCB arm: the 103 LeetCode problems released after Qwen2.5-Coder (the `lcb_post` set). The
description is the statement plus the starter code. The modified versions remove 30%, 50%
or 90% of the statement's words as one random chunk with their `split_and_remove_chunk`
(paper RQ4); the starter code is kept so the tests can call the method.

Differences from their code:

- **Evaluator:** the same 32B instead of `gpt-3.5-turbo-0125` (no OpenAI key), at their
  evaluator temperature 1.0.
- **Original prompt:** `ORIGINAL_PROMPT_START_0` has no `{problem}` slot, so their `.format()`
  sends the instruction without the problem. We append the description, which their
  reported HumanEval numbers imply.
- **Length:** 512 new tokens (the paper's stated setting). Their script passes
  `max_length=512`, which also counts the prompt and would truncate more.
- **Decoding:** greedy, as their open-model runs (no `--do_sample`).

## Command

Run from the repository root:

```bash
modal deploy repro/modal/ask_pilot.py
python -c "import modal; modal.Function.from_name('fr-ask-pilot','comm').spawn('/results/ask_hec_32b', 32, 0, 'humaneval,humanevalcomm,lcb,lcb_remove30,lcb_remove50,lcb_remove90')"
modal volume get fr-results ask_hec_32b/eval/trajectories.jsonl repro/experiments/2026-12-02_Q3_humanevalcomm_32b/eval/
modal volume get fr-results ask_hec_32b/eval/summary.json repro/experiments/2026-12-02_Q3_humanevalcomm_32b/eval/
.venv/bin/python -m repro.ask.humanevalcomm summarize repro/experiments/2026-12-02_Q3_humanevalcomm_32b/eval/trajectories.jsonl \
    --out repro/experiments/2026-12-02_Q3_humanevalcomm_32b/eval/summary.json
```

## Results

From `eval/summary.json` (communication rate, Pass@1 with 95% CI, test pass rate) and
`eval/trajectories.jsonl` (real questions: routed to the evaluator and not cut off at 512
tokens).

| Set | n | Communication rate | Real questions | Pass@1 [95% CI] | Test pass rate |
|---|---|---|---|---|---|
| HumanEval, original | 164 | 0.0% | 0 | 87.2% [81.7, 92.1] | 93.5% |
| HumanEvalComm, paper's 762 | 762 | 0.5% | 3 | 34.6% [30.5, 39.0] | 46.9% |
| 1a (ambiguous) | 164 | 0.0% | 0 | 50.0% | 67.9% |
| 1c (inconsistent) | 164 | 1.8% | 2 | 57.3% | 62.9% |
| 1p (incomplete) | 164 | 0.0% | 0 | 20.1% | 29.8% |
| 2ac | 162 | 0.0% | 0 | 22.8% | 39.4% |
| 2ap | 74 | 0.0% | 0 | 17.6% | 26.2% |
| 2cp | 34 | 2.9% | 1 | 14.7% | 32.3% |
| 3acp (not in the paper) | 13 | 0.0% | 0 | 23.1% | 37.6% |
| LCB post-release, original | 103 | 1.9% | 0 | 26.2% [17.5, 35.0] | 56.9% |
| LCB, 30% removed | 103 | 1.0% | 0 | 22.3% [14.6, 31.1] | 52.9% |
| LCB, 50% removed | 103 | 1.0% | 0 | 13.6% [7.8, 21.4] | 44.5% |
| LCB, 90% removed | 103 | 0.0% | 0 | 1.9% [0.0, 4.9] | 18.5% |

- **The 32B almost never asks.** It asked real clarifying questions on 3 of 775
  HumanEvalComm descriptions (HumanEval/30, /39, /63) and on none of the 412 LCB items,
  even with 90% of the statement gone. All 3 questions point at examples that contradict
  the description (categories 1c and 2cp); it never asked about ambiguity or missing
  requirements. Instead it guesses: Pass@1 falls from 87.2% on the originals to 34.6% on
  the modified descriptions (t-test p = 1e-37).
- **Communication rate overstates asking.** Every routed LCB response, and one HumanEvalComm
  response (HumanEval/130), is a code answer cut off at 512 tokens: with no closing
  fence, their routing rule sends it to the evaluator and their metric counts it as
  communication. That accounts for the 1.0–1.9% on LCB. Their pipeline does the same.
- **Removing words hurts LCB less than HumanEvalComm's edits, until most of the text is
  gone:** 30% removal is within noise of the original (p = 0.52), 50% halves Pass@1
  (p = 0.023), 90% leaves 2 of 103 solved. HumanEvalComm's hand-made edits do more damage
  per word because they target the requirements.
- **When it did ask, the answers helped little.** The 3 real dialogues all passed, but the
  32B evaluator rated them 2, 1 and 3, returned an empty answer once, and twice answered
  with a question back ("Could you confirm ..."). Too few cases to measure the effect of
  answers.

Compared with the paper (`repro/ask/HINT_PILOT_SPEC.md` section 2): they report
communication rates below 20% for most models and 4.8% for CodeQwen1.5, and original
HumanEval Pass@1 of 66–77% for the stronger models they tested. The 32B is stronger on the
originals (87.2%) and asks even less (0.5%).

## Checks

- Row counts: 1,351 = 164 + 775 + 4 × 103; no failed items.
- The ported HumanEval runner returns the same passed list and case status as their
  function on 492 runs (164 problems, each canonical, broken and renamed to `candidate`);
  canonical solutions pass 163/164. The miss is HumanEval/32: its tests use `$demo$`
  relations, which their runner writes but never executes, so it always scores 0. Kept,
  since it is their scoring.
- Prompt strings and the routing, extraction and parsing functions are checked against the
  clone in `repro/tests/test_humanevalcomm.py`; the round structure (chat continuation with
  `PROMPT_2ND_ROUND`, fallback to round-1 code) has unit tests.
- Length: 8 of 1,351 round-1 responses hit 512 tokens (1 HumanEvalComm, 7 LCB).
- LCB original Pass@1 by difficulty: easy 71.4%, medium 13.3%, hard 3.3%. Medium is close to
  F1's strict per-attempt success on the same 45 problems (12/135 = 8.9%, different prompt
  and decoding).

## Caveats

- The evaluator is the coder itself. With so few questions this barely matters here; it
  matters for Q2, where every clarify condition depends on the user's answers.
- Greedy decoding and one sample per description: no within-problem variance.
- The 512-token limit truncates a few LCB answers and makes them look like questions; a
  larger limit would lower the LCB communication rate to 0.
- LCB "original" descriptions are intact, so their evaluator, if called, would compare a
  description with itself.
- This replicates their protocol, not their numbers: the model and evaluator differ, so the
  comparison with the paper is qualitative.

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `code.diff` | uncommitted code at launch, including the untracked `repro/ask/` files |
| `eval/trajectories.jsonl` | one row per description: prompts, responses, evaluator reply, code, test results |
| `eval/summary.json` | metrics per benchmark, category and LCB difficulty |
| `logs/vllm.log` | vLLM server log (both launches) |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

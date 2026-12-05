# Q2: Hint pilot, Qwen2.5-Coder-32B

| | |
|---|---|
| Date | 2026-12-02 |
| Owner | iris |
| Component | ask |
| Status | pilot (uncommitted code) |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 7, entry "2026-12-03 00:20: Q2, hint pilot on the 32B" |
| Code | `a1d629d` plus uncommitted changes in `code.diff` (includes the new, untracked `repro/ask/` files) |

## What and why

On F1's 104 failed post-release attempts, does a test hint or a clarifying dialogue with
a simulated user (our ASK action, and HumanEvalComm's protocol at the repair step) raise
repair success over plain repair?

What it checks: under Tara's default priors an ask raises the next repair's success from
0.40 to about 0.54 (`helpful_repair` 0.65, `misleading_repair` 0.20,
`human_reliability` 0.75, all assumed). If no hint condition beats `none` on our
problems, E6 on intact LCB gives "never ask" (decision rule in
`repro/ask/HINT_PILOT_SPEC.md` section 4, written before the run).

## Setup

Model, data and hyperparameters are in `config.json`; design in
`repro/ask/HINT_PILOT_SPEC.md` (pilot v2). Pool: Q1's, F1's first attempts on the 45
post-release LCB-medium problems that fail public and hidden tests (104 attempts, 39
problems). Each attempt is repaired twice under each condition, with the repair seed
shared across conditions:

| Condition | What the repair sees |
|---|---|
| `none` | the adapter's repair prompt: problem, failed code, first failing public test |
| `test_hint` | plus the hint test (the failing hidden test with the shortest input): input, expected output, what the code returned |
| `clarify` | the model must first write clarifying questions; the simulated user answers; the questions and answers go in the hint slot |
| `clarify_hec` | HumanEvalComm's protocol: their "either generate code or ask clarifying questions" prompt with the repair context as the problem; if it asks, the user answers and the chat continues with their second-round prompt |

The simulated user is the 32B with HumanEvalComm's evaluator prompt verbatim (T = 1.0,
their parsing); its "original description" is the problem plus the hint test, so it knows
what `test_hint` shows. Success = all public tests and all hidden tests except the hint
test, for every condition.

## Command

Run from the repository root:

```bash
modal deploy repro/modal/ask_pilot.py
python -c "import modal; from pathlib import Path; modal.Function.from_name('fr-ask-pilot','run').spawn(Path('repro/experiments/2026-12-02_Q1_hint_pilot_smoke_7b/eval/pool.jsonl').read_text(), '/results/ask_hint_pilot_32b', 2, 16, 'none,test_hint,clarify,clarify_hec', 0)"
for f in trajectories.jsonl summary.json pool.jsonl; do
  modal volume get fr-results ask_hint_pilot_32b/eval/$f repro/experiments/2026-12-02_Q2_hint_pilot_32b/eval/$f
done
.venv/bin/python -m repro.ask.hint_pilot summarize repro/experiments/2026-12-02_Q2_hint_pilot_32b/eval/trajectories.jsonl \
    --out repro/experiments/2026-12-02_Q2_hint_pilot_32b/eval/summary.json
```

## Results

From `eval/summary.json`: 208 repairs per condition (104 attempts × 2 samples), 39
problems; CIs bootstrap over problems.

| Condition | Repair success [95% CI] | Difference vs `none` [95% CI] | Hint test now passes |
|---|---|---|---|
| `none` | 4.8% [1.4, 9.4] | | 20.7% |
| `test_hint` | 3.4% [0.9, 6.7] | −1.4 [−4.6, +1.4] | 24.0% |
| `clarify` | 5.8% [1.8, 10.5] | +1.0 [−2.8, +4.9] | 30.3% |
| `clarify_hec` | 2.9% [0.5, 6.2] | −1.9 [−5.6, +1.4] | 25.0% |

- **No hint helps.** No condition's difference from `none` excludes 0. By the decision
  rule, E6 on intact LCB gives "never ask".
- **On these problems the effect is smaller than the default.** Under Tara's default priors asking adds about 14 points to
  repair success. The upper ends of the CIs are +1.4 (`test_hint`) and +4.9 (`clarify`).
- **Repair itself almost never works on these attempts:** 4.8% without a hint, against
  the controller's default prior of 0.40. The 35 successes come from 11 of 39 problems; 3721,
  3786 and 3720 account for 20 of them and succeed in every condition.
- **The model uses the hint but cannot turn it into a fix.** Hinted repairs differ from the
  unhinted ones under the same seed in 173/208 cases, yet the hint test itself is fixed
  only 24.0% of the time (20.7% without seeing it). Of the hint tests, 198/208 are wrong
  answers, not crashes: the attempts fail on the algorithm, and one counterexample
  does not show the model a correct one.
- **Given the choice, the model never asks.** Under `clarify_hec` it wrote code on round 1 in
  208/208 repairs, so the user was never called; this is plain repair with
  HumanEvalComm's prompt. Q3 found the same before any code exists.
- **The simulated user mostly does not pass on what it knows.** Under `clarify` the user
  rated 154 question sets 3 and 54 rated 2 (good question rate 74%), never failed the
  format, but its answer contained the hint test's expected output in at most 45/208
  cases and its input in none. HumanEvalComm's prompt frames the task as restoring a
  "modified description", so the 32B answers about requirements. 17 answers contained
  code-like text (heuristic). The `clarify` repairs fixed the hint test most often
  (30.3%), but this did not carry over to the other hidden tests.

## Interpretation: the kind of help, and the wording

This run shows that two kinds of help do not fix these attempts: a counterexample (one
failing test) and answers about requirements. It does not show that help in general
cannot. Three things in our setup point the same way:

- **The repair prompt invites a local patch.** It says the code "failed the public example
  tests", shows the first failing test, and says "Fix the code." It never says that hidden
  tests exist, that a failing test is usually a symptom of a wrong approach, or that the
  approach may need to change. The test hint adds one more failing case in the same
  frame. Consistent with this, about 12% of repairs return the code unchanged, and the
  shown test is fixed only 24.0% of the time, although 198/208 hint tests fail on a wrong
  answer, i.e. on the algorithm.
- **The simulated user is framed around the specification, not the bug.** HumanEvalComm's
  evaluator prompt asks it to "recover the modified requirements", so it talks about
  requirements and rarely passes on the failing case (expected output in at most 45/208
  answers).
- **When the model may choose, asking is the option the prompt makes secondary.**
  HumanEvalComm's round-1 prompt puts code first ("either generate Python3 code (Respond
  directly with code only with markdown), or ask clarifying questions"), and in
  `clarify_hec` nothing says a user who knows more is available. On intact problems not
  asking may also simply be correct; Q3's 0/103 questions with 90% of the statement
  removed is the clearer failure, and there only HumanEvalComm's prompt was tried.

Prior work that gets gains from help is set up differently:

| Paper | Who decides to ask | What the help is | Result |
|---|---|---|---|
| HumanEvalComm (Wu and Fard, TOSEM 2025) | The model, through the prompt | The evaluator restores the missing requirement | Models rarely ask (below 20% for most); Okanagan's separate question step asks more |
| ClarifyGPT (Mu et al., FSE 2024, [arXiv 2310.10996](https://arxiv.org/abs/2310.10996)) | Not the model: sample several solutions, run them on generated inputs, ask only if their outputs disagree | Questions generated from how those solutions differ | Gains on ambiguous requirements |
| TiCoder (Lahiri et al. 2022; Fakhoury et al., TSE 2024, [arXiv 2404.10100](https://arxiv.org/abs/2404.10100)) | The system | A generated test shown to the user ("is this output right?"), simulated with the reference solution as oracle | About +46 points pass@1 on average within 5 interactions |
| Olausson et al., ICLR 2024 ([arXiv 2306.09896](https://arxiv.org/abs/2306.09896)) | Not studied; help always given | Experienced programmers, shown the failing program and its error message, explain in their own words what it does wrong | GPT-4 repair success 33.3% → 52.6% (1.58×); competition-level problems 3.7% → 14.7% |

Olausson et al. is the closest to our setting. They describe raw error messages (a
failing input with expected and actual output) as "very high-level, providing little
signal for repair"; that is what `test_hint` gives, and it did not help. What helped them
is a diagnosis by someone who understands the problem; their experiments with feedback
from a stronger model point the same way. ClarifyGPT and TiCoder also do not leave the
decision to ask to the model, which matches our design: the controller decides.

**Next step (Iris, running as Q4):** two wording checks on the same 104 attempts and
seeds. (1) The repair prompt with a "deeper problems" paragraph (the failing test may be a
symptom; hidden tests exist; rethink the approach if needed), with and without the test
hint. (2) Whether the model asks when told that a user who knows the intended behavior is
available (`clarify_hec` with that sentence), and with Okanagan's separate question step
(their prompt, `NO_QUESTIONS` allowed). A diagnostic hint in the style of Olausson et al.
is the natural follow-up, but needs a correct solution to diagnose from, which LCB does
not provide; not started. Q4 result: the separate question step makes the model ask in
43% of repairs, telling it a user is available does not (0%); neither raises repair
success, and the deeper-problems paragraph adds at most about 2 points.

## Checks

- Rows: 832 = 104 × 4 × 2; no failed requests (`logs/run.log`). Pool identical to Q1's.
- The hint reaches the prompt: `LCBAgent.repair_solution` appends a "Hint from the user"
  section; 173/208 `test_hint` repairs differ from `none`.
- About 12% of repairs in each condition (20–26 of 208) return the original code unchanged.
- Truncated repairs (4,000 tokens): 9 `none`, 3 `test_hint`, 2 `clarify`, 0 `clarify_hec`.
- `none` repair success 4.8% is consistent with these being the hardest attempts: F1's
  strict first-try success on the 45 problems is 8.9%, and this pool keeps only attempts
  that fail public and hidden tests.

## Caveats

- One repair round per attempt. A hint might matter more over several repairs, as in the
  controller's episodes; this measures the first repair only.
- 39 problems: the CIs on differences are about ±4 points, enough to rule out +14 but not
  a small effect.
- The simulated user is the coder itself with a prompt built for a different setting
  (restoring a modified description). A user prompt that says "give the failing input and
  expected output" would pass on more, but `test_hint` already gives exactly that, and it
  did not help.
- Only attempts that fail public tests; F1's 16 false passes (pass public, fail hidden)
  need a different repair prompt and are not covered.
- The first launch was cancelled after 36 rows (see the log); the relaunch resumed from
  those rows with the same seeds, so the rows are the same as an uninterrupted run would
  produce up to vLLM nondeterminism.

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `code.diff` | uncommitted code at launch, including the untracked `repro/ask/` files |
| `eval/pool.jsonl` | the 104 failed attempts with feedback and hint test (same as Q1) |
| `eval/trajectories.jsonl` | one row per repair: ask, user and repair calls, code, test results |
| `eval/summary.json` | per-condition success, CIs, paired differences, dialogue metrics |
| `logs/run.log` | progress lines from the relaunch |
| `logs/vllm.log` | vLLM server log (both launches) |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

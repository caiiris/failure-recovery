# Hint pilot spec (ASK, E6): do hints help repair?

Owner: Iris. Code: `repro/ask/hint_pilot.py`, `repro/modal/ask_pilot.py`. Runs: `Q`
(log thread 7). Smoke: `repro/experiments/2026-12-02_Q1_hint_pilot_smoke_7b/` (pilot v1).
32B run: `Q2` (pilot v2, this spec). HumanEvalComm's own protocol, ported from their
code (`repro/ask/humanevalcomm.py`) and run on HumanEvalComm and LCB: `Q3`.

Pilot v2 (12-02, after reading their code, not just the paper): the simulated user is
their evaluator prompt verbatim at their temperature 1.0 with their parsing; responses
are routed to the user with their rule; `clarify_optional` (Okanagan wording) is
replaced by `clarify_hec`, their full protocol at the repair step.

## 1. Why this comes first

ASK is only worth studying if asking buys something. In Tara's controller an ask
raises the next repair's success from 0.40 to 0.75 × 0.65 + 0.25 × 0.20 ≈ 0.54
(`src/real_policies.py`). The numbers `helpful_repair` (0.65), `misleading_repair`
(0.20) and `human_reliability` (0.75) are assumed, and her fitter lists `human_hint`
as unsupported. If a hint does not raise repair success on our problems, the POMDP
will learn "never ask", and E6 reduces to that.

Reasons to doubt it: our repair prompt already shows the first failing public test,
so a hint that is one more failing test may add little; post-release problems
mostly fail on the algorithm, not an edge case (F1: prior 0.117); and the self-repair
literature finds feedback quality is the bottleneck.

Question: on failed first attempts at post-release LCB problems, does a hint from a
simulated user raise repair success over the current repair prompt, by how much, and
which kind of hint?

## 2. What HumanEvalComm does, and what we take from it

Wu and Fard, "HumanEvalComm: Benchmarking the Communication Competence of Code
Generation for LLMs and LLM Agents", ACM TOSEM 2025 ([arXiv 2406.00215](https://arxiv.org/abs/2406.00215),
[code](https://github.com/jie-jw-wu/human-eval-comm)). Read in full on 12-02.

Benchmark: HumanEval's 164 problems, each description hand-edited (one engineer, about
100 hours, a second engineer reviewing, about 30 hours) to be ambiguous (1a),
inconsistent (1c, mostly by changing the examples' outputs), incomplete (1p, part of
the text and examples removed), or two of these (2ac, 2cp, 2ap): 762 problems. The
hidden tests are HumanEval's originals.

Evaluation (their Figure 2): the model gets the edited problem with "either generate
Python3 code ... or ask clarifying questions". If it asks, an LLM evaluator (GPT-3.5,
zero-shot) sees the questions, the edited and the original description, rates the
questions 1–3 and answers them. The model then gets the conversation plus "generate
Python code directly". One question round only. Metrics: Communication Rate
(responses without code), Good Question Rate (rating 3), Pass@1, Test Pass Rate.

Okanagan, their agent: (1) generate code, (2) given the problem and that code, ask
clarifying questions or return `NO_QUESTIONS`, (3) regenerate with the questions and
answers.

| Paper element | What they found | What we do |
|---|---|---|
| The evaluator answers from privileged information (the original description) | Works; answers acceptable ≥ 50% of the time (manual check, κ 0.72–0.96) | The simulated user answers from privileged information: one hidden test the code fails, with its expected output. LCB problems are intact, so the "original description" is the problem plus that test (`USER_ORIGINAL`) and the "modified description" is the problem |
| Evaluator prompt (`config.yaml` phase2 `prompt1`) with `QUALITY=` / `ANSWERS=`, GPT-3.5 at T = 1.0, regexes that leave a missing field empty | The format sentences removed most parse failures | Their prompt verbatim, T = 1.0, their regexes (`humanevalcomm.parse_evaluator`); parse failures are counted. The user model is the 32B (no OpenAI key) |
| Routing: a response that starts with a code block is code; anything else goes to the evaluator | Text-then-code responses get answers without counting as communication | Same rule for both clarify conditions; Q3 found that code cut off at the length limit is also routed |
| False recovery: the evaluator gave the missing information to responses that asked nothing (30–40% for several models) | Inflated pass rates of models that never asked | The user is called only if the model asked; no questions means plain repair |
| Communication Rate = responses without code | Within 10 points of human labels | Reported for both clarify conditions with their definition (no code block in the response) |
| Good Question Rate | Evaluator labels more "Good" than humans; moves up to 22 points with prompt wording | Reported, not used for any decision. In Q1 the 7B user rated all 4 generic question sets 3 |
| One question round, then the chat continues with `answer + PROMPT_2ND_ROUND` | Simplicity | `clarify_hec`: exactly theirs. `clarify`: one round; the questions and answers go into the hint slot of our unchanged repair prompt, so the repair prompt differs from `none` only in that slot |
| Okanagan asks after it has code (rounds 1–2) | Closest to our setting | Our ask happens after a failed attempt, with the code and the failing public test in view (`ASK_CONTEXT`) |
| Okanagan asked unnecessary questions on intact problems; its HumanEval Pass@1 fell from 65.6% (ChatGPT) to 27.5% | Asking can hurt even when free | Paired against `none` on the same attempts, so a harmful hint shows up as a negative difference |
| Models rarely chose to ask (communication rate < 20% for most; 4.8% for CodeQwen1.5) | Models ask far less than they should | Two conditions: `clarify` (the controller has decided to ask; the model must write questions), which is our ASK action, and `clarify_hec` (their prompt: code or questions), which is their setting. Q1: the 7B asked 0/4 times when optional; Q3: the 32B asked on 3/775 HumanEvalComm descriptions and 0/412 LCB items |
| Ambiguity alone did not trigger questions when examples and signature reveal the intent (section 2.1, 1a) | | Relevant if we later damage LCB descriptions: LCB problems have rich examples |
| LLM-written modifications failed to trigger questions (section 5.2) | They edited all 762 by hand | Damaged-description hints for LCB would need hand edits or a check that each edit matters |
| Lower temperature: fewer correct guesses, more asking (Table 8) | | We keep the shared decoding for repairs (T = 0.7, 4000 tokens); the simulated user runs at their evaluator temperature 1.0 (v1 used T = 0). Q3 uses their open-model decoding (greedy, 512 tokens) |
| Statistics: t-tests per category | | Bootstrap over problems, paired by attempt and seed (`BEST_PRACTICES.md` section 7) |

## 3. Tradeoffs: HumanEvalComm vs our simulated user on LiveCodeBench

| | HumanEvalComm | Our simulated user on post-release LCB |
|---|---|---|
| Where the information gap comes from | Removed from the description on purpose | Nothing removed; the user knows how the solution must behave on an input the code fails |
| Does the hint help by construction | Yes: the problem cannot be solved without it (1p) | No; that is what this pilot measures |
| When the ask happens | Before any code, because the description is broken | During recovery, after a failed test: the POMDP's ask action |
| Who decides to ask | The model (communication competence) | The controller; the model only writes the questions. `clarify_hec` measures the model's own choice too |
| What the user can leak | The full original requirement | One hidden test, excluded from grading for every condition |
| Contamination | HumanEval (2021) is almost certainly in Qwen2.5's training data | Problems dated after Qwen2.5-Coder-32B's release |
| Difficulty | Easy: original HumanEval Pass@1 66–77% for the stronger models they tested (ChatGPT 3.5, CodeQwen1.5, DeepSeek Coder) | Hard: F1 first-try success on these problems 0.117 |
| Shared with the rest of the project | No: new loader, grader and prompts; no fitted prior, critic or repair rates | Yes: same problems, model, grader and repair prompt, so ASK becomes one more column in the joint table, and the fitted hint dynamics plug into Tara's controller |
| Realism | Users who under-specify requests | Users who report a failing case (a bug report) |
| Size | 164 problems × up to 6 variants | 45 post-release medium problems in F1 (39 with an eligible failure); 103 post-release LeetCode problems overall |
| Cost to build | Dataset exists | Built here; hints come from hidden tests automatically, no hand editing |

The two answer different questions. HumanEvalComm asks whether a model notices that a
request is broken; we ask whether paying for help is worth it during recovery. We
start with ours because it reuses everything else and gives the number E6 needs. If
hints do not help on intact problems, the fallback is HumanEvalComm's method on our
problems (damaged LCB descriptions, with the removed text as what the user knows),
and HumanEvalComm itself as a second benchmark. Q3 runs both with their protocol.

## 4. Pilot design

**Pool** (`hint_pilot pool`): F1's first attempts (Qwen2.5-Coder-32B, paper prompt,
T = 0.7, shared grader) on the 45 post-release LCB-medium problems, 135 attempts:
12 correct, 3 correct on hidden tests but failing a public test, 16 passing public
tests but failing hidden ones (false passes, left out: the repair prompt says the
public tests failed), and 104 failing both. All 104 regrade identically and enter
the pool: 39 problems, 1–3 attempts each. Per attempt the pool stores the code, the
public-test feedback the adapter would show, and the hint test: the failing hidden
test with the shortest input (a user would give a small example). 12 of 104 hint
inputs exceed 400 characters and are clipped like all feedback; the code fails 96
hint tests with a wrong answer, 5 with an error and 3 by time limit.

**Conditions** (`hint_pilot run`), each a repair with the adapter's `LCBAgent.repair_solution`:

| Condition | Hint slot of the repair prompt |
|---|---|
| `none` | empty: the current repair prompt |
| `test_hint` | the hint test: input, expected output, what the code returned (`TEST_HINT`) |
| `clarify` | the model must ask (`ASK_PROMPT`); if the response does not start with a code block, the simulated user answers (their evaluator prompt); the slot gets the questions and answers |
| `clarify_hec` | no repair prompt: their round-1 prompt with the repair context (`ASK_CONTEXT`) as the problem. A response that starts with a code block is the repair; otherwise the user answers and the model continues the chat with `answer + PROMPT_2ND_ROUND`; code = first code block, else the round-1 response's |

`test_hint` and the user in `clarify` know the same thing (one failing test), so
`clarify` vs `test_hint` isolates the value of the dialogue: the questions and the
user's explanation.

**Model**: Qwen2.5-Coder-32B-Instruct for repairs and questions (T = 0.7, 4000 and
1000 max tokens; both `clarify_hec` rounds get 4000 because either may write the
repair) and for the simulated user (T = 1.0, 1000 max tokens). The repair
seed is shared across conditions for the same attempt and sample, so conditions
differ only by the hint.

**Grading**: the shared grader with the LCB import header. Success = all public tests
and all hidden tests except the hint test, for every condition. Also recorded: success
on hidden tests only, and whether the hint test now passes.

**Metrics** (`hint_pilot summarize`): repair success per condition with a 95%
bootstrap CI over problems (B = 1000, seed 42); the paired difference to `none` with
its CI; for the two clarify conditions, the communication rate, question-quality
counts, user-format failures and answers containing code (a heuristic: `class Solution`,
a `def`, or `return` in the answer).

**Size and cost**: 104 attempts × 4 conditions × 2 samples = 832 repairs plus up to
416 question and 416 user calls, about 1,700 calls. F1 made 621 calls in about
10 minutes once vLLM was up, so this is roughly an hour on one A100-80GB.

**Decision rule** (written before the run):

- `test_hint` or `clarify` beats `none` with a CI that excludes 0: proceed with E6 on
  LCB with the simulated user, and fit `helpful_repair` = P(success | hint) from
  these runs instead of assuming it.
- Neither resolves: E6 on intact LCB will give "never ask". Switch to damaged
  descriptions (HumanEvalComm's method on our problems), or use HumanEvalComm.
- Either way, report the `clarify_hec` communication rate as the model's own
  willingness to ask.

The pilot measures how big the effect is; with 39 problems the CI on a difference
will be wide (roughly ±0.1), so a small effect may come out unresolved.

## 5. Not covered yet

- Misleading hints (Tara's `distractor_hint`, `human_reliability`): the simulated user
  is always truthful here. A wrong-hint condition would measure `misleading_repair`.
- False passes (16 attempts): repairing code that passes public tests needs a
  different repair prompt.
- More than one question round, a delayed or unavailable user.
- Whether a stronger or different user model changes the result (HumanEvalComm used
  a different model, GPT-3.5, as the user than most of the models it tested).

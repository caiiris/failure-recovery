# How the two setups were combined

This is the decision record for joining the baseline replication of Papamarkou et al.
2026 (`repro/`, Iris) with Tara's recovery pipeline (`src/`). It lists every choice made
when combining them, why, where it is implemented, and whether it is adopted, proposed
(waiting for agreement), or planned for later. Read it before changing anything that
affects both code bases.

Changing a row: edit it here, add an entry to Global decisions in `EXPERIMENT_LOG.md`,
and tell the owners of the affected code. Rows are never deleted; superseded choices are
marked as such.

Status: **adopted** (in effect), **proposed** (needs agreement, owner named),
**planned** (agreed, not built yet).

## 1. How the two models line up

Both are belief-over-correctness controllers. Tara's four fitted rates are the paper's
quantities:

| Tara (`src/fit_real_model.py`) | Paper |
|---|---|
| `initial_correct` | prior P(Y=1) (Table 5) |
| `false_pass`, `true_pass` | public-test critic likelihoods P(pass \| Y=0), P(pass \| Y=1) (Table 6, γ_test) |
| `repair_success` | p01 of the refinement transition matrix |
| `preserve_correct` | 1 − p10 |

Actions:

| Tara (`src/real_policies.py`) | Paper | Notes |
|---|---|---|
| first generation | first generation (sunk cost) | |
| `test` (public tests) | test critic, cost C_test | Both: one informative run per code version |
| `debug` (repair with test output) | refinement, cost C_gen | Paper's refinement prompt does not see test output; ours does |
| `rollback` (back to the first version) | none | Tara's addition; the belief tracks both versions |
| `submit` (terminal) | verify (terminal), cost C_ver, reward R if correct | Her value 20·P − 10 has the paper's form R·P − C_ver with R = 20, C_ver = 10 |
| `ask` (human hint, improves the next repair) | none | The paper never asks for help (section 4) |
| none | give up, utility 0 | The paper's controller can stop; Tara's must submit |
| none | syntax critic, LLM judge | Syntax is uninformative on LCB; LLM judge dropped (D1) |

## 2. Decisions

| # | Decision | Choice | Why | Where | Status |
|---|---|---|---|---|---|
| I1 | How to combine the code | An adapter in `repro/adapters/` calls Tara's functions directly; `src/` is never edited from our side | Keeps her pipeline and its integrity checks intact; one project, two owners | `repro/adapters/` | adopted 12-02 |
| I2 | Problems | Recovery: the 103 LeetCode problems (all difficulties) released after Qwen2.5-Coder-32B (2024-11-12). Baseline replication: the paper's 207 LCB-medium problems, plus a report on their 45 post-release problems | Contamination: only post-release problems are clean for this model; the 207 are needed to compare with Table 7 | `prepare --dataset lcb_post` (default), `--released-after` in baseline tools | adopted 12-02 |
| I3 | Split | The paper's `split_one_generator` (sorted ids, seed 42, 75% train): 77 / 26 for recovery, 155 / 52 for the baseline. Rates fitted on train only | Same held-out problems for every method in the joint table | `paper_split` in `repro/baselines/heuristics.py`, used by `lcb_tasks.py` | adopted 12-02 |
| I4 | Model and decoding | Qwen2.5-Coder-32B-Instruct bf16 on vLLM, T = 0.7, 4000 max tokens (paper). Tara's datasets keep her T = 0.2, 1024 | Paper setting for the paper's benchmark; her setting for hers | `DECODING` in `repro/adapters/run.py` | adopted 12-02 |
| I5 | Prompts | First generation: the paper's `build_prompt`, single user message. Repair: the paper's Reflexion layout plus the first failing public test (input, expected, got or error) | First generations identical to the baseline's, so the prior is shared; repairs use Tara's idea of showing test output | `repro/adapters/agent.py` | adopted 12-02 |
| I6 | Grader | The shared grader `repro/lcb/grader.py` (the paper's functional runner with test inputs via file, D5; updated 12-02 20:50), 5 s per test, LiveCodeBench import header (D3); hidden tests = first 12 private tests (paper's cap). Tests stored as references to the pinned LCB snapshot, with a fingerprint check | Same grader as the baseline. Raw hidden tests (~100 MB) exceed Tara's 4 MB Docker job limit | `repro/adapters/lcb_tasks.py`, `sandboxes.py` | adopted 12-02 |
| I7 | Where code runs | `--backend harness` (default; runs on Modal, no isolation) or `--backend docker` (Tara's restricted container) | Docker is not available inside Modal | `repro/adapters/sandboxes.py` | adopted 12-02 |
| I8 | Correctness label | Primary: strict, passes public AND hidden tests (Tara's). Also reported: hidden only (paper), used for Table 7 comparisons | Strict is more rigorous (D4); the paper's label is needed to compare with the paper | `heuristics.py --label`, Tara's grader | adopted 12-02 |
| I9 | Response ids | The adapter appends a unique suffix to each provider response id and keeps the original as `provider_response_id` | Ollama reuses short ids; Tara's fitter rejects reused ids as duplicated calls | `repro/adapters/agent.py` | adopted 12-02 |
| I10 | Collection layout | One collection directory per training task, run in parallel; reruns redo only ungraded tasks | Her fitter refuses a whole collection if any task failed | `repro/adapters/run.py collect` | adopted 12-02 |
| I11 | Evaluation mode | Live: each policy makes its own repair calls, paired by a shared first generation and seeds. The paper replays a fixed pool | Tara's controllers need fresh repairs and rollbacks | `repro/adapters/run.py evaluate` | adopted 12-02 |
| I12 | Cost currency for the joint comparison | The paper's vectors for every method: test = C_test, repair = C_gen, submit = verify with value R·P − C_ver; fast (C_ver 5) and slow (C_ver 90) oracle plus a C_ver sweep | One currency for one table; the paper's vectors are the cited ones | needs `Priors` and `value()` in `src/real_policies.py` to take R and C_ver (her defaults unchanged) | proposed 12-02, needs Tara |
| I13 | Give-up action | Add "give up" (utility 0) to Tara's controller in the paper-cost runs | The paper always allows it; without it her controller must submit at low belief, and post-release priors are low (F1, shared grader: 0.117 on the 45 post-release medium problems vs 0.592 on earlier ones) | `src/real_policies.py` | proposed 12-02, needs Tara |
| I14 | Rollback cost | Near zero (it restores a stored version), swept as a sensitivity | No counterpart in the paper; her 0.55 has no paper equivalent | `Priors.rollback_cost` | proposed 12-02, needs Tara |
| I15 | Tara's own cost vector | Kept, reported as one more point on the C_ver sweep (section 3) | Her model is the paper's at C_ver = 50 (scaled), not a different world | — | proposed 12-02 |
| I16 | ASK (human help) | Off in E0–E5: the paper has no ask and LCB has no hints. Built later as our extension (E6), with its own cost C_human swept against C_ver, on problems that have real hints | Team decision 12-02: we are doing ASK, later | Now: `allow_human=False` in the adapter's `Priors` (`repro/adapters/run.py` evaluate), and LCB tasks have no `human_hint`. Later: E6 in `PROJECT_PLAN.md` | planned |

## 3. Costs: why "testing is cheap, human help is expensive" fits the paper

Tara's costs encode that testing is cheap and human help is expensive. The paper encodes
that critics are cheap and the oracle verifier is expensive, with costs measured as
wall-clock time (CI waits, containers, API latency), not human effort. Both agree on the
first half. The difference is what the expensive action is.

Her terminal value 20·P − 10 is the paper's expected value of verifying, R·P − C_ver,
with R = 20 and C_ver = 10. Scaled by 5 to the paper's units:

| | Tara (×5) | Paper, fast oracle | Paper, slow oracle |
|---|---|---|---|
| Reward if correct | 100 | 100 | 100 |
| Verify / submit | 50 | 5 | 90 |
| Public-test run | 2 | 1 | 2 |
| Repair / refinement | 4.5 | 10 | 10 |
| Rollback | 2.75 | none | none |
| Ask a human | 6.5 | none | none |
| Submit only if P(correct) above | 0.5 | 0.05 | 0.9 |

So her setting is an intermediate-oracle regime between the paper's two, and "testing
is cheap" holds in all three. Two real differences: her repairs are relatively cheaper
(4.5 vs 10), which pushes her controller toward debugging, and she has no give-up.

Where human help fits: her `ask` does not reveal correctness; it raises the next
repair's success rate (default 0.40 → 0.75·0.65 + 0.25·0.20 ≈ 0.54). It is a better,
more expensive repair, not a substitute for verification. Whether it is "expensive"
depends on the oracle: at C_ver = 5 asking (6.5) costs more than just verifying, so a
rational controller almost never asks; at C_ver = 90 asking is cheap relative to
verifying and can pay when repairs alone are failing. Human help is expensive relative
to tests; relative to verification, only when verification is fast.

## 4. ASK, later (E6)

The paper has no help action, so ASK is our extension and is evaluated separately from
the paper comparison. Plan:

- Cost C_human as its own axis, swept against C_ver; prediction: asking pays only when
  C_human is small relative to C_ver and repair success is low.
- Needs problems where a hint carries real information: HumanEvalComm-style
  underspecified rewrites, or hints derived from LCB problems (to be designed). LCB as is
  has no hints, which is why ASK is off in E0–E5.
- What exists in Tara's code: a simulated helper, not a person. A task can carry a
  `human_hint` (and a `distractor_hint`); asking returns the real hint with probability
  `human_reliability`, else the distractor, and the hint goes into the next repair prompt
  (the adapter's repair prompt already has a slot for it). Her fitter does not estimate
  the hint dynamics (`human_reliability`, `helpful_repair`, `misleading_repair` are
  assumed); E6 needs training runs with asks to fit them like the other rates.
- Owner and benchmark: open (see `PROJECT_PLAN.md`, open decisions).

# `repro/`: Bayesian-control baseline + recovery controllers on LiveCodeBench

This folder is the shared experiment setup for the project. It joins two code bases:

- **Baseline replication** (Iris): Papamarkou et al. 2026, "Bayesian Control for Coding
  Agents" (arXiv 2606.24453), on LiveCodeBench with Qwen2.5-Coder-32B-Instruct. Generates
  3 candidates per problem, scores them with the paper's critics and verifier, and
  replays the paper's heuristic policies under its cost vectors (Table 7).
- **Recovery controllers** (Tara, `src/` at the repository root): a generate → public
  tests → repair loop with fixed-retry, one-step value-of-information and POMDP
  controllers (test, debug, rollback, submit), a fitter for the transition rates, and a
  Docker sandbox. Built for MBPP and HumanEval.

The **adapter** (`repro/adapters/`) runs Tara's pipeline unchanged on our benchmark,
split, grader and model server, so both code bases produce results on the same problems
under the same setup. Her rates map onto the paper's quantities: initial correctness =
prior, public-test false-pass rate = test-critic likelihood, repair success and
"keeps correct code correct" = the paper's refinement transition matrix (p01, 1 − p10).

What we chose when combining the two setups, and why (problems, split, prompts, grader,
correctness label, costs, ASK): `INTEGRATION.md`. What we are building and why:
`PROJECT_PLAN.md`. What has been run, with every decision and number: `EXPERIMENT_LOG.md`. How to add runs: `BEST_PRACTICES.md` (short version in
`AGENTS.md`).

## Layout

| Path | Whose | What |
|---|---|---|
| `paper_code/lcb_harness.py` | paper, verbatim | The paper's LCB loader, prompt, code extraction, critics and test runner, copied unmodified (a test checks this) |
| `lcb/generate.py` | ours | Candidate generation (vLLM or Ollama), grading, `--regrade`, `--difficulty`, `--released-after` |
| `lcb/grader.py` | ours, from the paper | The shared test runner (D5): the paper's `run_solution_functional` / `check_tests` with test inputs passed via a temp file instead of argv. Everyone grades with this |
| `baselines/heuristics.py` | ours | Heuristic policies, replay, paired bootstrap, prior and γ; `--label hidden|strict`, `--released-after` |
| `analysis/` | ours | Plots (Δ vs always-verify, C_ver sweep) |
| `run/lcb_pipeline.sh` | ours | Full baseline job: vLLM server, generation, regrades, heuristics, plots |
| `modal/lcb_baseline.py`, `slurm/lcb_baseline.sbatch` | ours | The baseline job on Modal (A100-80GB) or FarmShare |
| `adapters/` | ours | Task files from LCB (`lcb_tasks.py`), test runners with Tara's interface (`sandboxes.py`), paper prompts on Tara's Qwen client (`agent.py`), CLI (`run.py`: `prepare`, `collect`, `fit`, `evaluate`, `parity`) |
| `modal/recovery.py` | ours | Tara's pipeline via the adapter on Modal: collect → fit → evaluate |
| `ask/` | ours | ASK (E6): hint pilot (`hint_pilot.py`: does a hint from a simulated user raise repair success?) and its spec with the HumanEvalComm comparison (`HINT_PILOT_SPEC.md`); `modal/ask_pilot.py` runs it with the 32B model |
| `INTEGRATION.md` | shared | Decision record for combining the two setups |
| `new_experiment.py` | ours | Creates and checks run folders |
| `experiments/` | everyone | One dated folder per run, with `results.md`, `config.json`, outputs and plots |
| `tests/` | ours | Paper-code identity, heuristics vs the paper's code, split, adapter, run folder check |
| `../src`, `../tests`, `../scripts`, `../sandbox` | Tara | Recovery pipeline (see the root `README.md` and `SETUP.md`); never edited from here |

## Shared setup

| | |
|---|---|
| Model | Qwen2.5-Coder-32B-Instruct, bf16, vLLM 0.34.0, HF snapshot `381fc969…`; T = 0.7, 4000 max tokens (paper) |
| Benchmark | LiveCodeBench `code_generation_lite`, releases v1–v6, snapshot `0fe84c39…` |
| Baseline problems | LeetCode medium, 207 problems (paper Table 3) |
| Recovery problems | LeetCode, all difficulties, released after Qwen2.5-Coder-32B (2024-11-12): 103 problems, to avoid training-data contamination |
| Split | Paper's `split_one_generator`, seed 42, 75% train: 155 / 52 (baseline), 77 / 26 (recovery) |
| Grader | `repro/lcb/grader.py`: paper's functional runner with inputs via file (D5), 5 s per test, first 12 hidden tests; LiveCodeBench import header added (D3); `--harness repo` drops the header |
| Correctness | Strict (public AND hidden tests, Tara's definition) is primary; hidden-only (paper) reported for the Table 7 comparison |
| Costs | Paper's fast oracle (C_gen 10, C_syn 1, C_test 1, C_ver 5, R 100) and slow oracle (C_test 2, C_ver 90). Tara's controller still uses her own units, which equal the paper's model at C_ver = 50; putting her controller on the paper's vectors is proposed (`INTEGRATION.md` I12–I15) |
| Human help (ASK) | Off in the paper comparison (the paper has none; LCB has no hints). Pilots Q1–Q5 (status below). E6 benchmark decided 12-03: HumanEvalComm with HumanEval+ tests (`INTEGRATION.md` I17, `ask/HEC_SPEC.md`) |

Other datasets through the same adapter (secondary): Tara's MBPP subset and smoke
fixtures (`prepare --dataset mbpp|fixtures`), HumanEval via her `scripts/prepare_humaneval.py`,
EvalPlus (`humanevalplus|mbppplus`), and HumanEvalComm for ASK (`humanevalcomm`, built into the
gitignored `repro/data/`; it needs the local clone in `external/human-eval-comm`).

## Setup

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r repro/requirements.txt -r requirements.txt

# LiveCodeBench at the pinned snapshot (~4 GB, into ~/.cache/huggingface)
.venv/bin/hf download livecodebench/code_generation_lite --repo-type dataset \
    --revision 0fe84c3912ea0c4d4a78037083943e8f0c4dd505 --include "test*.jsonl"

# Optional: the paper's repo, for the tests that compare our copies with the original
git clone https://github.com/rvz16/bayesian_control_for_coding_agents external/bayesian_control_for_coding_agents
git -C external/bayesian_control_for_coding_agents checkout 2a3de1d

.venv/bin/python -m pytest repro/tests            # tests needing LCB or the paper repo skip without them
.venv/bin/python -m unittest discover -s tests     # Tara's suite
```

For GPU runs: `pip install modal`, `modal setup`, then see the docstrings of
`repro/modal/lcb_baseline.py` (run `::download` once to put the model and LCB on the
`fr-hf-cache` volume) and `repro/modal/recovery.py`. Logging to wandb is optional
(`WANDB_PROJECT`, Modal secret `wandb`).

## Common commands

All from the repository root.

```bash
# Baseline on Modal: 207 LCB-medium problems; or the 103 post-release problems
modal run --detach repro/modal/lcb_baseline.py::run
modal run --detach repro/modal/lcb_baseline.py::run --n 103 --difficulty all \
    --released-after 2024-11-12 --out /results/lcb_post_32b_modal

# Heuristics on any candidate records (both labels; post-release subset)
.venv/bin/python -m repro.baselines.heuristics <records.jsonl> --label strict --out <run>/eval/heuristics_strict.json
.venv/bin/python -m repro.baselines.heuristics <records.jsonl> --released-after 2024-11-12 --out <run>/eval/heuristics_post_release.json

# Recovery on Modal (default dataset lcb_post); smoke first
modal run --detach repro/modal/recovery.py::run --n-train 20 --n-eval 5 --out /results/recovery_lcb_post_smoke
modal run --detach repro/modal/recovery.py::run

# Recovery locally against any OpenAI-compatible server (e.g. Ollama for a smoke run)
R=repro/experiments/YYYY-MM-DD_R9_name
M="--base-url http://localhost:11434/v1 --model qwen2.5-coder:7b-instruct --api-key ollama"
.venv/bin/python -m repro.adapters.run prepare --dataset lcb_post --out $R/tasks
.venv/bin/python -m repro.adapters.run collect --tasks-dir $R/tasks --out $R/train $M --limit 4
# fit refuses fewer than 5 training tasks or thin support; for a smoke run add
# --min-training-tasks 4 --min-support 1 --min-row-tasks 1, or skip fit and evaluate with --allow-assumed-priors
.venv/bin/python -m repro.adapters.run fit $R/train --output $R/fit/fitted_model.json
.venv/bin/python -m repro.adapters.run evaluate --tasks-dir $R/tasks --out $R/eval $M --fitted-model $R/fit/fitted_model.json
.venv/bin/python src/summarize_real.py $R/eval/<timestamp>
```

## Status (2026-12-04)

| Run | What | Result |
|---|---|---|
| F1 | Baseline, 207 LCB-medium problems, Qwen-32B bf16 on Modal | Graded with test inputs via file (D5): train-split prior 0.4839, exactly the paper's fit (0.484 [0.44, 0.53]); held-out Δ vs always-verify (fast oracle, paper label): best-of-3 −20.0, syntax gate −1.0, public-test gate −4.9; paper Table 7: −21.9, −1.0, −4.3. The original Linux grading gave prior 0.24 because the paper's runner fails tests whose inputs exceed the OS argument limit. γ_test 0.826 [0.764, 0.891] vs paper 0.766 (inside CI); P(public pass \| correct) 0.991 vs 0.956 differs (thread 3, 21:15). Post-release subset (45): prior 0.117 vs 0.592 before the cutoff. Pilot until someone signs off the numbers |
| R0–R2 | (see below) | Graded before D5; regrade before using any number |
| R0–R2 | Adapter smoke runs with a local 7B model on LCB, LCB post-release, MBPP and fixtures | Pipeline works end to end; numbers are not meaningful |
| Q1 | ASK hint pilot smoke, 7B | Pipeline works; numbers not meaningful |
| Q2 | ASK hint pilot, 32B: 104 failed attempts at post-release problems from F1, repaired once with no hint, a failing hidden test as the hint, or a dialogue with a simulated user | No hint helps: repair success 4.8% without a hint; test hint −1.4 points, dialogue +1.0, both CIs far from the +14 points given by Tara's default hint priors. The model never chose to ask (0/208) |
| Q3 | HumanEvalComm replicated with the 32B (their prompts and evaluator), plus LCB with 30/50/90% of the statement removed | The 32B almost never asks: 3/775 HumanEvalComm problems, 0/412 LCB items, even with 90% removed |
| Q4 | Is it the wording? Same attempts as Q2 | A separate "ask or NO_QUESTIONS" step makes it ask 43% of the time; saying a knowledgeable user is available does not (0%). Asking still does not raise repair success; telling it the failing test may be a symptom adds at most about 2 points |
| Q5 | Does repair improve with reasoning before code, or memory of earlier attempts? Same attempts as Q2 | Reasoning alone: −0.5 points. Up to 3 code-only repairs: 5.8%. Up to 3 repairs in one chat with reasoning: 9.1% (10 problems solved vs 6), the best so far but not established (+3.4 [−1.8, +9.2] vs 3 code-only rounds). Every prompt tried stays far below the controller's default repair-success prior of 0.40 |
| Q7 | S*'s self-debugging setting (LCB v2, 235 LeetCode problems, 2023–24), 2–3 repair rounds | Consistent with S*: 2 rounds fix 17.5% [11.5, 24.2] of failures vs S*'s 23% (inside the CI, near its top). A fresh attempt at equal calls does as well (20.9%). With the same pipeline, repair works on these problems and not on post-release ones, so the low rates come from the problems, not our pipeline. Plain repair reads 13–14% because a few timing-dependent tests flip between regrades (the pre-registered number does not) |
| Q8 | ASK on HumanEvalComm (E6 benchmark, I17), train split: Tara's agent repairs failed attempts at damaged descriptions with or without the simulated user's answer (the original description) | The answer helps far above the 6.5-point bar: repair success 18.3% → 64.9% (+46.6 [36.5, 57.1]); +55.0 on problems the model solves when intact, +16.5 on those it does not. Best case (full answer, always given); placebo cell too small. Ran at T = 0.2 by mistake; superseded by Q9 |
| Q9 | Q8 at T = 0.7, plus a realistic user who only answers the agent's own questions (`ask_q`, the pre-registered E6 condition) | Above the bar: repair success after a visible failure 17.7% → 35.4% with the realistic user (+17.7 [11.5, 24.3]); 67.0% with the whole description; a fresh attempt 4.3%. Asking is worth +1.3 at human cost 1.3, counting the agent's question call; break-even human cost about 2.6. Simulated user (same model), first-attempt failures only, placebo cell too small |
| A5 | E6 cost sweep with Q9's rates, Tara's controller, no model calls | The controller's choice to ask flips as the user's usefulness goes from Q9's 0.354 down to 0.177, for any human cost from 0 to about 3 (counting the question call), including her default 1.3. So user realism matters for E6; the team decides between a small human check and reporting a threshold curve (`PROJECT_PLAN.md` step 5) |
| Next | Repair success is the main open problem: 4–6% on post-release, below break-even, so no controller repairs (A6, A7); research or a team decision comes before E1 (`PROJECT_PLAN.md` Handoff; log thread 6, 21:41). Then recovery on the chosen problems (Modal); baseline on the same 103 for the joint table; shared cost vector with Tara. ASK: E6 controllers on the HumanEvalComm eval split with the realistic user (`--ask-user realistic`), C_human swept; measured priors resolved, smoke passed (Q11), full run Q12 running since 12-04 21:30 (`ask/HEC_SPEC.md` section 5b). Open work and what each needs: `PROJECT_PLAN.md`, "Handoff: open work" | |

See each run's `results.md` under `experiments/` for details.

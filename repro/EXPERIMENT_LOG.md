# Experiment Log

Replication baseline: Papamarkou et al., "Bayesian Control for Coding Agents"
(arXiv 2606.24453, EMNLP 2026). Code: `external/bayesian_control_for_coding_agents`
(github.com/rvz16/bayesian_control_for_coding_agents, commit `2a3de1d`, unmodified).

Each thread has its own section, one per project component. Newest entries at the
bottom of each thread, header `**YYYY-MM-DD HH:MM: <run ID>, <what>**`. Every run has a
folder in `repro/experiments/` with `results.md` and `config.json`; rules in
`repro/BEST_PRACTICES.md`.

| Thread | Component | Owner | Run IDs |
|---|---|---|---|
| 1 | Environment, data, infrastructure | Iris | E |
| 2 | Baseline: LCB candidate generation | Iris | S, F |
| 3 | Baseline: heuristic policies | Iris | H, P |
| 4 | Recovery pipeline on LCB (adapter to Tara's `src/`) | Iris, Tara | R |
| 5 | POMDP controllers, simulator and fitter (`src/`) | Tara | T |
| 6 | Cross-component analysis (joint tables, figures) | anyone | A |
| 7 | ASK: human help (E6), hint pilot | Iris | Q |

## Code layout: ours vs the paper's

| Path | Whose | What |
|---|---|---|
| `external/bayesian_control_for_coding_agents/` | paper | untouched clone @ `2a3de1d`; our code never imports it (tests do, to compare) |
| `repro/paper_code/lcb_harness.py` | paper, copied verbatim | the 10 functions + 4 constants we use: `load_lcb`, `decode_private_tests`, `build_prompt`, `extract_code`, `critic_L0_syntax`, `check_tests`, `run_solution_functional`, `run_solution_stdin`, `_parse_lcb_test_input`, `_parse_lcb_test_output`; `CACHED_LCB`, `TEST_PYTHON`, `TIMEOUT_S`, `MAX_PRIVATE_TESTS`. Only the import block is ours. |
| `repro/lcb/generate.py` | ours | generation loop (Ollama or vLLM backend, parallel workers, resume), LiveCodeBench import prelude (D3), scoring into the paper's record schema, `--regrade` |
| `repro/slurm/lcb_baseline.sbatch` | ours | FarmShare job: vLLM server + generate + regrade check + heuristics + plots |
| `repro/baselines/heuristics.py` | ours | all heuristic policies, replay, bootstrap, prior/γ (re-implementations; no paper code) |
| `repro/tests/` | ours | `test_paper_code_verbatim.py` (copies identical to originals), `test_heuristics.py` (hand-computed + equivalence to paper code) |
| `repro/experiments/` | ours | one dated folder per run: outputs, results, plots, and a README with the exact command (see `repro/AGENTS.md`) |
| `src/`, `tests/` | Tara (commit `a67f4d4`) | recovery pipeline: Qwen client, Docker runner, generate/test/repair collection, fitter, fixed-retry / one-step VoI / POMDP controllers, synthetic simulator. Not edited by us |
| `repro/adapters/` | ours | runs `src/` on LCB-medium with our split, grader and vLLM server (thread 4) |
| `repro/modal/recovery.py` | ours | Modal job for the adapter: collect → fit → evaluate |
| `repro/new_experiment.py` | ours | creates run folders (`config.json` with git commit and versions, `results.md` template) and checks them (`--check`, also run by `pytest`) |
| `repro/README.md`, `repro/BEST_PRACTICES.md`, `repro/AGENTS.md`, `repro/PROJECT_PLAN.md` | ours | what is here, run and audit rules, short rules for people and agents, project plan |

Run everything from the project root, e.g. `.venv/bin/python -m pytest repro/tests`.

---

## Global decisions

| Decision | Choice | Notes |
|---|---|---|
| Benchmark | LCB-medium: LeetCode, `difficulty=medium`, releases v1–v6 (`lcb_version="all"`) | 207 problems, matches paper Table 3. Baseline replication only; recovery experiments use the 103 post-release LeetCode problems (12-02, `INTEGRATION.md` I2) |
| Correctness label | strict (public AND hidden) primary; hidden-only for paper comparisons | 12-02, `INTEGRATION.md` I8 |
| Combining with Tara's pipeline | adapter, no edits to `src/`; all choices in `repro/INTEGRATION.md` | 12-02 |
| ASK (human help) | off in E0–E5; planned later as E6 | 12-02, team decision; `INTEGRATION.md` I16 |
| E6 / ASK benchmark | HumanEvalComm's damaged descriptions + HumanEval+ tests; the user's answer (`human_hint`) is the original description; same actions and state; split by problem as humanevalplus (118 / 39); LCB post-release stays the main setting | 12-03, team decision; `INTEGRATION.md` I17; why, papers, controls: `repro/ask/HEC_SPEC.md` |
| Scope vs the original proposal and progress report | every item mapped in `PROJECT_PLAN.md` ("Coverage of the original proposal"); PPO promoted from stretch to E7 (promised in the progress report); attempt-dependent repair rates (E3) and richer observations, incl. model confidence (E8), added; ClassEval dropped to stretch | 12-02 |
| Generator (real runs) | Qwen2.5-Coder-32B-Instruct | Paper targets (Tables 5, 6): prior 0.484 [0.44, 0.53], γ_test 0.766 |
| Generator (smoke tests) | Qwen2.5-Coder-7B-Instruct | |
| Critics | syntax (`ast.parse`), public tests | LLM-judge critic dropped |
| Verifier | LCB hidden tests | |
| Cost regimes | fast oracle: C_ver=5, C_syn=C_test=1, C_gen=10; slow oracle: C_ver=90, C_syn=1, C_test=2, C_gen=10 | R=100 in both (paper §5.2) |
| Candidates per problem | 3 | paper §5.4 |
| Audits | sign-off by someone other than the owner that the reported numbers match the saved outputs; no reruns of generation or collection | 12-02, Iris; `BEST_PRACTICES.md` section 5 |
| Significance | every comparison (policies, runs, ours vs paper) reported with a 95% bootstrap CI over problems; "matches"/"beats" only if the CI says so; a CI including 0 is "not resolved" | 12-02, Iris; `BEST_PRACTICES.md` section 7 |
| Cost currency (joint tables) | paper units, R = 100; every method run and scored under three columns: paper fast (C_ver 5), paper slow (C_ver 90), Tara's vector ×5 (C_ver 50); any model call after the first costs the column's C_gen; give-up allowed in the paper columns; rollback 0 in the paper columns | 12-02 21:35, Iris; Tara to review. `INTEGRATION.md` I12–I15 and section 3 "Decision" |

## Deviations from the paper

| # | Deviation | Reason | Status |
|---|---|---|---|
| D1 | No LLM-judge critic (Cr_llm / L3) | team decision | in effect |
| D2 | Smoke runs use Ollama Q4_K_M quantized weights, not bf16 on vLLM | runs on Mac | smoke only |
| D3 | Prepend LiveCodeBench's standard import header to model code before running public and hidden tests (`--harness lcb_prelude`). Prompt unchanged. | Repo's test driver has only `import sys, json`; 149/207 LCB-medium starter stubs use `List[...]` etc. without importing them, so correct code crashes with `NameError`. LeetCode and official LiveCodeBench pre-import these. | in effect from S2 |
| D4 | (open) Verifier = hidden tests only, capped at 12 (repo behaviour). Official LiveCodeBench grades public + hidden together. | In S2, 3/60 candidates fail a statement example yet pass all hidden tests (problems 3141, 3033 have exactly 12 hidden tests, so not the cap). These are wrong solutions counted as Y=1. | open, kept as repo for now |
| D5 | (proposed) Pass functional-test arguments to the test process through a temp file instead of one argv string. Driver, prelude, 12-test cap and 5 s timeout unchanged. | The paper's `run_solution_functional` puts `json.dumps(args)` on the command line. Linux rejects one argument over 128 KB, macOS over ~1 MB total; the `OSError` is counted as a failed test. On LCB-medium 316/2484 functional hidden tests are over 128 KB (100/207 problems), so grading depends on the OS: F1 prior 0.238 on Linux, 0.360 on macOS, 0.488 with arguments via file. Only the file version reproduces the paper (train prior 0.4839, exactly their fit). Thread 3, 2026-12-02 20:40. | **in effect from 12-02 20:50** (Iris; Tara to confirm for her own runs). Implemented in `repro/lcb/grader.py`, used by `generate.py` and `repro/adapters/sandboxes.py`; records carry `grader: lcb_args_file_v1`. Records without it (S1, S2, F1 originals, R0–R2) were graded via argv and must be regraded before use. |

---

## Thread 1: Environment and data setup

**2026-11-16: Python environment**
- `.venv/` at project root, Python 3.11.16 (Homebrew).
- Installed: numpy, scipy, pandas, datasets, huggingface-hub, openai, tqdm, pyyaml, python-dotenv, pytest, requests.
- Skipped from the paper repo's `requirements.txt`: swebench, docker, anthropic, scikit-learn, statsmodels, matplotlib, seaborn (not needed for LCB).
- Check: `analysis.controller` and `calibration.lcb` import cleanly.

**2026-11-16: LiveCodeBench download**
- `livecodebench/code_generation_lite`, files `test.jsonl` … `test6.jsonl`, snapshot `0fe84c39…` (the one the repo's loader expects), 4.2 GB in `~/.cache/huggingface`.
- Counts via `load_lcb(..., lcb_version="all")`: LeetCode easy 135 / medium 207 / hard 102, matching paper Table 3. `lcb_version="v1"` gives only 90 medium.
- Per LCB-medium problem: public tests median 2 (range 2–4); hidden tests median 25 (range 12–100).
- Note: the repo's verifier caps hidden tests at `MAX_PRIVATE_TESTS = 12` (`calibration/lcb.py`). Kept as-is for now.

---

**2026-12-02: FarmShare access**
- Local `~/.ssh/config` `Host farmshare` (login.farmshare.stanford.edu, user iriscai) now has `ControlMaster auto`, `ControlPath ~/.ssh/cm/%r@%h:%p`, `ControlPersist 12h`, `ServerAliveInterval 60`. User logs in once (password + Duo); later commands reuse the socket. End early with `ssh -O exit farmshare`.
- Cluster survey (read-only; login node rice-01):
  - `gpu` partition: 6 nodes (oat-01..06), each 4× NVIDIA **L40S 48 GB** (not A40), 64 CPUs, 256 GB RAM. 2-day wall limit.
  - QoS `gpu`: max 4 GPUs per user, 4 running / 32 submitted jobs per user. QoS `normal`: 1 GPU per user. `long`: 7 days, CPU only (cpu=128).
  - Queue on 2026-12-02 14:40: all 6 GPU nodes allocated, ~20 GPU jobs pending → expect waits.
  - Storage: `/scratch/users/iriscai` (NFS, 28 TB free on the shared volume, no per-user quota shown; 30 GB used by other projects; same as `/farmshare/user_data/iriscai`). Home is NFS, 5.8 GB used.
  - Software: system Python 3.12.3, `uv` in `~/.local/bin`, Lmod modules incl. `cuda/12.9.0` (needs `bash -l`).
- Implication: Qwen2.5-Coder-32B bf16 (~65 GB) needs 2 L40S with tensor parallel 2 (96 GB total), within the 4-GPU limit.

**2026-12-02: FarmShare copy, environment, downloads**
- Project root on cluster: `/scratch/users/iriscai/failure-recovery/` (rsync of `repro/` without `repro/data`, `EXPERIMENT_LOG.md`, and the paper clone `external/bayesian_control_for_coding_agents`). Re-synced after the generate.py / heuristics.py changes below.
- Env: uv venv `/scratch/users/iriscai/venvs/failure-recovery`, Python 3.12, vllm 0.34.0, torch 2.14.0+cu130 (CUDA 13.0 wheels), plus the same packages as the local `.venv`. uv cache in `/scratch/users/iriscai/.uv-cache`. Build log: `logs/build_env.log`.
- Downloads to `HF_HOME=/scratch/users/iriscai/hf` (80 GB total; log `logs/download.log`): LCB `test.jsonl`…`test6.jsonl` at snapshot `0fe84c39…` (same as local and as the paper's `CACHED_LCB`), `Qwen/Qwen2.5-Coder-7B-Instruct`, `Qwen/Qwen2.5-Coder-32B-Instruct` (snapshot `381fc969…`). Jobs run with `HF_HUB_OFFLINE=1`.
- Check: `pytest repro/tests` on the cluster env, 33 passed.
- Open: CUDA 13 wheels need a recent driver on the oat nodes; the smoke job's `nvidia-smi` / `torch.cuda.is_available()` will show it.

**2026-12-02 20:20: Shared folder for the team (prepared for GitHub, not pushed)**
- `repro/` is the shared folder: code, `README.md` (what is set up and how it joins Tara's pipeline), `BEST_PRACTICES.md` (run folders, `results.md` / `config.json`, auditing, components, comparability, git), `AGENTS.md` (short version), `requirements.txt`, and this log and `PROJECT_PLAN.md` (moved from the project root).
- Run outputs moved from `repro/data/` into dated run folders in `repro/experiments/`: S1, S2 (with H1, P1), R0, R1 (dataset smoke: fixtures, MBPP), R2 (post-release smoke), plus F1 (downloaded from Modal). Each has a back-filled `results.md` and `config.json`; back-filled runs record commit `a67f4d4` with `dirty: true`, because `repro/` was not in git yet. Paths in code, tests, logs and run outputs were rewritten to the new locations; absolute paths in R0's outputs were made repo-relative (so the fitted-model hash in R0's eval manifest no longer matches; noted in its `config.json`). An interrupted R2 evaluate attempt (2 of 4 trajectories) was deleted.
- `repro/new_experiment.py`: creates a run folder with date, git commit, branch, uncommitted diff (`code.diff`) and package versions; `--check` enforces the folder name, required files and keys, status values, no final runs on uncommitted code, no files over 50 MB, no home-directory paths or tokens. `repro/tests/test_experiments.py` runs the check.
- `repro/modal/recovery.py` now writes the standard layout: `tasks/`, `train/`, `fit/fitted_model.json`, `eval/`, `logs/vllm.log`.
- Tests that compare with the paper's repo skip when `external/` is absent (it is not committed; README says how to clone it at `2a3de1d`). `external/` and `papers/` are git-ignored.

## Thread 2: LCB candidate generation (smoke)

**2026-11-16: Run S1, Qwen-7B smoke on 5 problems**
- Script: `repro/lcb/generate.py` (then named `scripts/smoke_lcb.py`; uses the paper's `load_lcb`, `build_prompt`, `extract_code`, `critic_L0_syntax`, `check_tests`; skips the LLM judge so no API key is needed).
- Command (current paths): `.venv/bin/python -m repro.lcb.generate --n-instances 5 --out repro/experiments/2026-11-16_S1_lcb_smoke_7b --harness repo`
- Hyperparameters: model `qwen2.5-coder:7b-instruct` (Ollama, 7.6B, Q4_K_M), temperature 0.7, max tokens 4000, num_ctx 16384, 3 candidates per problem, shuffle seed 42 (same sampling as repo).
- Problems: 2833, 2916, 3200, 3492, 3794.
- Output: `repro/experiments/2026-11-16_S1_lcb_smoke_7b/qwen25_7b_ollama/critic_results.jsonl` (repo schema) + `raw_responses/`.
- Results: 15 candidates; Y=1: 0/15; syntax pass: 14/15; public tests pass: 0/15. Generation time median 8.7 s, max 174.7 s (that candidate failed syntax, likely hit the token limit).
- Diagnosis: results are a harness artifact, not model quality. The repo's functional test driver starts with only `import sys, json`; model code uses `List[...]` (as in LeetCode's own starter code), so every run dies with `NameError: name 'List' is not defined` before any test executes. LeetCode and the official LiveCodeBench harness pre-import `typing` etc.
- Status: S1 results are invalid. Decision D3 pending (add standard imports vs. keep repo harness).

**2026-11-16: Decision D3, import prelude**
- Chose adding imports in the grader over changing the prompt: keeps the paper's prompt and model behaviour, and matches how LeetCode / official LiveCodeBench grade.
- `--harness lcb_prelude` (default) prepends LiveCodeBench's import header (`from typing import *`, `collections`, `heapq`, `math`, …, `sys.setrecursionlimit(50000)`) to the extracted code for public and hidden tests. The syntax critic still sees the raw code. `--harness repo` reproduces the old behaviour. Each record stores `harness`.
- Check: re-graded S1's saved responses with the prelude (no regeneration). Tests now execute: 1/15 candidates fully correct (2916 p2, 12/12 hidden), others show partial passes instead of crashing.

**2026-11-16: Run S2, Qwen-7B on 20 problems, prelude harness**
- Command (current paths): `.venv/bin/python -m repro.lcb.generate --n-instances 20 --out repro/experiments/2026-11-16_S2_lcb_smoke_7b`
- Hyperparameters: same as S1 (Ollama `qwen2.5-coder:7b-instruct` Q4_K_M, temperature 0.7, max tokens 4000, num_ctx 16384, 3 candidates, seed 42), harness `lcb_prelude`. First 5 problems are S1's 5.
- Infra note: two earlier launches as background jobs died after 0 and 3 candidates (killed with the launching shell); the reported run was in the foreground (11 min). Output overwritten by the final run.
- Output: `repro/experiments/2026-11-16_S2_lcb_smoke_7b/qwen25_7b_ollama/critic_results.jsonl`, `raw_responses/`, `run.log`.
- Results (60 candidates, 20 problems):
  - Y=1: 15/60 → prior (Beta(1,1)) 0.258. First candidate correct on 5/20 problems; ≥1 of 3 correct on 9/20.
  - Syntax critic passes 60/60 → γ_syn = −0.038 (uninformative, as in the paper).
  - Public tests vs Y: TP 12, FP 11, FN 3, TN 34 → γ_test = +0.509 (paper's Qwen-32B: 0.766).
  - Generation time median 5.9 s, max 23.8 s.
- Observation → D4: the 3 false negatives (3141 p0, 3141 p2, 3033 p2) are wrong solutions that fail a statement example but pass all 12 hidden tests.
- Caveat: 20 problems, 7B, 4-bit. Not comparable to paper numbers; this is a pipeline check.

**2026-11-16: Restructure into `repro/` + verification (no new generation)**
- Moved our code and data under `repro/`; paper functions copied verbatim into `repro/paper_code/lcb_harness.py` (extracted with `inspect.getsource`, not retyped). Our code no longer imports from `external/`.
- Prelude checked against LiveCodeBench source (`lcb_runner/evaluation/testing_util.py`, `import_string`, commit `28fef95`). The S1/S2 version had the same imports with the 16 `import x` lines merged into one line; `generate.py` now uses LiveCodeBench's exact string.
- Verification:
  - `test_paper_code_verbatim.py`: all 10 functions have source identical to the paper repo; 4 constants identical.
  - Regraded S2's 60 saved responses with `repro/` code + exact prelude (`--regrade`): 0 field differences vs the original S2 records (Y, syntax, public tests, pass rates, code length).
  - Regraded S1 with `--harness repo`: 0 differences vs original S1 (all Y=0). With `--harness lcb_prelude`: Y=1 on 1/15 (2916 p2), as in the D3 check.
  - Regraded records are in `critic_results.regraded.jsonl` next to each original.

**2026-12-02: vLLM backend for generate.py**
- `--backend vllm` sends the same prompt (paper's `build_prompt`, single user message) to an OpenAI-compatible vLLM server; same temperature 0.7 and max tokens 4000. Records also store prompt/completion tokens and `finish_reason`.
- `--workers N` runs problems/candidates in a thread pool; records are appended as they finish (file order is no longer problem order; replay sorts by patch_id). Re-running skips (problem, patch) pairs already in the file, so a killed job can resume.
- Check: regraded S2 with `--workers 8`: 0 differences in Y, syntax, public tests, pass rates, code length vs original S2.
- Grading timeout is the paper's 5 s per test; with many parallel workers a slow-but-correct solution could time out. The Slurm job therefore re-grades every run with 8 workers afterwards and prints how many records change.

**2026-12-02: Slurm job, `repro/slurm/lcb_baseline.sbatch`**
- One script, parametrised by `MODEL`, `KEY`, `N`, `TP`, `OUT`: starts `vllm serve` (bf16, `--max-model-len 8192`, `--gpu-memory-utilization 0.90`, tensor parallel TP), waits for `/health`, runs generate (32 workers, vLLM backend), kills the server, regrades with 8 workers and diffs, runs heuristics and plots. Partition `gpu`, QoS `gpu`, 32 CPUs, 128 GB RAM. Logs: `logs/lcb-baseline-<jobid>.out`, server log `$OUT/vllm.log`.
- C1 (job 2059562): smoke, Qwen2.5-Coder-7B-Instruct bf16, 1 GPU, 5 problems, `OUT=repro/data/cluster_smoke`, 45 min limit. Submitted, pending.
- F1 (job 2059563): **paper baseline run**, Qwen2.5-Coder-32B-Instruct bf16, 2 GPUs TP=2, all 207 LCB-medium problems × 3 candidates, `OUT=repro/data/lcb_medium_32b`, 4 h limit. Submitted with `--dependency=afterok:2059562`, so it starts only if C1 succeeds.
- Difference from local S1/S2: bf16 weights via vLLM instead of 4-bit Ollama (removes D2 for these runs).

**2026-12-02 16:10: Review of the job, resubmitted as F1 (job 2060084)**
- C1 and the first F1 sat in the queue for about 1 h with an estimated start of 21:55. Cancelled both (2059562, 2059563). F1 resubmitted alone, no smoke dependency, `--time=02:00:00`.
- Checked against the paper's `calibration/lcb.py` + `_common/generators.py`: they also serve `Qwen/Qwen2.5-Coder-32B-Instruct` from local vLLM (key `qwen25_32b`), single user message from `build_prompt`, temperature 0.7, max_tokens 4000, 3 patches; scoring is the same as ours apart from the extra `L1_lint` field, which no Table 7 policy uses. The repo does not record their `vllm serve` flags or vLLM version.
- Fixes to the job script before resubmitting:
  - `--max-model-len` 8192 → 16384 (vLLM rejects requests where prompt + 4000 max tokens exceeds the limit; that would silently drop candidates).
  - Second generate pass after the first, which only redoes failed (problem, patch) pairs.
  - Added a regrade with the paper's unmodified harness (`--harness repo`, new `--regrade-out critic_results.repo_harness.jsonl`) and heuristics on it (`heuristics_repo_harness.json`), so we have both the exact-paper-harness baseline and the D3 baseline.
  - Prints record count, problems with < 3 candidates, `finish_reason` counts, and regrade differences.
  - vLLM bound to 127.0.0.1; venv activated before `set -u`.
- Checks: dry run of all post-generation steps on a copy of S2 (records 60/60, regrade 0 differences, all outputs written); `bash -n` ok; 33 tests pass locally and on the cluster; `vllm serve` options exist in vLLM 0.34 source. The "Failed to import vllm._C" warning on the login node comes from vLLM's CPU fallback (no GPU there); the CUDA path loads `_C_stable_libtorch`, which is installed.
- On S2 the harness matters a lot: Y=1 on 15/60 candidates with the prelude, 5/60 with the paper's harness.
- Still unverified until the job runs: the oat nodes' driver supports the CUDA 13 wheels.

---

## Thread 3: Heuristic baselines

Scope: `always_verify`, `best_of_3`, `gate(syntax)`, `gate(public tests)`, `fixed_pipeline` (syntax AND public tests). Self-Refine / Reflexion are with the trajectory-generation teammate.

**2026-11-16: Audit of repo implementations (no code written yet)**
- The paper's LCB numbers come from `analysis/lcb_compare.py`, which uses the policies in `analysis/controller.py` replayed by `simulate_policy`.
- Mismatches between paper text and repo code:
  1. `always_verify`: text (App. A.6.1) moves to the next candidate after a failed verify; code stops after one verify. **Open.**
  2. `best_of_3`: text verifies all 3 and keeps the best (3·C_gen + 3·C_ver); code generates twice more and verifies only the 3rd candidate. **Open.**
  3. `gate(public tests)`: code charges the syntax-critic cost instead of C_test (matters only in the slow-oracle regime). **Open.**
  4. `fixed_pipeline`: code runs syntax + LLM judge and skips public tests. Without the judge the code version never verifies, so we use syntax AND public tests. **Decided by necessity.**
- Matches: gates regenerate on fail until the 3 candidates run out, then give up; first generation is treated as sunk cost for every policy.

**2026-11-16: Implementation, `repro/baselines/heuristics.py`**
- Policies replay one problem's 3 candidates in patch_id order. First generation sunk for all policies; each further candidate costs c_gen. Verify is terminal except in `always_verify_retry` and `best_of_3`.
- Both versions implemented where text and code disagree (decision: keep both, compare):

  | Policy | Version | Rule |
  |---|---|---|
  | `always_verify` | code (Δ reference) | verify candidate 0, stop |
  | `always_verify_retry` | text | verify candidates in order until one passes |
  | `best_of_3` | text | verify all 3 (2·c_gen + 3·c_ver), reward if any passes |
  | `best_of_3_repo` | code | 2·c_gen, verify only candidate 2 |
  | `gate_syn` | both | syntax; pass → verify, fail → next candidate; out → give up |
  | `gate_test` | text | public-test gate charged c_test |
  | `gate_test_repo` | code | public-test gate charged c_syn |
  | `fixed_pipeline` | ours | pay c_syn + c_test on every candidate (no short-circuit, per A.6.1); verify iff both pass |

- `best_of_3` text says 3·C_gen; we charge 2·C_gen to keep the sunk-first-generation convention consistent across policies.
- Δ = per-problem utility minus `always_verify`, paired bootstrap 95% CI (B=1000, seed 42), as in repo `lcb_compare.py`. Also reports Beta(1,1) prior and γ per critic.
- Tests (`repro/tests/test_heuristics.py`, 17 pass): hand-computed utilities for every policy on a toy pool (slow oracle); gate give-up path; exact agreement of `always_verify`, `best_of_3_repo`, `gate_syn`, `gate_test_repo` with the repo's own `simulate_policy` + policies on all 512 possible 3-candidate pools, both regimes.

**2026-11-16: Run H1, heuristics on S2**
- Command (current paths): `.venv/bin/python -m repro.baselines.heuristics repro/experiments/2026-11-16_S2_lcb_smoke_7b/qwen25_7b_ollama/critic_results.jsonl` → `heuristics.json` next to the records.
- Fast oracle (C_ver=5): mean utility always_verify 20.0, gate_syn 19.0, always_verify_retry 17.5, best_of_3_repo 15.0, best_of_3 10.0, gate_test 9.15, gate_test_repo 9.15, fixed_pipeline 7.05. Winner: always_verify; all CIs on Δ include 0 except gate_syn (−1).
- Slow oracle (C_ver=90): gate_test_repo −37.6 (Δ +27.4 [+10.7, +43.2]), gate_test −39.7 (Δ +25.3 [+8.9, +40.9]), fixed_pipeline −41.8 (Δ +23.2), always_verify −65.0, gate_syn −66.0, best_of_3_repo −70.0, always_verify_retry −195.0, best_of_3 −245.0. Winner: public-test gate.
- Sanity checks vs paper: always_verify wins with cheap verification (regime C); public-test gating wins with expensive verification (regime B); gate_syn = always_verify − c_syn because syntax always passes. All three match the paper's qualitative claims.
- Notes: gates solve only 25% although 45% of problems have a correct candidate, because public-test false positives lead to a terminal failed verify. The text versions of always_verify / best_of_3 score below the code versions in both regimes (they pay c_ver up to 3 times); the gap is large only in the slow regime.

**2026-11-16: Verification of H1 after restructure**
- Re-ran `repro.baselines.heuristics` on S2: `heuristics.json` identical to H1.
- Cross-check on the real S2 pools against the paper's code: for `always_verify`, `best_of_3_repo`, `gate_syn`, `gate_test_repo`, the paper's `simulate_policy` + policies + `paired_bootstrap_ci` give the same mean utility, Δ and 95% CI as ours in both regimes.
- Prior and γ from the paper's `compute_likelihoods` on the same records: prior 0.2581, γ_syn −0.0375, γ_test 0.5094, identical to ours.
- The text-version policies (`always_verify_retry`, `best_of_3`, `gate_test`, `fixed_pipeline`) have no paper code to compare against; they are covered by the hand-computed tests only.

**2026-11-16: Audit against paper Table 7 (no new runs)**
- Paper sections reproduced: §5.3 + App. A.6.1 (policy definitions), §5.4 single-shot calibration (m=3 patches, Beta(1,1) prior / likelihoods), §5.5 Δ metric, App. A.6.3 replay ("regenerate consumes the next patch"), Table 5 (prior), Table 6 (γ), Table 7 (Δ per policy).
- Paper target, Table 7, LCB-medium / Qwen2.5-Coder-32B: BoN −21.9, gate_syn −1.0, gate_test −4.3, gate_llm −12.1, FP −13.9, SR −16.0, Rfx −16.4, BG +0.0, BDP +0.0.
- Inference 1: Table 7 baselines are the repo-code versions. BoN is −20.0 (= −2·C_gen) or close in most function-level cells, which `best_of_3_repo` gives when P(Y) of candidate 2 ≈ candidate 0; the text version would add −2·C_ver. gate_syn is exactly −1.0 (= −C_syn) in most cells, which holds only if always_verify is the single-verify code version. So compare our `*_repo` columns and `always_verify` to Table 7.
- Inference 2: Table 7's caption says the slow-oracle vector, but the LCB rows look like fast-oracle (C_ver=5) numbers: BG = BDP = +0.0 (Bayesian control ≡ always_verify, expected only when verification is cheap; at C_ver=90 the verify threshold is b > 0.9, far above prior 0.48); gate_test is negative on LCB-hard (−9.7) with prior 0.10 and γ_test 0.70, where gating at C_ver=90 avoids ~80 utility of failed verifies per problem; §6.2 says "SWE-Bench Lite uses the slow oracle (C_ver=90)", implying function-level cells don't.
  - **Confirmed in the paper repo:** `analysis/diversity/diversity_fixes/scripts/protocol.py` defines `paper_regime(bench)` = `"slow" if bench.startswith("swe") else "fast"`, and `scripts/run_synthesis_endtoend.py` / `run_synthesis_live.py` label their costs "fast-oracle cost vector (synthesis benchmarks)" (C_gen=10, C_critic=1, C_ver=5, R=100). So the Table 7 LCB numbers are fast-oracle; the caption is wrong for function-level rows.
  - Consequence: our fast-oracle `always_verify`, `best_of_3_repo`, `gate_syn`, `gate_test` columns are the ones to compare with Table 7's LCB-medium row. Slow-oracle LCB results are an extension beyond what the paper reports.
  - The eval split is produced by the repo's `scripts/synthesis_train_test_split.py` (SPLIT_SEED=42); see the 2026-12-02 entry below.
- Not reproducible from our side yet: Table 7 is on the held-out 25% eval split of the problems present in calibration ∩ Self-Refine ∩ Reflexion runs ("STAT_ANCHOR"). Our runs score every problem. Heuristics have no fitted parameters, so this changes only which problems are averaged.
- Not comparable by design: FP (paper = syntax AND LLM judge; ours = syntax AND public tests), gate_llm (dropped).

**2026-11-16: Plots P1 on S2**
- Script: `repro/analysis/plot_heuristics.py` (ours; added matplotlib 3.11.2 to `.venv`).
- Command: `.venv/bin/python -m repro.analysis.plot_heuristics repro/experiments/2026-11-16_S2_lcb_smoke_7b/qwen25_7b_ollama/critic_results.jsonl --title "..."`
- Outputs next to the records: `delta.png` (Δ vs always_verify with 95% CIs, both regimes; same numbers as H1), `cver_sweep.png` (mean utility vs C_ver ∈ [0, 100], step 2, other costs from slow oracle: C_gen=10, C_syn=1, C_test=2, R=100).
- Sweep readings (step 0.5): gate_test overtakes always_verify at C_ver ≈ 34. Every policy has negative mean utility above C_ver ≈ 25.5 (always_verify) / 18 (gate_test), i.e. on this 7B run giving up beats all of them in the slow-oracle regime; prior 0.26 is too low for verification at C_ver=90 to pay off. Give-up-always is not among the paper's baselines.

**2026-12-02: Held-out split in heuristics.py**
- `paper_split(ids, train_frac=0.75, seed=42)` reproduces the paper's `split_one_generator` (`scripts/synthesis_train_test_split.py`): sort problem ids, `random.Random(42).shuffle`, first round(0.75·N) are train. `repro/tests/test_split.py` checks identical splits vs the paper function for N=20 and N=207.
- `heuristics.json` now has `cohorts.all` (every problem, same numbers as before) and `cohorts.heldout` (policies evaluated on the 25% test ids; prior and γ fit on the train ids, as the paper fits likelihoods on train). Also stores `split.train_ids` / `split.test_ids`.
- Check: on S2 `cohorts.all` is identical to H1; held-out ids are 2786, 2883, 3141, 3195, 3699.
- Remaining gap to Table 7: the paper also intersects with problems that have Self-Refine and Reflexion runs (STAT_ANCHOR). With the full 207-problem calibration that intersection should be the whole set, so our held-out cohort should be the same problems, but this depends on the teammates' runs.

**2026-12-02 19:30: Shared pipeline, Modal job, wandb**
- Pipeline steps moved from the sbatch file into `repro/run/lcb_pipeline.sh` (same steps; adds `GPU_UTIL` and wandb run id). `repro/slurm/lcb_baseline.sbatch` now only sets up the cluster env and calls it. Queued F1 (2060084) keeps the script it was submitted with; it calls the current `generate.py` on disk, which behaves the same without `WANDB_PROJECT`.
- Modal: `repro/modal/lcb_baseline.py`. Same model and snapshot as FarmShare (`Qwen/Qwen2.5-Coder-32B-Instruct` @ `381fc969`, bf16), LCB @ `0fe84c39`, vllm 0.34.0. One A100-80GB, TP=1, `GPU_UTIL=0.95`, 8 CPUs, 16 workers, 2 h limit, no retries. Volumes `fr-hf-cache`, `fr-results`. Not launched yet: my `modal run` calls were killed during the image build; to be started from the user's terminal.
- wandb (optional; on only when `WANDB_PROJECT` is set): `generate.py` logs running fraction of Y=1 / syntax pass / public-test pass / truncated outputs, failed requests, gen time and tokens per candidate. `repro/run/wandb_summary.py` adds prior, γ, and Δ with CIs for every policy (both harnesses, both cohorts, both cost regimes), the paper's Table 7 targets, and the two plots. Tested offline locally on 1 problem + S2 heuristics. Installed wandb 0.31.3 in local `.venv` and the cluster env. Modal picks it up only if a Modal secret named `wandb` exists.
- Paper text (§5.2) says the LCB verifier is "a full hidden test suite" and the test critic runs "LiveCodeBench public examples"; it does not describe the import header. The released code caps hidden tests at 12 and grades with the bare `import sys, json` driver. Which harness produced Table 5–7 is unknown; the F1/Modal runs grade with both, and whichever reproduces prior 0.484 [0.44, 0.53] is the likely one.

**2026-12-02 20:30: F1, baseline results (Modal, Qwen-32B bf16, 207 problems)**
- Run folder: `repro/experiments/2026-12-02_F1_lcb_medium_32b_modal/` (full numbers in its `results.md`). Status pilot.
- 621/621 candidates, 0 failed requests, 0 truncated; regrade without GPU load: 0 differences.
- Prior 0.238 (147/621 correct, hidden-only label), γ_test 0.534. Paper: 0.484 [0.44, 0.53], 0.766. **Not reproduced.** Neither harness explains it: the paper's unmodified runner gives 144/621 (the 32B writes its own imports, so D3 hardly matters here). Strict label: 144/621, prior 0.233.
- Held-out (52) fast-oracle Δ vs always-verify, hidden-only: best_of_3_repo −23.8 [−33.5, −14.2], gate_syn −1.0, gate_test −6.8 [−13.6, +0.1]; Table 7: −21.9, −1.0, −4.3. All within our CIs, but these deltas depend little on the prior (best-of-3 ≈ −2·C_gen, gate_syn = −C_syn).
- Slow oracle, held-out: gate_test_repo Δ +19.3 [+8.5, +30.1]; public-test gating wins when verification is expensive, as in S2.
- Post-release subset (45 problems after 2024-11-12; `heuristics_post_release_*.json`, computed locally after download): prior 0.080 (10/135) vs 0.283 (137/486) on the 162 earlier problems.
- Next: find the prior gap. Candidates: how Table 5's prior is computed (per candidate vs per problem, which problems), the hidden-test cap, the chat template / system prompt applied by vLLM, the paper's serving setup. (Resolved in the next entry: none of these; the OS limit on argument size in the test runner.)

**2026-12-02 20:40: F1, prior gap explained (E0 replication); grader depends on the OS**
- Cause: the paper's `run_solution_functional` calls `subprocess.run([python, script, json.dumps(args)])`. Linux caps one argv string at 128 KB (`MAX_ARG_STRLEN`), macOS caps argv + env at ~1 MB (`kern.argmax`). Larger tests raise `OSError`, which `check_tests` counts as a failure. On LCB-medium, 316 of 2484 functional hidden tests are over 128 KB, spread over 100/207 problems; none of those 100 had a correct candidate under Linux grading. 49 problems have a test over 1 MB.
- Same 621 saved responses, regraded (no new generation):

  | Grading | Correct | Prior, all 207 | Prior, 155 train | γ_test, train | Held-out Δ: BoN / gate_syn / gate_test (fast oracle) |
  |---|---|---|---|---|---|
  | Linux argv (Modal; the F1 records) | 147 | 0.238 | 0.263 | 0.569 | −23.8 / −1.0 / −6.8 |
  | macOS argv (local, 6 workers) | 223 | 0.360 | 0.373 | 0.676 | −18.1 / −1.0 / −4.9 |
  | arguments via file (`repro/analysis/grade_no_arg_limit.py`) | 303 | 0.488 | **0.4839** (225/465) | 0.826 | −20.0 / −1.0 / −4.9 |
  | Paper (Tables 5–7; `versions.json` v2) | | 0.484 [0.44, 0.53] | 0.4839 | 0.766 | −21.9 / −1.0 / −4.3 |

- Each step only flips 0 → 1 (Linux → macOS 76, macOS → file 80, none back); public-test results never change, because public tests are small. γ_syn is −0.000 as in the paper.
- So the paper's numbers were graded without the argv limit. Supporting evidence in the paper repo: `analysis/diversity/action_traces/colleague_diag.json` lists an earlier calibration of this cell, "cal v0 (May-17, prior 0.25)", 0.248, close to our Linux 0.238. The paper uses "cal v2" (0.484). Their raw records are in a private wandb project, so we cannot diff per candidate.
- `grade_no_arg_limit.py` (removed at 20:50; replaced by `repro/lcb/grader.py`, same runner) was diagnostic: it monkeypatches only `run_solution_functional` to read args from a temp JSON file; driver, prelude, 12-test cap, 5 s timeout and `score()` are unchanged. Strict label with it: train prior 0.482, held-out gate_test −1.1.
- γ_test is still above the paper's (0.826 vs 0.766). Not investigated; it depends on p0 (public pass given wrong), which is sensitive to the few problems near the timeout.
- Flagged in F1 `results.md` (warning at the top) and `config.json` (`known_issues`). Fix: D5, adopted at 20:50 (`repro/lcb/grader.py`, used by generation, regrades and the recovery adapter). R0–R2 and the post-release prior (0.080) were graded via argv before D5 and can carry the same bias (only on problems with tests over the limit); not rechecked yet.
- F1 stays pilot until it is regraded with the shared grader (`critic_results.d5.jsonl`, regrade started 20:43; renamed to `critic_results.jsonl` afterwards, see below) and audited.

**2026-12-02 21:15: F1, regraded with the shared grader (D5); γ_test discrepancy with the paper; CIs for calibration**
- Regrade of the 621 saved responses with `repro/lcb/grader.py`, macOS, 6 workers, with and without the import header (no new generation). Matches the 20:40 diagnostic regrade with 0 differences in every scored field. Generation fields (tokens, finish_reason, seed) carried over for 621/621; all records have `grader: lcb_args_file_v1`.
- F1 folder: the shared-grader files now have the default names (`critic_results.jsonl`, `heuristics*.json`, plots). The original Linux-graded files are kept as `*.argv_linux.*`. `critic_results.d5.jsonl` from the line above is now `critic_results.jsonl`.
- `heuristics.py` now also writes `calibration_ci95`: 95% percentile bootstrap CIs (problems resampled, B = 1000, seed 42) for prior, P(pass | Y) and γ of each critic. New test in `test_heuristics.py`.
- Results, held-out protocol (calibration on the 155 train problems, Δ on the 52 held-out), hidden-only label:

  | | Ours | 95% CI | Paper |
  |---|---|---|---|
  | Prior | 0.4839 (225/465) | [0.413, 0.552] | 0.4839 |
  | p1 = P(public pass \| correct) | 0.991 (224/225) | [0.980, 0.996] | 0.956 (216/225) |
  | p0 = P(public pass \| wrong) | 0.165 (39/240) | [0.100, 0.229] | 0.190 (45/240) |
  | γ_test | 0.826 | [0.764, 0.891] | 0.766 |
  | Δ best_of_3_repo / gate_syn / gate_test (fast) | −20.0 / −1.0 / −4.9 | [−31.5, −8.5] / – / [−14.4, +4.5] | −21.9 / −1.0 / −4.3 |

  Paper counts recovered from its Beta(1,1) estimates in `versions.json` (v2): 226/467, 217/227, 46/242.
- **Discrepancy with the paper: p1.** The paper has 9 of 225 correct candidates failing a public test; we have 1 (problem 3793, 3/4 public tests). The paper's p1 is outside our CI, so this is a real difference, not noise. γ_test and p0 are inside our CIs, so the γ_test gap itself is not significant. Correction to the 20:40 entry: the gap comes from p1, not p0.
  - Ruled out: the import header (no-header grading gives p1 0.991, γ_test 0.816) and grading load (0 differences between graders run under GPU load and without).
  - Not checkable: their per-candidate records are in a private wandb project. Candidates: public-test timeouts in their grading, a different LiveCodeBench snapshot (ours pinned at `0fe84c39`, theirs unrecorded), sampling (their generations are not ours).
  - Impact: small. γ_test enters only the public-test gate's behaviour, whose Δ matches Table 7 (−4.9 [−14.4, +4.5] vs −4.3). It would matter for the paper's Bayesian controllers, which use p1 and p0 directly; E2 should use our fitted values and state this difference.
- Other numbers with the shared grader: without the import header, held-out best_of_3_repo −21.9 [−33.5, −10.4], equal to Table 7, and prior 0.4775. With the header it is −20.0; both CIs contain −21.9, so this does not tell us which runner the paper used. Strict label: train prior 0.482, held-out gate_test −1.1 [−7.7, +6.4]. Slow oracle, held-out: gate_test_repo +21.2 [+10.3, +32.0].
- Post-release (45 problems after 2024-11-12): prior 0.117 [0.051, 0.204] (15/135; 0.080 under argv grading); the 162 earlier problems 0.592 (288/486). The contamination gap is larger than it looked before D5.
- E0 status: prior, γ_syn, γ_test and all three comparable Table 7 deltas match within our CIs; p1 differs (logged above, cause unknown). F1 stays pilot until someone signs off the numbers (`BEST_PRACTICES.md` section 5).

**2026-12-02 21:30: F1, wandb summary replaced with the shared-grader numbers**
- New CPU-only Modal function `repro/modal/lcb_baseline.py::summary` re-attaches local results (the `repro/` mount) to an existing wandb run. `repro/run/wandb_summary.py` now also logs the grader, calibration CIs, p1/p0, the strict and post-release files, and the paper's calibration targets (`paper_calibration/*`).
- Ran it on run `qwen25_32b-n207-20261203-035846` (Modal app `ap-IPAYYHq4per5W4pXBIUQ9t`, ~25 s): summary keys overwritten with the values in F1's `heuristics*.json`, new plots logged, `note` field explains the change. The live generation charts (`frac_Y` 0.242 etc.) are from generation-time argv grading and cannot be rewritten; use the summary.

---

## Thread 4: Recovery pipeline on LCB (adapter to Tara's `src/`)

**2026-12-02: What Tara's commit `a67f4d4` contains**
- `src/` + `tests/`: a synthetic POMDP simulator (results in `results/audited_simulation/`, simulation only) and a real pipeline: OpenAI-compatible Qwen client, restricted Docker runner, generate → public tests → repair (≤3) collection with checkpoint probes, offline grading (public AND hidden), a fitter for four rates (initial correctness, repair success, keeping correct code correct, public-test false pass), and fixed-retry / one-step VoI / POMDP controllers (test, debug, rollback, ask, submit). Built for MBPP / HumanEval; no real Qwen results.
- Her four rates are the paper's quantities: prior, public-test critic likelihoods, and the refinement transition matrix (p01 = repair success, p10 = 1 − preserve). See `PROJECT_PLAN.md`.
- Her tests: 136 run, 10 Docker tests skipped (opt-in), all pass locally.

**2026-12-02: Adapter, `repro/adapters/` (no edits to `src/`)**
- `lcb_tasks.py`: writes her three task files for all 207 LCB-medium problems: `prompt` = paper's `build_prompt`, `entry_point` = starter method, split = `paper_split` (155 train / 52 eval, same held-out cohort as the heuristics), hidden = first 12 private tests. Tests are stored as `lcb_test('<qid>', 'public'|'private', i)` reference lines resolved from the pinned LCB snapshot, because raw hidden tests total ~100 MB (86 problems > 1 MB) and exceed her Docker runner's 4 MB job limit. The split manifest stores a fingerprint of the resolved tests; runs refuse a mismatch. Output: `repro/experiments/2026-12-02_R0_recovery_lcb_smoke_7b/tasks/`.
- `sandboxes.py`: two runners with her `run(code, tests)` / `preflight()` interface. `--backend harness` (default) runs the paper's `run_solution_functional` per test (5 s), with the D3 import header unless `--harness repo`. `--backend docker` runs each test as an assert script in her container (JSON round-trip comparison, same as the paper's driver). Docker cannot run inside Modal. Both return repair feedback: the first failing public test's input, expected output, and returned value or error. Hidden tests return counts only.
- `agent.py`: her `QwenAgent` with the paper's prompt as a single user message for first generations, a repair prompt in the layout of the paper's Reflexion prompt (`iter/refine.py`) with the runner's feedback, and the paper's `extract_code`. Default decoding T=0.7, 4000 tokens (paper); hers was 0.2 / 1024. Response ids get a local unique suffix (provider id kept as `provider_response_id`) because Ollama reuses 3-digit ids, which her fitter rejects as duplicated calls.
- `run.py`: `prepare`, `collect`, `fit`, `evaluate`, `parity`. Calls her `collect_study`, `grade_study`, `run_trajectory`, `grade_submission` and `fit_real_model.py` directly. Changes vs her CLI: one collection directory per training task, run in parallel, so a failed request loses one task, not the study (her fitter refuses a collection with any failed task); rerunning `collect` redoes only ungraded tasks and moves failed attempts to `failed/`. `evaluate` runs tasks in parallel and keeps her manifest format, so `src/summarize_real.py` works unchanged.
- Checks:
  - Her validators accept the task files (`load_public_tasks`, `validate_split_manifest`, `validate_dataset_files`, `load_hidden_tests`).
  - `parity` on S2: the harness runner reproduces the baseline's `L2_public_tests` and `Y` on 60/60 records.
  - Docker assert scripts agree with `run_solution_functional` on 3 S2 problems × (public + 4 hidden tests) (run as plain subprocesses; Docker daemon was not running, so the live Docker path is untested).
  - `repro/tests/test_lcb_adapter.py`: 5 tests; `pytest repro/tests`: 38 pass. Her suite still passes.

**2026-12-02: Run R0, local smoke, Qwen-7B (Ollama Q4_K_M), harness runner**
- `collect --limit 5 --workers 2` (5 train tasks: 2728, 2754, 2755, 2779, 2786; 1 checkpoint probe × 2 continuations per task), `fit --min-training-tasks 5 --min-support 1 --min-row-tasks 1` (thresholds lowered for the smoke only), `evaluate --limit 3 --fitted-model` (eval tasks 2730, 2792, 2802; fixed_retry, one_step_voi, pomdp), `src/summarize_real.py`. Output: `repro/experiments/2026-12-02_R0_recovery_lcb_smoke_7b/smoke_ollama/`.
- Collection: 5/5 graded, 0 errors, ~3 min. 2754 failed all 3 repairs; 2779 passed public tests but failed hidden (a false pass).
- Fitted (smoothed): initial_correct 0.57, repair_success 0.11, preserve_correct 0.88, false_pass 0.25. Counts are tiny (repair_success 0/7 from 2 tasks); pipeline check only.
- Evaluation: 2792 and 2802 solved by all three policies on the first try (test, submit); 2730 not solved by any (3 repairs each; VoI and POMDP skip the final re-test).
- Not comparable to anything: 7B, 4-bit, 8 problems.

**2026-12-02: Modal job, `repro/modal/recovery.py` (not launched)**
- Same image, volumes, model snapshot and vLLM flags as `lcb_baseline.py`, plus `src/`. One A100-80GB, 16 CPUs, 16 workers, 8 h limit. Stages: collect (prepare if missing, collect, one retry pass, grade) → fit (her default support thresholds) → evaluate (+ `summarize_real.py`). Needs LCB on `fr-hf-cache` (written by `lcb_baseline.py::download`; not on the volume at 19:50).

**2026-12-02 19:55: Dataset choice in the adapter (LCB, MBPP, fixtures)**
- `run prepare --dataset lcb|mbpp|fixtures`. `mbpp` calls Tara's `scripts/prepare_mbpp.py --download` (pinned sanitized MBPP, 20 train / 20 eval, first assert visible, the rest withheld); `fixtures` copies her 5 smoke tasks. HumanEval needs researcher-written visible tests, so it stays with her `scripts/prepare_humaneval.py`; its output directory works as `--tasks-dir`. Later steps detect the dataset from the split manifest (LCB manifests carry `lcb_tests_sha256`).
- Her datasets use her prompts (`LocalQwenAgent`, her `QwenAgent` plus the response-id fix) and her default decoding (T=0.2, 1024 tokens); LCB keeps the paper's prompts and T=0.7 / 4000. `--temperature` / `--max-tokens` override either.
- Runner for her datasets: `--backend docker` = her `DockerSandbox` unchanged; `--backend harness` = `AssertSubprocessSandbox`, her in-container runner script run as a plain subprocess (10 s). Same result format and feedback (her traceback names `tests.py` line N, not the source line, in both); none of Docker's isolation or memory/CPU/process limits.
- Per-task collection directories now use a filesystem-safe name (`smoke/0` → `smoke_0`).
- `repro/modal/recovery.py` takes `--dataset` (default `lcb`); output defaults to `/results/recovery_<dataset>_32b`. Image now includes `scripts/` and `data/fixtures/`.
- Checks: LCB `prepare` output is byte-identical to the earlier one. Ollama 7B smoke (collect `--limit 5`, evaluate `--limit 3 --allow-assumed-priors`): fixtures 2/2 train graded, 3/3 eval solved by all three policies; MBPP 5/5 train graded, 3/3 eval solved; `summarize_real.py` runs on the MBPP output. Outputs in `repro/experiments/2026-12-02_R1_recovery_datasets_smoke_7b/`. New test for the subprocess runner (pass, wrong answer, timeout, process exit); `pytest repro/tests` 39 pass; her suite still passes.

**2026-12-02 20:05: Strict correctness label for the baseline (D4 follow-up)**
- Decision: report both labels; primary for our results is strict (Y = public AND hidden tests, as in Tara's pipeline); hidden-only (paper) is kept for the Table 7 comparison.
- `repro/baselines/heuristics.py --label strict|hidden` (default `hidden`, output unchanged: S2 `cohorts.all` identical to H1). Strict sets Y = Y ∧ L2_public_tests and keeps `Y_hidden`; the JSON records `label`. `repro/run/lcb_pipeline.sh` now also writes `heuristics_strict.json`. Jobs already submitted (Modal baseline started 19:41, F1) use the old script; rerun heuristics on their records afterwards.
- S2, strict vs hidden: prior 0.210 vs 0.258; γ_test +0.689 vs +0.509 (by construction, P(public pass | Y=1) = 1 under strict); fast oracle always_verify 15.0 vs 20.0.

**2026-12-02 20:10: Post-release problem set for recovery experiments (contamination)**
- Decision: recovery experiments (E1–E5) use only LeetCode problems dated after Qwen2.5-Coder-32B's release (contest_date > 2024-11-12), all difficulties: 103 problems (28 easy, 45 medium, 30 hard), `paper_split` 77 train / 26 held-out. E0 stays on the 207 LCB-medium problems for Table 7, plus a report on its 45 post-release problems. AtCoder post-release problems (163) are excluded: stdin tests, which the adapter does not support.
- Adapter: `prepare --dataset lcb_post` (new default; `lcb` = the 207). The split manifest records `lcb_selection`, so later steps reload the same tests. Output: `repro/experiments/2026-12-02_R2_recovery_lcb_post_smoke_7b/tasks/`. `repro/modal/recovery.py` defaults to `lcb_post` (output `/results/recovery_lcb_post_32b`).
- Baseline: `repro/lcb/generate.py --released-after DATE`; `heuristics.py --released-after DATE` (reads dates from the LCB cache; exits cleanly if no problems remain). `lcb_pipeline.sh` takes `DIFFICULTY` (default medium) and `RELEASED_AFTER` (default none) for generation and both regrades, and also writes `heuristics_post_release_{hidden,strict}.json`. `lcb_baseline.py::run --n 103 --difficulty all --released-after 2024-11-12 --out /results/lcb_post_32b_modal` gives the baseline on the same 26 held-out problems (same ids, same split seed) for E2, provided all 103 problems get records.
- Run folder: R2 (`repro/experiments/2026-12-02_R2_recovery_lcb_post_smoke_7b/`).
- Checks: `pytest repro/tests` 40 pass (new: post-release selection, 103 tasks, 77 / 26, all dates after the cutoff). Default 207 selection unchanged (S2's 20 ids reproduced). `heuristics.py --released-after` on S2: 4 post-release problems, runs. Ollama 7B smoke on `lcb_post` (collect `--limit 4`: 4/4 graded, 0 errors; evaluate `--limit 2`, fixed_retry and pomdp, assumed priors: 3613 and 3616 unsolved by both after 3 repairs; `summarize_real.py` runs, benchmark `livecodebench_leetcode_all_v1-v6_after_2024-11-12`). Output: `repro/experiments/2026-12-02_R2_recovery_lcb_post_smoke_7b/smoke_ollama/`.

**2026-12-02 20:35: Integration decision record; cost reconciliation; ASK planned (no runs)**
- New `repro/INTEGRATION.md`: every choice made when combining the baseline and Tara's pipeline (I1–I16), with reason, where it is implemented, and status (adopted / proposed / planned). Linked from both READMEs, `AGENTS.md`, `BEST_PRACTICES.md`, `PROJECT_PLAN.md`, and Global decisions above.
- Costs: Tara's "testing is cheap, human help is expensive" agrees with the paper's "critics are cheap, the oracle is expensive" on testing. Her terminal value 20·P − 10 is the paper's verify value R·P − C_ver with C_ver/R = 0.5, i.e. an intermediate-oracle regime (C_ver = 50 on the paper's scale; submit threshold P > 0.5 vs 0.05 fast, 0.9 slow). Differences: her repairs are relatively cheaper (4.5 vs 10 scaled), she has no give-up, and the paper has no ask. Proposed (needs Tara): paper vectors for every method in the joint table, a give-up action, rollback near zero and swept, her vector as the C_ver = 50 sweep point (I12–I15).
- ASK: her ask returns a simulated hint that raises the next repair's success (0.40 → about 0.54 by default); it does not reveal correctness. At C_ver = 5 asking (6.5 scaled) costs more than verifying; at C_ver = 90 it is cheap relative to verifying. Team decision: ASK is in scope, done later as E6 with C_human swept against C_ver on problems with real hints. Off in E0–E5 (`allow_human=False` in the adapter; LCB has no hints).

**2026-12-02 20:45: Flag for recovery runs: the grader depends on the OS (no runs)**
- `LCBHarnessSandbox` (`repro/adapters/sandboxes.py`) grades with the paper's `run_solution_functional`, which passes test arguments via argv. Tests over 128 KB (Linux, e.g. Modal) or ~1 MB (macOS) fail regardless of the code. Found on F1 (thread 3, 20:40): it halves the prior on Linux.
- So R runs graded on a Mac and on Modal are not comparable, and correct repairs can be scored as failed on big-input problems. R0–R2 not rechecked. Fix proposed as D5 (Deviations); the adapter should switch together with the baseline so both use one grader.

**2026-12-02 21:35: Cost decision for E1/E2; Modal recovery job fix (no runs)**
- Decided (Iris; Tara to review): one currency, the paper's units (R = 100), three cost columns for every method: paper fast (C_ver 5), paper slow (C_ver 90), and Tara's own vector ×5 (R 100, C_ver 50, test 2, model call 4.5, rollback 2.75, no give-up). Full table and rules in `INTEGRATION.md` section 3, "Decision"; rows I12–I15 updated.
- Why scaling works: her planner maximizes −(costs) + (20·P − 10); multiplying all costs and the reward by 5 changes no decision, so her setting is exactly the C_ver = 50 point on the paper's axis and her utilities convert ×5.
- Rules: any model call after the first costs the column's C_gen (the paper's regenerate and her repair are both one call); each controller plans with the column it is scored in; give-up allowed in the paper columns (needed at C_ver 90 with post-release prior 0.12), off in hers; rollback 0 in the paper columns.
- Not implemented. Needs a small change in `src/real_policies.py` (`reward`, `verify_cost`, `allow_give_up` in `Priors`, defaults keep her behaviour) as a pull request for Tara, and `--costs fast|slow|tara` in the adapter. E1 collection and fit do not depend on costs and can run first.
- `repro/modal/recovery.py`: `ROOT = Path(__file__).resolve().parents[2]` would raise IndexError inside the Modal container (file at `/root/recovery.py`), the same bug that killed the first baseline runs. Changed to `.parent.parent.parent`, as in `lcb_baseline.py`. The job has still never run on Modal.

**2026-12-02 21:50: Cost columns in the adapter; patch for Tara's controller drafted (no runs)**
- `repro/adapters/run.py evaluate --costs fast|slow|tara` (default `tara`): fills the cost fields of `Priors` for the column and writes `utility.json` per episode: 100·[submitted and correct] − C_ver·[submitted] − column price of each completed action (first generation free; correct = Tara's final label, public AND hidden). The manifest records the column. `tara` runs her controller with her unscaled defaults (same decisions, see 21:35) and scores ×5.
- `fast`/`slow` need fields her code does not have yet. Drafted `repro/patches/0001-cost-vector-and-give-up.patch` for `src/real_policies.py` and `src/run_real.py` (reward, verify_cost, allow_give_up; give-up as a terminal choice; `gave_up` in the trace). **Not applied; Tara to review.** Without it the adapter exits with a message for those columns.
- `repro/tests/test_cost_patch.py` (5 tests, pass): patch applies to a copy of current `src/`; with defaults, all three controllers make the same choice as her current code on a grid of 5 priors × all episode states; all costs and the reward ×5 change no choice; give-up is chosen in the slow column (fixed_retry out of repairs, POMDP at the end with low belief); utility arithmetic for each column; unpatched `src/` refuses the paper columns.
- `repro/modal/recovery.py`: `--stage` takes a comma list (e.g. `collect,fit`); the image no longer uploads `repro/experiments/` (a file another run was writing there aborted the first launch).

**2026-12-02 21:55: R3, E1 smoke on Modal (collect + fit)**
- Run folder: `repro/experiments/2026-12-02_R3_recovery_lcb_post_smoke_32b/`. Qwen-32B bf16 on 1x A100-80GB (Modal app `ap-aFDFX46E0vuOZ6AwRVFh4D`, 13 min including image build), first 20 of the 77 post-release training problems, collect + fit, no evaluation. Two launch attempts failed before any GPU started (file changed during upload; Modal image build shut down externally).
- Pipeline works on Modal: vLLM up after 170 s, 20/20 tasks collected and graded with 0 errors, fit `minimum_support_met`.
- Fitted rates (strict label, Beta(1,1)): initial_correct 0.318 (6/20), **repair_success 0.050 (2/58)**, preserve_correct 0.714 (9/12), false_pass 0.161 (8/54). No CIs (20 problems, correlated observations); a pipeline check, not a result.
- Checked that the low repair rate is not a pipeline bug: repairs are non-empty model output (29/30 stop, 1 length), the prompt contains the problem and the failing test. 3 of 12 failing problems reach a full public pass after one repair but only 2 repairs in 58 are correct on hidden tests; 10/30 repairs return the code unchanged.
- If repair success stays this low on the full 77, debugging rarely pays in any cost column and E1 is mostly about when to test, submit or give up. E3 (repair success by attempt) asks the same question.

**2026-12-03 16:30: Why repair and ask barely help: offline checks on Q2/Q4 and F1 (no runs)**
- Recomputed Q2 and Q4 from `eval/trajectories.jsonl`: success counts, ask counts and unchanged-code counts match both `results.md` files; paired differences vs `none` agree within 0.4 points on the CI ends (different bootstrap code). All 1,664 rows use the shared grader.
- Closeness does not help: over all 8 conditions, repair success is 5.6% for attempts passing under half the hidden tests and 5.4% for 50–90% (1.2% for 0%).
- Regenerating is worse than repairing on the same problems: a fresh F1 sample (strict label) is correct 1.9% [0.0, 4.6] of the time on the 39 pool problems (pool-weighted, bootstrap over problems), and only 3 of 39 have any correct sample out of 3. Repair without help is 4.8% [1.4, 9.4].
- Reading: on these problems the 32B mostly lacks the algorithm, and neither a failing test nor answers about requirements supply it. Untested levers: reasoning before code (every repair prompt so far says "output ONLY code"), the history of earlier attempts, a user who gives a diagnosis rather than a test (Olausson et al.), and problems where information is actually missing (Q3's sets).
- Consequence for E1/E7: with repair at ~5% and ask at ~0 extra, every sensible controller ends up near "test, submit or give up", and POMDP vs PPO would compare policies that barely differ. The setting has to be chosen before any controller results are seen, and the intact-LCB result reported too.

**2026-12-03 16:35: EvalPlus datasets in the adapter (no GPU)**
- Why: course staff suggested a benchmark with hidden tests, split into visible and hidden, using the model's own failed first attempts. We already do this on LCB, but there the 32B mostly cannot solve the problems (thread 4, 16:30), so repair has nothing to work with. HumanEval-style problems are within its reach (87% pass@1 on HumanEval in Q3), so failures there are more likely near misses.
- `repro/adapters/evalplus_tasks.py`, `prepare --dataset humanevalplus|mbppplus`: Tara's assert-style task files. HumanEval+: visible = the first 3 EvalPlus inputs (the original HumanEval inputs) as asserts with EvalPlus's expected outputs; hidden = the full EvalPlus suite. MBPP+: visible = the original 3 MBPP asserts; hidden = the full suite. Expected outputs are precomputed in the EvalPlus files (HF `evalplus/humanevalplus@d32357cf`, `evalplus/mbppplus@b2d74c91`, Apache-2.0), so building tasks runs no reference code. Split: `paper_split` (seed 42, 75/25).
- Validation: each reference solution graded once with Tara's runner (10 s) on visible + hidden; dropped if it fails or needs more than 2.5 s. HumanEval+ 156/164 kept (117 train / 39 eval; 157, 118 / 39 after the 12-04 split fix in thread 7): 7 suites compute outputs with an embedded reference or custom check, 1 slow reference. MBPP+ 370/378 kept (278 / 92): 6 slow or failing references (Mbpp/590 fails its own original asserts, Mbpp/599 times out), 1 entry-point mismatch. All listed in the manifest's `dropped`.
- Feedback fix: Tara's runner reports a failing assert only as `tests.py, line 3 ... AssertionError`, with no input or values. Each visible `assert X == Y` now carries the message "X returned <actual>, expected Y" (`with_message`), which gives the repair prompt what the LCB feedback gives. Her MBPP subset still has the bare form.
- Local smoke, 7B Ollama, 2 HumanEval+ train tasks: collected and graded with 0 errors; feedback reads e.g. "make_palindrome('xyz') returned 'xyzzy', expected 'xyzyx'". `pytest repro/tests`: 90 pass.
- Before a Modal run: the image sets `HF_HUB_OFFLINE=1`, so the EvalPlus files must be cached on `fr-hf-cache` or the task files built locally and uploaded. Contamination: HumanEval and MBPP (2021) predate Qwen2.5-Coder; report LCB-post as the clean setting and EvalPlus as the one where repair has room. Decoding for assert datasets is Tara's (T 0.2, 1024 tokens), not the paper's.

**2026-12-04 15:15: RESAMPLE action as a wrapper (E4 code; no runs)**
- What it is: RESAMPLE throws the current code away and asks for a fresh solution from the problem statement alone (`generate_solution` with a new seed), with no failed code or feedback in the prompt. DEBUG edits the current code using its test feedback.
- Code: `repro/adapters/resample.py`; `src/` unchanged. `ResampleController` subclasses Tara's `Controller` and adds `resample` to the planner's actions; `run_trajectory` is her loop plus a resample branch. Her five policies still run through her code. `evaluate --policies` takes six more: `fixed_resample`, `restart_cutoff1`, `restart_cutoff2`, `restart_luby` (repair runs 1, 1, 2, 1, 1, 2, 4, ... between resamples; Luby, Sinclair & Zuckerman 1993), `one_step_voi_resample`, `pomdp_resample`.
- Model, in the same form as hers: a fresh solution is correct with probability q, independently of the original and current versions, so P(original o, current good) = P(original o) * q after a resample. Default q = `initial_correct`, which is what her independence assumption implies; `--resample-success` sets a measured value and `--resample-source` records where it came from in every trace and the manifest. A resample uses the repair-call budget (`max_repairs` = model calls after the first generation), so all policies get the same number of calls; it costs one model call (`debug_cost`, `model_call` in the paper columns) unless `--resample-cost` says otherwise. A fresh solution that repeats an earlier tested version reuses that version's visible result instead of failing as a revisit.
- Checks (`repro/tests/test_resample.py`, 16 tests; full suite 129 pass): the Luby sequence; the belief update; with no resample taken the trace equals hers (`restart_cutoff2` at 2 calls vs her `fixed_retry`; `pomdp_resample` with a useless resample vs her `pomdp`); the planner resamples when q beats repair and repairs when it does not; the shared budget; `evaluate` end to end with a stub model on her fixtures (her assert runner) and on `lcb_post` (paper's harness), all policies, graded and priced.
- Found on the way, not fixed: `paper_utility` has no price for `ask`, so `evaluate` stops with an error as soon as a policy asks on tasks with hints (her fixtures, HumanEvalComm). The price of an ask in paper units is E6's open decision (C_human); it has to be set before any E6 evaluation.
- Offline evidence that restarts could matter, from saved trajectories (Q5, Q6 `multi_none`) and F1's other samples, paired bootstrap over problems: after k failed repairs on the same attempts, fresh sample vs next repair.
  - Pre-release medium, after 1 failed repair (251 attempts, 56 problems): fresh 9.8% [5.4, 14.7], next repair 5.2% [2.3, 8.9], difference +4.6 [-0.2, +10.0]. After 2 (234, 55): fresh 9.2% [4.8, 14.7], repair 1.3% [0.0, 3.0], difference +7.9 [+3.3, +13.7].
  - Post-release medium, after 1 (183, 36): both 1.1%, difference 0.0 [-2.4, +3.3]; after 2 (172, 36): +0.6 [-1.8, +3.5].
  - So on problems where failures are within reach, a fresh solution beats a third repair; repair success decays with attempts and the fresh rate does not. Where the model cannot solve the problem, neither helps. Fresh samples are graded on all tests and repairs without the hint test, which favours repair, so the gap is not a grading artifact. These are offline estimates, not a run of the policies.

**2026-12-04 15:15: E4, restart policies — open, needs an owner**
- Question: do restart policies (fixed cutoff, Luby, and the POMDP with RESAMPLE) beat repair-only policies at the same number of model calls, and does the POMDP recover the fixed-cutoff policy when public tests are perfect (`PROJECT_PLAN.md` E4)?
- Ready: the code above; `evaluate` works on every dataset the adapter prepares (`lcb_post`, `lcb`, `mbpp`, `fixtures`, `humanevalplus`, `mbppplus`, `humanevalcomm`) and any model server.
- To do, in order:
  1. Estimate q from training data only, conditioned on failure: the rate at which a fresh solution is correct given that the first one failed its public tests, on the train split of the dataset used. A2's method (the other samples of the same problem) is the template. Using `initial_correct` instead would overstate q several-fold on post-release LCB: about 26% on a first try (Q3) against 2.9% after a failure (thread 6, A2).
  2. Decide whether q should also depend on the number of failed repairs (the decay above). The planner currently assumes a constant q and a constant repair rate; E3c covers attempt-dependent repair rates.
  3. Run `evaluate` on the 26 held-out post-release problems and on a set where failures are within reach (pre-release LCB medium or `humanevalplus`), policies `fixed_retry`, `restart_cutoff1`, `restart_cutoff2`, `restart_luby`, `fixed_resample`, `pomdp`, `pomdp_resample`, same seeds, same `--max-repairs`, `--costs tara` and the paper columns.
  4. Report correctness, utility and model calls per policy with 95% CIs over problems; paired differences against `fixed_retry`.
- Prediction, from the offline numbers: little difference on post-release LCB; restarts ahead of repeated repair on pre-release or EvalPlus problems after the first failed repair.
- Sanity check for the plan's second question: set `false_pass` near 0 and check that `pomdp_resample` reproduces a fixed cutoff.

**2026-12-04 20:20: Attempt-dependent repair rates as a wrapper (E3c code; no runs, no model calls)**
- What: `repro/adapters/attempt_rates.py` (new). The planner's repair step and the runner's belief update use p_k = P(k-th repair makes the code correct | the code is wrong and k−1 repairs have failed) instead of one `repair_success`. `src/`, `costs.py`, `run.py` and `replay.py` are not edited (`resample.py` gets a two-line hook, see 20:40); the new classes subclass `costs.GiveUpController` and `costs.PaperResampleController`, so give-up, the paper cost columns, tie-breaking and RESAMPLE all still apply.
- Why: a constant rate overvalues later repairs. A4, LCB medium: 15.8% / 5.2% / 1.3% pre-release, 4.3% / 1.1% / 0.6% post-release, against a break-even of 4.5% at her costs. (A4 uses the hint pilots' label, which leaves one hidden test out; with A6's strict label the first pre-release rate is 13.9%, 44 of 316, the others unchanged. All 6 differences are problem 3395.) With the constant first-repair rate her planner tests and repairs three times; with the pre-release rates it repairs once (test `test_falling_rates_stop_the_planner_earlier_in_the_runner`).
- Relation to the 17:11 entry in thread 6 ("E3(c) should fit a two-type repair model rather than an attempt-number curve"): the wrapper takes either. `two_type_rates(share_fixable, fix_rate)` turns a two-type fit into p_k = π r (1−r)^(k−1) / (1 − π + π (1−r)^(k−1)); with 0.22 and 0.72 it gives 15.8 / 5.3 / 1.6%, against A4's 15.8 / 5.2 / 1.3%. On paths with repairs only, the two-type model is an attempt-indexed model with these rates, so the controller is the same and the choice is only about how the rates are fitted (2 parameters, or one per attempt). Which to fit is not decided here.
- Validity: the number of repairs made is observed, so adding it to the state keeps this a finite-horizon planning problem; her planner already carries `repairs_left`. The state now also carries repairs since the last fresh solution (`Calls`, an int subclass passed as her `repairs_left`), so her search, cache and action rules run unchanged.
- Assumptions (choices, not measurements; all in the module docstring):
  - k counts repair calls since the last fresh solution, including a repair that returned the same code and repairs made before a rollback.
  - RESAMPLE resets k to 1 (`resample_resets=True`); `False` makes k count every model call. Neither is measured: A4's rates are for repairs of a first attempt, not of a fresh draw taken after a failure. This needs a team decision before E4 uses it.
  - After ASK the repair rate is her hint mixture, as in her model, whatever k is.
  - `preserve_correct` does not depend on k.
- Checks: `repro/tests/test_attempt_rates.py`. With a constant tuple, every decision on the cost-patch grid equals `GiveUpController`'s and, with her priors, her `Controller`'s; planner values match to 1e-12; `run_trajectory` returns the same trace as `costs.run_trajectory`. With falling rates: a two-repair planner value matches the hand calculation and changes when the rates are swapped; the runner's belief after repair k is p_k; a planned and an actual resample reset k. More checks in the 20:40 entry.
- Limits:
  - Not wired into `run.py evaluate` or `repro/analysis/replay.py`, and nothing fits p_k from training folds yet; no results exist for it.
  - `choose` keeps the repair count on the controller while it runs, so a controller must not be shared across threads (`run.py` builds one per episode).
  - At these rates the planner still submits untested code after one repair in her column (no give-up); that is the model's behaviour, not a fault of the wrapper.
- Next: fit p_k (or the two-type parameters) on the training folds in the replay and add the attempt-rate policies as extra rows, after A6 is finished and committed.

**2026-12-04 20:40: Review of the attempt-rate wrapper and the adapter code around it; two fixes (no runs)**
- Scope: `attempt_rates.py`, `costs.py`, `resample.py`, `run.py` (evaluate), `realistic_user.py`, `ask_policies.py`, `repro/analysis/replay.py`, `repair_fixability.py`, `controller_checks.py`, `e6_cost_sweep.py` and their tests. Read in full; the points below were also checked by running code.
- Changes made:
  - `resample.run_trajectory`: after a repair the belief update is `controller.repair_update(belief, asked, history)` when the controller has that method, otherwise her `repair_belief` as before (two lines; same pattern as the `stop_value` hook). The first version of the wrapper replaced `resample.repair_belief` for the length of an episode; `run.py evaluate` runs episodes in threads, where that would have mixed up controllers. Existing controllers have no `repair_update`, so nothing else changes (`test_resample.py`, `test_costs.py`, `test_replay.py` pass unchanged).
  - `run.py evaluate`: exits at the start when `--costs fast|slow` is used on tasks with hints and ASK allowed (`planner_may_ask_unpriced`). Before, the planner priced ASK at `human_cost` 1.3 on her scale against a model call at 10, asked, and `paper_utility` then failed with "no price for actions ['ask']" after the model calls were spent (reproduced in `repro/tests/test_run_guards.py`). The existing guard covered only `--ask-user realistic` and `always_ask`.
  - `run.py evaluate`: in a paper column the closing message points to `utility.json` instead of `src/summarize_real.py`, which counts the final code of an episode that gave up as a submission.
- Added tests for the wrapper (29 in `test_attempt_rates.py`): 120 random episodes (random rates, costs, budgets, policies including RESAMPLE and ASK, agents that sometimes return good code) give the same trace as `costs.run_trajectory` with constant rates; planner values equal a second, independent implementation of the model on 150 random settings, of which 84 are sensitive to the rates and 9 to the reset flag; decisions with hints and tie-breaking match.
- Integration check, not a result: the wrapper ran through `replay.replay_episode` on all three A6 recordings (rates per round fitted on the training folds, in memory, nothing saved) without errors or new off-recording requests beyond repairs it now makes. It repairs where the pooled-rate planner does not (pre-release `fast`: 0.33 model calls per episode against 0.00). Numbers are not reported here; they need an `A` run.
- Found, not changed (owner's call; all in files of the A6 work in progress):
  - A6's `config.json` and `results.md` have status `done`, which `new_experiment --check` rejects (`running`, `smoke`, `pilot`, `final`, `invalid`, `superseded`); `pytest repro/tests` fails on it (`test_experiments.py`), 197 other tests pass.
  - `costs.GiveUpController.choose`: with no actions left, fixed policies stop by belief (`final_stop`), not by their rule. In `slow`, a fixed policy whose third repair passes its public tests with the budget spent gives up (belief 0.34 below the 0.9 needed), while the same pass one action earlier is submitted. It matches the patch, so it is a design choice, but it makes the fixed baselines depend on the budget. Affects `fixed_*` rows in `slow` slightly (A6: 15.6% give-up against 15.0% in `fast`).
  - A6 reading: "they never repair in a paper column" depends on the pooled `repair_success` (Q7 0.08, pre-release 0.07 to 0.09), which is below `fast`'s break-even of 0.10, while the first-repair rate is above it (Q7 16.2%, pre-release 13.9%, strict). The pooled rate averages rounds 1 to 3. This is the case E3c is for.
  - Replay, RESAMPLE rows: a problem has 2 other first attempts, so a third RESAMPLE returns the same code and is charged (`no_fresh_draw_left`: 14% of Q7 episodes, 22% of pre-release for `fixed_resample` and `pomdp_resample`). Counted and stated in the docstring; it biases RESAMPLE rows downward. Q7 also has 159 duplicate first-attempt codes of 705, so many fresh draws repeat the failed code; that part is real model behaviour.
  - Labels: the replay's strict regrade agrees with Q7's `regraded_rounds.json` on all 361 chain versions, and differs from `regraded_rounds_rerun_1204.json` on 3 (2849 twice, 3411), the load-dependent cases logged at 16:53. No version has conflicting labels within a recording.
  - `controller_checks.py` runs at import time and takes `src` from `sys.argv`; fine as a script, not importable.

**2026-12-04 20:50: Fixes for the problems found at 20:40 (code; rerun as A7, thread 6)**
- Fixed policies at the last action (`costs.GiveUpController.final_stop`; same change in `repro/patches/0001-cost-vector-and-give-up.patch`, regenerated, description updated): with no action left a fixed policy, including the restart schedules, keeps its gate. It submits on a public pass and gives up on a failure if give-up is allowed; untested code is submitted, as in her rule. The planners still stop on the belief. Before, a fixed policy with no action left stopped on the belief, so a pass on the last action was given up in `slow`. Tests: `test_fixed_policies_keep_their_gate_when_the_actions_run_out` in `test_costs.py` (4 policies) and `test_cost_patch.py` (the patch); the wrapper-equals-patch grid tests still pass.
- RESAMPLE beyond the recording (`repro/analysis/replay.py`): `FreshDrawLimit` switches a RESAMPLE policy to the same policy without RESAMPLE once the problem's recorded fresh draws are used. Planners switch to her planner; restart schedules to fixed retry; fixed resample stops. `max_repairs` is reduced by the draws taken, so the shared call budget still holds. Tests in `test_replay.py`.
- Attempt-indexed rates in the replay: `fit_rates` also returns `repair_by_round` (p_1..p_3, same Beta(1, 1) smoothing, repairs of wrong code only), and the replay has three more policies, `one_step_voi_by_attempt`, `pomdp_by_attempt` and `pomdp_resample_by_attempt` (`attempt_rates.py`, RESAMPLE resets the count).
- A6's status `done` is not an allowed status; A6 is now `superseded` by A7 (only `status`, `superseded_by` and a note at the top of its `results.md` changed). `pytest repro/tests` passes again.
- Not a bug, no change: A4's rates use the hint pilots' label (one hidden test held out), A6/A7 the strict label. They differ only in round 1 pre-release (15.8% against 13.9%, all on problem 3395). Both are correct for their stated label.

**2026-12-05 14:05: E1 redefined: one live protocol, all actions, every dataset, reported per dataset; what blocks it (no runs)**
- Decision (Iris; Tara and the team to confirm): E1 is no longer "her three policies on post-release LCB". It is one live run design applied to each dataset, with every action available, the same policies, budget, cost column and analysis, and rates measured on that dataset's own train split. Results are reported per dataset and never pooled (repair fixes about 5% of failures on post-release LCB and 18% on HumanEvalComm; asking adds nothing on LCB and 17 points on HumanEvalComm, so pooled rates would be wrong for both). `PROJECT_PLAN.md`: Experiments table, Next steps 2, Handoff table.
- Why: so far each action was studied on a different set, and only ask has run live.
  - Verify gates: LCB medium, 207 problems, replay (F1).
  - Repair: post-release LCB 4.8% (104 attempts, 39 problems, Q2/Q5); pre-release 15.8% (Q6); LCB v2 17.5% in 2 rounds (Q7); HumanEvalComm train 17.8% (Q9). Policies on LCB only in replay (A7).
  - Fresh attempt: replay only (A7, A8). Rollback: its rate (keeping correct code correct) never measured, her default 0.95; allowed in Q12 and Q13 and chosen 0 times in 29,738 episodes. Give-up: offline only (A15). Ask: HumanEvalComm, live (Q12, Q13), her cost column only.
- Blockers, code (all in `repro/adapters/`, `src/` unchanged):
  1. No runner has every action. Today: her runner (repair, rollback, hint ask), `resample.py` (adds fresh attempt), `realistic_user.py` (adds the realistic user), `costs.py` (adds give-up, paper columns). `run.py evaluate` exits on "realistic user + resample policies" and on "paper column + ask". Needed: one runner with test, repair, rollback, fresh attempt, ask (realistic user) and give-up.
  2. No controller plans over every action. `ResampleController` (fresh attempt), `GiveUpController` (give-up), `AskRateController` (rates by round and since the ask, on top of give-up) are separate; the combined planner needs fresh attempt added to the round-indexed one, and the count of repairs since the last fresh attempt in its state (`attempt_rates.py` has this for the replay).
  3. The repeated-repair fix (01:50, thread 7) is only in `realistic_user.py`; her runner and `resample.py` still raise and drop the task. Q12 lost 11 to 19 of 219 tasks per run that way.
  4. `pomdp_rounds` repairs a passing first attempt once give-up is on (A15: its false-pass rate for repaired code was measured on repairs of failing code). Fix before it runs with give-up.
  5. Launcher: `recovery.py::run` (LCB: collect, fit, evaluate) and `::e6` (HumanEvalComm) take different arguments; one entry point per dataset with the same policies and flags, launched as deployed calls (`e6_spawn.py`).
  - `ask_rates.py` and `costs.py` have another session's uncommitted changes (A16); the combined runner waits for those or is coordinated with them.
- Blockers, measurements (GPU):
  6. LCB train rates do not exist for the E1 set: `collect` + `fit` on post-release LCB's 77 train problems has only run as a 20-problem smoke (R3). It also gives rollback's rate there and repair by round.
  7. HumanEvalComm: rollback's rate is her default (Q9 had no checkpoint probes); fresh attempt 4.3% and the round rates exist (Q9, Q10).
- Blockers, decisions:
  8. Cost column. Her column has ask and no give-up; the paper columns have give-up and no ask price. A15: with give-up the HumanEvalComm conclusion reverses (planners quit at the first failure and beat the ask rules). One column, with give-up either on or off, has to be chosen for every dataset, or both reported.
  9. LCB set: post-release only (26 held-out; expected result "nothing pays", A6/A7) or also a set where repair works (pre-release medium, 162 problems, contamination caveat; or Q7's 235).
  10. Ask on LCB: its tasks have no hint, so ask is not available there. Proposed: keep it unavailable and say so, since no user knows more than the statement (Q2, Q4: hints from a hidden test did not help).
  11. One human cost (proposed 1.3, her default) instead of four, to keep the run affordable.
  12. Tara: agreement to the redefinition, to a combined runner that copies her loop, and to the restored belief.
- Blockers, budget: the old Modal workspace is out of credits; a new one (`iriscai`) is connected, credit unknown, image and model weights not yet built there. Rough size: Q13 cost $12.42 for 44 minutes on four GPUs (219 tasks, 7 policies, 3 repeats, four human costs).
- Limit that the redesign does not remove: 26 and 39 held-out problems. Q13 could not separate policies within 2 utility points; expect the same on LCB.

**2026-12-05 14:36: E1 design decisions (Iris): full sets with 5-fold cross-fitting, give-up always available and priced at G = 0, 25, 50, strata fixed before the run (no runs)**
- Resolves blockers 8 and 9 of the 14:05 entry. Tara and the team still to confirm the redefinition.
- **Problems: the full sets.** LCB LeetCode v1-v6, all difficulties: 444 problems (135 easy, 207 medium, 102 hard; 103 dated after the model's release, 2024-11-12). HumanEvalComm: 157 problems, all description categories. Two datasets, two tables, separate rates; never pooled.
- **Cross-fitting, 5 folds over problems.** Each fold is run live with rates measured on the other four, so every problem is evaluated and no problem's rates come from itself. Why: a train/held-out split leaves 39 HumanEvalComm problems, which could not separate policies within 2 utility points (Q13). Cost: the collection step covers every problem and the live run is 4 to 5 times a split's.
- **Give-up is an action everywhere, worth −G; G = 0, 25, 50 live.** G = 50 (= C_ver) is her column without give-up (Q12, Q13 as run); G = 0 is the paper's convention (A15). A16 (thread 6, 14:05): asking against quitting draws even near G = 20 to 30 for a cheap human. The offline sweep is exact only for the fixed rules (the planners leave the recording between G = 30 and 40), so the planners need live G values.
- **Strata, fixed now, for reporting only:** LCB by release date (on or before / after 2024-11-12) and by difficulty; HumanEvalComm by description category (original, and each damaged kind). Any other cut is exploratory and labelled so. Small cells (e.g. 28 post-release easy problems) are reported with their intervals and not interpreted alone.
- **The planner gets one set of rates per dataset (per fold), not per stratum.** On LCB a first repair fixes about 16% of failures before the release date and 5% after (Q6, Q2), so a planner with the full-LCB rate will repair too often on post-release problems and too rarely on older ones. Main result: "planner with dataset-level rates", which is what a controller that cannot see the stratum has. "Planner told the stratum" is a follow-up, not part of E1.
- Still open from 14:05: the combined runner and planner (1 to 5), ask on LCB (10, proposed unavailable), one human cost (11, proposed 1.3), Tara's agreement (12), budget. New work this adds: fold assignment and per-fold rates in the launcher; a give-up price in the live runner; collection on HumanEvalComm with checkpoint probes (rollback's rate), since Q9's recordings have none.
- Size, to estimate before launch: 2 datasets × 5 folds × 3 values of G, 7 or more policies, 3 repeats. Q13 (219 tasks, 7 policies, 3 repeats, 4 human costs, 89 to 97% done) cost $12.42.

**2026-12-05 14:53: E1 decisions (Iris): ask available on LCB too, same action set everywhere; one human cost, 1.3 (no runs)**
- Resolves blockers 10 and 11 of the 14:05 entry; reverses the proposal in 10.
- **Ask on every dataset.** The 14:05 proposal (ask unavailable on LCB) would give the two datasets different action sets, so a difference in what the planner adds could come from the dataset or from the extra action, and it decides in advance that asking cannot help on LCB instead of letting the controller find that out. Standard practice is one action set everywhere: Machado et al. (JAIR 2018, "Revisiting the ALE") give agents all 18 Atari actions in every game, "not knowing if specific actions have any effect", instead of per-game minimal sets, to avoid game-specific knowledge; ClarifyGPT (FSE 2024) makes asking available on every problem of ordinary benchmarks (HumanEval, MBPP, CoderEval) and lets the method decide when to ask.
- **LCB user: ClarifyGPT's design.** An LLM that sees the agent's question and the ground-truth (hidden) tests and answers; not the problem's reference solution. Closest earlier measurement: Q2's `clarify` (simulated user who knows a failing hidden test), +1.0 points [−2.8, +4.9] over plain repair on post-release problems. Expected: the measured LCB ask rate is close to plain repair, so the planner mostly declines to ask at human cost 1.3; that is reported as a result (it declines help that does not help). HumanEvalComm keeps Q9's user (answers from the original description). The two users know different things; stated in the report, and the tables are per dataset anyway.
- **New work this adds:** ask probes in LCB's collection step, to measure the ask rate on each fold's training problems (Q2 covered post-release only); the LCB user in the combined runner; one question call and one user call per ask for `always_ask` and `fixed_escalation` on LCB. Include in the size estimate before launch.
- **One human cost: 1.3** (her default) instead of 0.5, 1.3, 3, 5. A5 and A11 give the threshold curve offline for other costs.

**2026-12-05 15:00: A17, E1 cost estimate from measured GPU time per call: about $130 to $430, mid $290 (no GPU)**
- Why: E1's budget had only a size, not a cost. Run folder `experiments/2026-12-05_A17_e1_cost_estimate/`. Method: requests × measured container seconds per request × $4.25 per container-hour (Q13's $12.42 bill over its four containers' logged time), per dataset, since an LCB call takes 2.3 to 4.5 s of container time and a HumanEvalComm call 0.6 to 0.9 s (vLLM logs of 9 runs, `repro/analysis/vllm_usage.py`). Live requests from Q13's episodes (recovery calls per policy after a failed first test); collection from Q9 + Q10 per failed first attempt.
- Checks: logged container time matches the recorded run times (Q13 43.8 vs 44 min, Q5 101.6 vs 101 min); the call model predicts Q13's logged requests within 1.4%.
- Estimate (low / mid / high scenarios for LCB's failure share 0.30 / 0.45 / 0.60, LCB seconds per request Q6 / R3 / Q2, rollback probes): **$134 / $286 / $432** (31 / 67 / 101 GPU-hours). LCB live is 60 to 70% of it. Running the fixed rules once instead of at each G (valid if they never give up and are seeded the same) saves about 20%: $109 / $227 / $340. No rerun margin included (plan about 1.3×).
- Largest uncertainty: LCB's seconds per request were measured at 16 workers, HumanEvalComm's at 32. A 30-minute LCB smoke with the E1 runner at the planned worker count (about $2) would narrow the range more than anything else. Planners with give-up at G = 0 or 25 make fewer calls than Q13's, so their share is an upper bound.

**2026-12-05 16:16: R4, E1 code and smoke (Iris): the pipeline runs end to end on both datasets; policies share model calls, about 4.2 distinct calls per (task, repeat) on HumanEvalComm and 2.3 on LCB; `caiiris` is out of credits (smoke, not for conclusions)**
- Run folder `experiments/2026-12-05_R4_e1_smoke_32b/`. New code, all wrappers (`src/` unchanged): `repro/adapters/tape.py`, `all_actions.py`, `e1.py`, `repro/modal/e1.py`, `repro/analysis/e1_tape_stats.py`, `repro/tests/test_e1.py`. `pytest repro/tests` 359 pass. Builds on the uncommitted `repro/adapters/ask_rates.py` of the 14:05 thread-6 work; they must be committed together.
- Design, in one place:
  - **Tape.** Every model call is stored under (task, repeat, kind, context, nth). The first episode that reaches a state makes the call; every other policy and give-up price reads it. Policies are compared on the same draws, and a run costs the distinct states visited.
  - **Phase A** (`rules`): six fixed rules (`submit_untested`, `test_only`, `fixed_retry`, `fixed_escalation`, `always_ask`, `fixed_resample`) and a probe that repairs a first attempt that passes its visible tests. Rules read no rates, so this phase is also the collection step.
  - **Fit**: per fold, rates counted on the rule-phase calls of the other four folds' problems, Beta(1,1). Refuses fewer than 30 observations per rate, unfinished training tasks, or a held-out problem among the training problems.
  - **Phase B** (`plan`): `one_step_voi`, `pomdp`, `pomdp_no_ask`, `pomdp_no_resample`, `pomdp_no_rollback`, `pomdp_constant` (her model: one repair rate, her false-pass rate everywhere), each at G = 0, 25, 50, on the same tape.
- Modelling changes beyond the 14:36 entry, all for Tara to confirm:
  1. A repair of code that passed its visible tests has its own measured rates (fixes wrong code; a wrong result still passes). Without them the POMDP at G = 0 repairs every passing first attempt, because the retest counts as new evidence (A15).
  2. A planner does not repair again code whose repair came back unchanged, until an ask adds an answer or the code changes. In the smoke a second try returned the same code in 63 of 76 cases, and before the block the POMDP spent three calls this way in 14 of 73 HumanEvalComm episodes at G = 0. Rules still retry. Repair rates are counted on first tries only, to match.
  3. If round 3 of plain repairs has under 30 observations it shares a rate with round 2; if still under, one rate for all rounds. Fixed in the code before any full run and written into each fit file.
  4. The repair-of-passing-code probe runs on one repeat on HumanEvalComm and on every repeat on LCB, where wrong code that passes is rare.
- **Smoke** (40 tasks, 2 repeats per dataset, Modal `caiiris`): rules, grading, fit and export finished with 0 task errors on both; planners finished on LCB (37 calls made, 1,650 reused) and were **killed on HumanEvalComm at 15:25 when the workspace's credits ran out** (136 episodes ungraded). Checks on every episode: same first attempt across policies, same code after the same actions, no fold leakage, budget respected, utility recomputed; no violation.
- Numbers for planning (`eval/tape_stats_*.json`, `eval/vllm_usage.json`):
  - Distinct calls per (task, repeat): HumanEvalComm 3.05 (rules) + 1.15 (planners at three G); LCB 1.84 + 0.46.
  - About half of repairs return their input unchanged: 98 of 191 (HumanEvalComm), 45 of 88 (LCB). The model's reply says no change is needed.
  - Full-run size at these counts: about 12,300 requests on HumanEvalComm (899 tasks × 3 repeats) and 3,100 on LCB (444 × 3), before the extra LCB probes. At 0.7 to 2.4 s (HumanEvalComm) and 1.4 to 3.0 s (LCB) of container time per request and $4.25 per container-hour: roughly $15 to $45, plus about 3 minutes of startup per container. This is well below A17's $134 to $432 (15:00 entry), which assumed each policy and each G makes its own calls. The smoke's tasks are the first 40, not a sample, and its seconds per request are inflated by its size.
- **Not implemented: ask on LCB (14:53 entry).** The code enables ask on HumanEvalComm only; the LCB user (an LLM that sees the question and the hidden tests) and LCB ask rates are not written. E1 as decided cannot run on LCB until they are.
- Also open: a second smoke after changes 2 to 4 (needs credits); the summary script with bootstrap intervals over problems; `repro/E1_SPEC.md`; Tara's agreement. Known limits: the round count in the rule-phase data advances on unchanged repairs; HumanEvalComm's undamaged variants have no user, so ask rules do not run on them; rates pool damaged and undamaged variants; `always_ask` submits its third repair untested (as in Q13 and her loop).

**2026-12-05 16:48: E1 decision (Iris) and code: ask on LCB with a user who knows only ungraded tests; LCB becomes two task sets, 265 problems with a user and 179 without (no runs)**
- Implements the 14:53 decision without its leak. There the LCB user sees the hidden tests, which also decide correctness, so "correct after asking" would partly mean "passes the tests it was shown" (ClarifyGPT has the same weakness; Q2 avoided it by not grading the one test it showed).
- **User.** We grade on the first 12 private tests of each problem (the baseline's Y, as in every earlier LCB run). The user knows the statement plus up to 5 private tests after those 12: never graded, never visible, input not equal to any graded or visible test's input, input plus output at most 600 characters, the shortest first. Fixed per problem at `prepare`, independent of the agent's code. Questions and answers use the same protocol as HumanEvalComm (the agent's forced-ask prompt, HumanEvalComm's evaluator prompt for the user; Q2's `clarify`, with these examples in place of its failing test). The grading label is unchanged.
- **Why two sets.** 179 of 444 problems have no such test. They are LiveCodeBench's first release: 176 of its 181 LeetCode problems (May 2023 to March 2024) ship 12 or fewer private tests, later releases 21 to 40. All are before the model's release date; all 103 post-release problems have a user.
  - `lcb_user`: 265 problems (162 pre-release, 103 post-release), ask available on every one, own folds and rates. This is E1's LCB experiment.
  - `lcb_no_user`: 179 problems, no user and no ask, own folds and rates, own tape. Built; to be run only if wanted.
  - Not pooled (Iris): with shared rates the planner's rates on the 265 would be fitted partly on older, likely easier problems, and a pooled table would dilute any ask effect by 40%. The selection rule depends on the benchmark release only, not on any outcome; it makes E1's LCB set newer than the full one and drops 88 of the baseline's 207 medium problems, to be stated.
- Code: `repro/adapters/e1.py` (`prepare --dataset lcb_user | lcb_no_user`, `user_tests`, the indexes and the rule in `folds.json`; a task set has a user when its tasks carry `human_hint`). Checks: 1,289 user tests on the real data, 0 share an input with a graded or visible test, no graded reference above index 11; `pytest repro/tests` 361 pass.
- Ask rates on LCB are fitted in the run itself, per fold, from `always_ask` and `fixed_escalation` on the other folds; nothing from Q2 or the R4 smoke is used.
- Size (estimates from R4's call counts, not measured with ask): HumanEvalComm about 12,300 requests, `lcb_user` about 2,800, `lcb_no_user` about 1,450; 4.5 to 11.5 GPU-hours for the first two, roughly $20 to $50.
- Open: no live run of the LCB user yet; workspaces `caiiris` and `kittysnowball43` have no credits; Tara's agreement; the summary script; `repro/E1_SPEC.md`.

**2026-12-05 17:32: E1 summary script, a dry run of the LCB user path, and the `iriscai` workspace set up (no GPU)**
- `repro/analysis/e1_summary.py` (+ `repro/tests/test_e1_summary.py`): per task set and per give-up price, each policy's utility, correct-and-submitted rate and action counts, and paired differences, as means over problems with 95% bootstrap intervals over problems (B = 10,000), as in Q12/Q13. Fixed before the full run and written in the module: the **primary comparison is `pomdp` minus the best rule chosen on the other folds** (for each fold, the rule with the highest mean utility on the other four folds is the comparator on that fold; choosing the best rule on the same problems would favour the rule), utility, at each G: three per task set. Every other difference (each rule, `one_step_voi`, the three ablations, `pomdp_constant`) is secondary and uncorrected. Strata: HumanEvalComm description category; LCB release and difficulty. A comparison with an ask rule covers only tasks that have a user.
- Dry run of `lcb_user` end to end (rules, fit, plan, export) on 6 real problems with the real prompts and sandbox and a canned model: the user's prompt carries its examples, the repair prompt carries the answer, and no graded test input appears in any question, answer or repair prompt. Not a live run.
- `ask_rates.py`, `costs.py`, `realistic_user.py` and `run.py`, which the E1 code builds on, are unchanged since 14:37, before every test run reported here. `pytest repro/tests` 366 pass; `new_experiment --check` passes.
- Modal workspace `iriscai`: model snapshot `381fc969` and LCB `0fe84c39` (the project's pinned revision) downloaded to `fr-hf-cache`, app `fr-e1` deployed. $0.08 used. Nothing launched.
- Still open: a live check of each task set, then the full run (Iris's go-ahead); Tara's agreement; `repro/E1_SPEC.md`.

**2026-12-05 21:10: R5, the E1 full run (HumanEvalComm and `lcb_user`); wrong code that passes the visible tests; related work**
- Run: `repro/experiments/2026-12-05_R5_e1_full_32b/`, Modal workspace `iriscai`, code `94af90d`, 17:50 to 20:48. Iris asked for the full run without a live check first. Every task of both sets, 3 repeats, G = 0, 25, 50, human cost 1.3. Status `pilot` until audited and Tara confirms the planner changes (16:16, 16:48). `lcb_no_user` not run.
- **Primary (`pomdp` minus the best rule chosen on the other folds, utility, 95% interval over problems):**
  - HumanEvalComm (157 problems): G = 0: 0.0 [0.0, 0.0] (the planner is `test_only`); **G = 25: 1.7 [0.9, 2.5]**; G = 50: 0.8 [-0.1, 1.7]. Best rule: `test_only` at 0, an ask rule at 25 and 50.
  - `lcb_user` (265 problems): 0.0 [0.0, 0.0] at every G. The planner takes no recovery action: it is `test_only` at G = 0 and 25 and `submit_untested` at G = 50. Repairs rarely work there (first plain repair 5%, repair after asking 6%), and every rule that repairs or asks scores below `test_only`.
- Secondary, HumanEvalComm, uncorrected: constant repair rates cost 3.1 [1.8, 4.5] at G = 25 and 2.0 [0.9, 3.1] at G = 50; removing ask costs 3.5 [2.1, 5.0] at G = 50; removing rollback or fresh attempts changes nothing; `one_step_voi` is 2.2 [0.6, 3.8] worse at G = 25 and equal at G = 50.
- Reading: the planner picks the right behaviour for each price and task set without being told which rule to use; it beats the best fixed rule at one of six settings and ties at the rest. Do not claim it beats fixed rules in general.
- **Wrong code that passes the visible tests** (`eval/false_pass.json`): of wrong first attempts, 0.300 [0.231, 0.370] pass the visible tests on HumanEvalComm (314 of 1,047) and 0.217 [0.165, 0.267] on `lcb_user` (109 of 503). That is 11.6% and 13.7% of all episodes. **No policy ends correct in any of them (0 of 314, 0 of 109, every rule and planner, every price).** Rules submit when the tests pass. The planners may repair passing code and never do: the probe shows such a repair fixes wrong code in under 10% of cases (8 of 93; 4 of 97) and breaks correct code in 4% and 14%. So about a quarter to a third of the errors cannot be reached by any action in E1, and the policies compete over the rest. Of what `test_only` submits, 16% is wrong on HumanEvalComm and 27% on `lcb_user`.
- A correction to what I first told Iris: testing alone does not "cap" policies without ask. `test_only` keeps correctness at 0.607 because testing never changes code; `fixed_retry` reaches 0.674 without ask. The limit is the wrong-but-passing episodes, for every policy.
- **Related work** (web search 12-05; abstracts and summaries read, not the full papers; check before citing):
  - Weak tests let wrong code pass: EvalPlus, Liu et al., NeurIPS 2023 ([arXiv 2305.01210](https://arxiv.org/abs/2305.01210)): 80 times more tests on HumanEval lower pass@k by up to 19 to 29%. On agent benchmarks: UTBoost, ACL 2025 ([arXiv 2506.09289](https://arxiv.org/abs/2506.09289)), 28.4% (SWE-bench Lite) and 15.7% (Verified) of passing patches on the affected instances are wrong; SWE-Bench+ ([arXiv 2410.06992](https://arxiv.org/abs/2410.06992)). In program repair this is the "plausible" against "correct" patch, or overfitting, problem ([survey](https://dl.acm.org/doi/10.1145/3702972)).
  - Closest to our finding: Stroebl, Kapoor and Narayanan, "Inference Scaling fLaws" ([arXiv 2411.17501](https://arxiv.org/abs/2411.17501)): with an imperfect verifier, resampling until the tests pass has an accuracy ceiling set by the false positives; weaker models have more of them; when a false positive costs more than abstaining, the best number of samples is small and can be zero. Ours is the same limit seen inside a decision problem with repair, rollback and ask, and with a planner that knows the false-pass rate.
  - Repair is weak without outside information: Olausson et al., "Is Self-Repair a Silver Bullet for Code Generation?", ICLR 2024 ([arXiv 2306.09896](https://arxiv.org/abs/2306.09896)): gains are small at equal budget and larger with human feedback. This matches plain repair 18% against repair after asking 35% on HumanEvalComm. RLEF, Gehring et al. ([arXiv 2410.02089](https://arxiv.org/abs/2410.02089)) uses the same split as E1: public tests for feedback, private tests for the outcome.
  - Getting more signal than the given tests: CodeT, Chen et al. ([arXiv 2207.10397](https://arxiv.org/abs/2207.10397)), model-written tests and agreement between samples; a 2025 study finds self-debugging with self-written tests is biased ([arXiv 2501.12793](https://arxiv.org/abs/2501.12793)). Asking: ClarifyGPT ([doi](https://dl.acm.org/doi/10.1145/3660810)) asks when sampled programs disagree on generated inputs; "Clarify When Necessary" ([arXiv 2311.09469](https://arxiv.org/abs/2311.09469)).
  - What E1 lacks, as these suggest: an action that adds evidence when the visible tests pass (write more tests, compare sampled programs, or ask before submitting). In E1 the only observation is the visible-test result, so after a pass the planner has nothing further to learn. Candidate for E8 (richer observations); not planned or run.
- Checks: every (task, repeat) has every policy and price; same first attempt under every policy; budget kept; no problem in two folds; `fit` minimum support met. `pytest` and `new_experiment --check` rerun after this entry.
- Run problems: the local driver stopped once and was reattached; 28 `lcb_user` tasks hit the 300 s request timeout at 32 parallel requests and were finished with 8 (one relaunch with `--timeout 1200` was rejected by `src/qwen_agent.py`); `fit` and `export` take 15 to 50 minutes on the volume. About 8 A100-hours by call times; bill not read.
- Open: Tara's confirmation; audit of R5; whether to run `lcb_no_user`; `repro/E1_SPEC.md`.

---

## Thread 5: POMDP controllers, simulator and fitter (Tara, `src/`)

Scope: changes to Tara's controllers, fitter, simulator and sandbox, and runs made with
her own CLI (`src/run_real.py`, `src/collect_training.py`, `src/run_experiments.py`) on
MBPP, HumanEval or the simulator. Runs of her pipeline on LCB through the adapter go in
thread 4. Run IDs `T<n>`, folders in `repro/experiments/` as for every other run.

(No entries yet. Her simulation results from commit `a67f4d4` are in `results/audited_simulation/`, described in the root `README.md`.)

---

## Thread 6: Cross-component analysis

Scope: tables and figures that combine runs from several threads (e.g. the joint table
of Papamarkou heuristics, Bayesian controllers and Tara's controllers on the same 26
held-out problems). Run IDs `A<n>`; each `config.json` lists its input run IDs.

**2026-12-03 10:07: audit of F1 (no run)**
- Recounted F1's counts, calibration (prior, p0, p1, gamma_test), fast-oracle held-out deltas and regrade differences from `critic_results.jsonl`, and checked the post-release and strict JSONs. All match `results.md`. Not checked: the paper's Table 5, 6 and 7 values, release dates of the 45 post-release problems, that the recorded commit reproduces the files. Audit row added to F1's `results.md`.

**2026-12-03 20:30: A1, the paper's greedy and 3-step DP controllers on F1**
- Why: Bayesian-controller rows for the joint table (E2). Port of `analysis/controller.py` and `lcb_compare.py` from the paper repo (`2a3de1d`) in `repro/analysis/bayes_controllers.py`; tests include equivalence with the paper's code (same utility on all 52 held-out problems, both regimes).
- Result (hidden label, fast oracle, held-out 52, delta vs always-verify): greedy -8.0 [-17.8, +1.9], DP horizon 3 -5.5 [-14.9, +3.9], horizon 1 -2.5 [-8.1, +1.5]. None resolved. Deeper planning does not help. Slow oracle: every controller gives up on everything (degenerate). Post-release held-out (11 problems): nothing solved, no information. Under the strict label one interval excludes 0 because always-verify scores lower there, not because the controller improves.
- These controllers choose among saved candidates (generate = next sample); no repair, rollback or ask. Run folder `repro/experiments/2026-12-03_A1_bayes_controllers_f1/`.

**2026-12-03 21:10: A2, fresh try vs repair after a failed try**
- On Q2's pool (39 problems, 104 failed tries), a fresh try (the problem's other two samples) is right 2.9% [0.0, 7.0] under the strict label (3.8% [0.9, 8.2] hidden-only), against 4.8% [1.4, 9.4] for repair (Q2 `none`). Not resolved. Only 3 of the 39 problems have any correct sample.
- The 1.9% in thread 4 (16:30) counts all three samples including the failed one, which pulls it down; A2 reproduces that number as `all_three_samples` and uses `other_tries` as the main one.
- Second try after a failed first try on all 207 problems: 11.0% [5.5, 17.4] hidden-only (easier problems mixed in, not comparable with the repair rate). Run folder `repro/experiments/2026-12-03_A2_fresh_vs_repair_f1/`.

**2026-12-03 21:50: A3, when would asking pay (break-even), and a recount of Q2**
- Recounted Q2 from `trajectories.jsonl`: 832 rows, success 10/208, 7/208, 12/208, 6/208 for `none`, `test_hint`, `clarify`, `clarify_hec`, intervals and differences match `results.md`.
- A3: with a correct answer worth 100, asking pays only if it raises repair success by C_human/100 in points. Upper CI ends vs `none`: test hint +1.0, clarify +5.1, clarify_hec +1.5, clarify_hec_user +1.0, okanagan +2.0. So asking could be worth at most about 5, no more than a verify. Rough bound, simulated helper only. Run folder `repro/experiments/2026-12-03_A3_ask_breakeven/`.

**2026-12-03 21:25: A4, is another attempt worth it after a failed first answer? (Q2, Q4, Q5, Q6, F1; no new model calls)**
- Setup. The controller's episode reward is R = +10 if the final code is correct, -10 if not, minus action costs: c_d = 0.9 per repair, c_t = 0.4 per test, c_a = 1.3 per ask (`src/recovery.py`, `src/real_policies.py` `Priors`; arbitrary units). Every attempt in our repair pools has failed a public test, so it is known to be wrong and stopping now is worth -10.
- One more repair. Let p_k be the chance that repair k gives correct code, among attempts whose first k-1 repairs did not pass the public tests. Repairing once more and then submitting is worth p_k(+10) + (1 - p_k)(-10) - c_d = -10 + 20 p_k - c_d, against -10 for stopping. So repair k pays off if and only if p_k > c_d / 20 = 4.5%. If each repair also has to be tested before the next decision, the bar is (c_d + c_t) / 20 = 6.5%.
- More than one repair. If p_k does not increase with k (true of every point estimate below), this is a monotone stopping problem, and the one-step rule is optimal: keep repairing while p_k > c_d / 20, stop at the first k where it is not. The value of "repair up to K times, stopping on a public pass" over stopping now is G_K = 20 S_K - c_d E[N_K] - c_a E[A], where S_K is the share correct after at most K repairs, N_K the number of repairs used, A the number of asks. Measured directly from the trajectories.
- Asking. Asking and then repairing beats repairing alone if and only if the gain in success q - p exceeds c_a / 20 = 6.5 points.
- Results, post-release LCB medium (39 problems; 95% CIs over problems, B = 1000, seed 42), `eval/retry_value.json`:
  - p_1 = 4.3% [0.9, 8.7] (`multi_none`, n = 208), 5.8% [1.5, 11.7] (`multi_reason_history`): the first repair is at break-even.
  - p_2 = 1.1% [0.0, 3.6] (`multi_none`, n = 183), below break-even; 4.0% [1.0, 8.1] (`multi_reason_history`, n = 176), CI includes break-even.
  - p_3 = 0.6% [0.0, 1.9] (n = 172) and 0.0% (n = 154), below.
  - G for one repair (`none`, Q2): +0.06 [-0.61, +0.94]. Up to 3 code-only repairs: -1.28 [-2.16, -0.05]. No repair, reasoning, history or ask policy has a gain whose CI lies above 0. Two ask policies lose with CIs below 0: `test_hint` -1.53 [-2.02, -0.89], `clarify` -1.05 [-1.82, -0.07]. Best ask gain over a plain repair: about +2 points (`test_hint_deeper`, Q4), against 6.5 needed. A3 reaches the same conclusion on its own scale (a correct answer worth 100).
  - A fresh attempt priced like a repair (rate from A2's method, other two samples): -0.32 [-0.90, +0.47], close to one repair.
- Results, pre-release LCB medium (68 problems, Q6 `multi_none`): p_1 = 15.8% [9.5, 23.7] (n = 316), p_2 = 5.2% [2.3, 8.6] (n = 251), p_3 = 1.3% [0.0, 2.9] (n = 234). G: one repair +2.27 [+0.95, +3.92], up to 2 +2.37 [+0.79, +4.08], up to 3 +1.90 [+0.28, +3.80]; a fresh attempt +2.20 [+1.14, +3.50]. The first repair clearly pays; the second is about break-even; the third does not.
- Interpretation. Under the controller's costs, after a failed first answer on problems this model mostly cannot solve, one repair is roughly break-even and further repairs, fresh attempts and asks do not pay; the best default there is to stop after at most one attempt. This describes the problem pool relative to the model and the cost ratio c / 20, not repair in general: on older problems, where more failures are within reach, the first repair is clearly worth it. In both pools a repair is worth about the same as a fresh attempt, so the extra attempts mostly re-draw from the model's distribution rather than fix the bug. Many later repairs return the same code (Q5 `multi_none` 118/563, Q6 259/801). For the controller, the number that matters is p_k for the problem at hand, and the gain it can get comes from telling the two kinds of pool apart.
- Limits. One model (Qwen2.5-Coder-32B); 39 and 68 problems; code-only and reason-then-code prompts at temperature 0.7; hints from a simulated user (the model itself); repair success excludes the hint test, while the fresh attempt is graded on all tests (slightly favours repair). The controller has no fresh-attempt action; its cost here is assumed equal to a repair. About 20 policies are compared, so a single CI just excluding 0 is weak evidence. The break-even moves with the cost ratio: at a different c_d, the threshold is c_d / 20.
- Plots: `eval/round_success_vs_break_even.png` (p_k with CIs against 4.5% and 6.5%), `eval/net_gain_by_policy.png` (G with CIs for every policy). Code: `repro/analysis/retry_value.py`. Run folder `repro/experiments/2026-12-03_A4_retry_value/`.
- Next: sweep `repair_success` in the simulator (e.g. 0.03, 0.05, 0.15, 0.40) and report where the best policy changes.

**2026-12-04 17:11: What Tara's controller does at measured rates, and why repair success decays (no model calls)**
- Tara's `Controller` unchanged, simulated under its own model (`repro/analysis/controller_checks.py`; give-up and paper columns with `repro/patches/0001-cost-vector-and-give-up.patch` applied to a scratch copy). Rate sets: R3's fit (smoke, 20 problems: initial 0.318, repair 0.050, preserve 0.714, false pass 0.161), F1 post-release (initial 0.117, repair 0.048), Q9 HumanEvalComm (0.558, 0.177, false pass 0.280), her defaults.
- **Without give-up, the controller submits untested at post-release LCB rates.**
  - R3: submit −3.64 vs test −3.98. F1 post: −7.66 vs −8.02.
  - The cause is the repair rate, not the prior. Without give-up every branch ends in submit, so a test is worth something only through the repair it enables. The POMDP tests first only from `repair_success` ≈ 0.08 (0.09 at initial 0.5), for any initial rate from 0.117 to 0.5.
  - With give-up, it tests, submits on a pass and gives up on a fail: test +1.68 (R3), +0.22 (F1 post).
  - In the slow paper column it gives up at the start for every rate set, including her defaults (test −2.0 vs give-up 0).
  - So on post-release LCB, E1's POMDP row is mostly set by the cost column and the give-up patch. Report it that way. The E1 fit could still move `repair_success` above 0.08.
- **Rollback.** With `true_pass` 1, the first version is always tested before any repair, because a repair needs current test feedback.
  - So rollback can only help by undoing a repair of a first version that passed. At measured rates the controller never makes that repair, and it never rolls back at cost 0.55 (0.0% of 4,000 episodes in every rate set). At her defaults it does in 4.3%.
- **Zero-cost rollback is a tie.**
  - In the state "first version failed, repair failed", debug and rollback-then-debug have exactly equal values (R3 −9.9, Q9 rates −5.92). `max` over (value, name) pairs then picks "rollback" by name.
  - At Q9's rates and rollback cost 0, 22.7% of episodes roll back; at 0.01, none do. At her defaults: 29.9% at cost 0, 10.8% at 0.01, 4.3% at 0.55.
  - So the paper columns' rollback cost 0 (I14) would show rollbacks that the model values at nothing. Fix: break ties toward the cheaper action, or use a cost of 0.01.
- **Repairs of code that passed.**
  - At Q9's rates, after a repair passes, belief is 0.434 (submit −1.31), and the controller repairs again with `preserve_correct` 0.95 or 0.9; at 0.714 (R3's fit) it submits. At LCB rates it submits (belief 0.24).
  - Q9 measured repairs only on code with a failing test. Repairs of passing code, and `preserve_correct` on HumanEvalComm, are unmeasured.
  - Her fitter adds checkpoint probes on passing code to `repair_success` (`src/fit_real_model.py`, line 310). It keeps per-source counts, so E1 can report them separately.
- **POMDP vs one-step VoI.**
  - At R3, F1-post and Q9 rates (with and without ask at cost 1.3), the two choose identically in every state reached in 3,000 episodes. At her defaults they differ in 4.0% of episodes.
  - A5 found differences only near the ask thresholds (human cost about 2.6–3.9).
  - This agrees with Papamarkou et al. (2606.24453): DP beats greedy only where the fix rate is about 0.15 or more. Her README's identical-on-160-seeds result compares two-step with five-step, not one-step; one-step differs there (85.0 vs 91.25%).
  - So "POMDP beats one-step" cannot be shown at these rates.
- **Why repair success decays: a two-type model, tested on independent data** (`repro/analysis/repair_fixability.py`).
  - Each failed attempt in Q6 (pre-release) and Q2 + Q5 (post-release) has 4 independent first repairs. If every attempt had the same fix rate, successes per attempt would be binomial; they are not.
  - Pre-release, attempts fixed by 0–4 of the 4 repairs: observed 126 / 2 / 11 / 1 / 18; same-rate model 79.9 / 59.4 / 16.5 / 2.0 / 0.1. Given one repair fixed an attempt, another repair of it does so 82% of the time, against 16%.
  - Fit on these counts only: share fixable 0.21, per-repair fix rate 0.77 pre-release; 0.08 and 0.58 post-release (8 attempts with any fix, so loose). A fit to A4's round-by-round rates gives about 0.22 / 0.72 and 0.06 / 0.75.
  - The fit predicts the next repair after one failure fixes 4.3% pre and 2.0% post. Measured second-round rates (A4): 5.2% [2.3, 8.6] and 1.1% [0.0, 3.6]. The decay fits "most failures are not fixable by this model; the fixable ones are fixed fast", not a worsening repair.
  - For the controller, a failed repair is evidence about the problem, which a single constant `repair_success` cannot express. E3(c) should fit a two-type repair model rather than an attempt-number curve. The same applies to RESAMPLE's q (E4).
  - Limits: one model, temperature 0.7, 104 and 158 attempts, no CIs on the fitted parameters. A two-type model is the simplest mixture that fits, not the only one.

**2026-12-04 20:28: A6, offline replay of every policy over the same saved outputs (no model calls)**
- Why: the 17:11 findings came from simulating the controller under its own model. Here outcomes come from real outputs. Each policy walks the same first attempts, recorded `multi_none` repair chains and fresh draws (the problem's other first attempts, at most 2). Rates are fitted on the other 4 of 5 folds. Strict label. Give-up and the paper cost columns now run through `repro/adapters/costs.py` (wrapper; `src/` untouched; decisions match the cost patch on a grid, `repro/tests/test_costs.py`). Exact ties go to the cheaper action in the paper columns.
- Data: Q7 (235 problems, all pre-release), F1 post-release medium with Q5 chains (45), F1 pre-release medium with Q6 chains (162). Recording checks clean (0 code mismatches with the pools, 0 versions correct without a public pass).
- **The controllers reduce to a fixed rule set by the cost column.** In `tara` they submit untested; in `fast` they test once, then submit or give up; in `slow` they give up at the start on post-release. They never repair in a paper column and never roll back anywhere. In 7 of 9 dataset-by-column cells the POMDP's utility equals a baseline exactly.
- Post-release (45): `tara` POMDP = submit untested, −41.11 [−47.78, −33.69], +10.45 [+5.52, +14.53] over fixed retry. `fast` = test once, 6.85 [0.56, 14.22]. `slow` gives up on everything (0.00), against −11.78 for test once.
- **POMDP vs one-step VoI**: identical in 8 of 9 cells. In pre-release `tara`, one fold's fitted `repair_success` (0.094) crosses the about 0.08 threshold, the POMDP tests and repairs there, and it ends up worse: −0.98 [−1.95, −0.04]. The planner acts on a constant repair rate that the chains do not deliver after the first repair, consistent with the two-type finding at 17:11 (one fold, weak evidence).
- Q7 `slow`: in 2 of 5 folds the fitted rates tip the start decision to give up untested, and the POMDP loses to test once by −1.24 [−2.19, −0.03]. Several cells sit this close to a threshold, so small changes in the fitted rates flip the whole policy.
- RESAMPLE and restarts: POMDP + RESAMPLE − POMDP not resolved anywhere (largest +2.16 [−0.79, +5.57], pre-release `tara`). Against fixed retry, fixed resample +2.36 [+0.39, +4.32] and restart cutoff 1 +1.78 [+0.62, +3.12] on Q7 `tara`, and restart cutoff 2 +1.42 [+0.15, +3.02] on pre-release `tara`. About 15 policies per cell, so these are weak.
- Interpretation. Cross-fitted on real outputs, the earlier results hold. The controllers' gains over the fixed policies come from not repairing: submit, test once, or give up. Give-up turns "submit untested" into "test once, give up on fail" (`fast`) or "give up at once" (`slow`) on post-release. It does not make repair, rollback or planning depth matter. Under all three cost columns at this model's repair rates, the best policy is close to one of the two trivial baselines.
- Limits: fixed rollback rows unusable (15–63% of episodes ask for a repair after a rollback, which no recording has). RESAMPLE capped at 2 fresh draws (cap binds in 14–67% of episodes). Off-chain requests return unchanged code at full cost, so both are biased down. Q7 is all pre-release. Only 45 uncontaminated problems, CIs 13–20 units wide. One prompt (`multi_none`), temperature 0.7. Run folder `repro/experiments/2026-12-04_A6_offline_replay/`.

**2026-12-04 20:55: A7, A6 rerun with the last-action and fresh-draw fixes, plus attempt-indexed repair rates (no model calls)**
- Why: two problems found in review (thread 4, 20:40 and 20:50). Fixed policies gave up on a last-action public pass in `slow`. A third RESAMPLE was charged and returned the same code (14–67% of RESAMPLE episodes). Also, A6's "the controllers never repair in a paper column" came from the pooled repair rate (about 0.08 pre-release), which is below `fast`'s break-even of 0.10, while the first-repair rate is about 0.14–0.17. Run folder `2026-12-04_A7_offline_replay_fixed`, status `pilot` (uncommitted code); A6 is `superseded`.
- Checks: rows the fixes do not touch equal A6 exactly; 0 requests for a missing fresh draw (A6: 99 on q7 and 219 on lcb_pre for `pomdp_resample` alone).
- Per-round repair rates on the training folds: q7 0.13–0.19 / 0.02–0.05 / 0.011–0.013; pre-release 0.13–0.17 / 0.04–0.07 / 0.011–0.024; post-release 0.04–0.06 / 0.007–0.021 / 0.007–0.015.
- **With per-round rates the planner repairs in `fast` on pre-release problems** (0.22 model calls per episode on q7, 0.33 on lcb_pre, against 0.00). Its gain over the pooled-rate POMDP is not resolved: `fast` +0.76 [−0.70, +2.34] (q7) and +0.59 [−1.27, +2.82] (lcb_pre); lcb_pre `tara` +1.76 [−0.08, +4.12]. Over test once in lcb_pre `tara`: +2.79 [+0.85, +5.06]. Post-release and in `slow` it is identical to the pooled POMDP.
- POMDP − one-step VoI, both with per-round rates: first nonzero cells, q7 `fast` +0.76 [−0.26, +1.98] and lcb_pre `fast` +1.35 [−0.28, +3.30], not resolved.
- RESAMPLE after the fix: fixed resample − fixed retry is positive in 7 of 9 cells (e.g. q7 `fast` +3.77 [+1.85, +5.79], lcb_post `slow` +6.99 [+0.70, +14.21]). POMDP + RESAMPLE − POMDP: lcb_pre `tara` +3.52 [+0.50, +7.15]. On pre-release in `tara` and `fast`, RESAMPLE policies now have the best point estimates, 1–3 units above the trivial baselines; no paired difference with the best baseline is computed yet.
- Fixed policies after the last-action fix: only `slow` rows move, by under 1 unit.
- Reading: post-release and in `slow`, A6's conclusion stands (the best policy is a trivial baseline). On pre-release problems in `tara` and `fast`, it was partly an artefact of the pooled repair rate and the charged extra RESAMPLE: there the attempt-indexed planner repairs and RESAMPLE leads, but none of these gains over the baselines is resolved.
- Next: add paired differences against the best baseline for every policy; commit and rerun as `final`.

**2026-12-04 20:49: A8, offline replay on HumanEvalComm with ASK; A9, which visible signals predict that trying again pays (no model calls)**
- A8 why: HumanEvalComm is the one benchmark where repair (17.7%) and asking (realistic user 35.4%, whole description 67.0%) are high enough for the controller to face a real choice (Q9). Same method as A6/A7 (cross-fitted rates, every policy on the same recorded outputs). Q9 recorded one call per failed attempt, so episodes allow one model call: test, then repair, ask-and-repair or fresh draw, then test and stop. Ask price = C_human + the question call, C_human swept 0 / 6.5 / 20 / 50. Run folder `2026-12-04_A8_hec_replay`.
- A8 results (118 train problems, damaged descriptions):
  - Without ask, the controllers repair once after a failure, which is what fixed retry does. `fast` +2.07 [+0.38, +3.71] over test once; her column +4.51 [+2.81, +6.24]. In `slow` they give up on everything, which is correct there (even after a visible pass, P(correct) ≈ 0.82 is worth less than C_ver 90). RESAMPLE is never chosen (fresh 4.3%).
  - Realistic user: the planner asks only where asking pays. POMDP+ask − POMDP: `fast` +2.12 [+0.03, +4.37] at C_human 0, about 0 at 6.5, and it stops asking at 20, where always-ask loses −4.35 [−6.48, −2.08]. Her column +4.26 [+2.02, +6.76] at 0, +2.16 [−0.03, +4.52] at 6.5. The gain from this user is small, at most 2–4 points.
  - Whole-description user: asking pays up to C_human 20 (`fast` +5.15 [+2.28, +8.21]; her column +7.78 [+4.68, +11.24]), not at 50.
  - Placebo (intact descriptions): the planner never asks; always-ask loses (`fast` −1.12 [−1.80, −0.42]).
  - Beyond reach (14 problems the model cannot solve from the intact description): repairing loses, −4.21 [−7.36, −0.36] in `fast`. With one pooled rate the controller still repairs there.
  - POMDP = one-step VoI in every usable cell. Unusable: her column with the whole-description user at C_human 0, where the planners ask and then repair code that passed its visible tests (Q9 has no such repairs; 14–39% of episodes off-chain).
- A9 why: the controllers use one rate per fold, so the fitted rates fix the same decision for every problem. A9 checks whether anything visible at the first failure splits attempts across the planner's repair threshold (her column 4.5%, `fast` 12.0–12.9%, `slow` never). Run folder `2026-12-04_A9_repair_signals`.
- A9 results: **whether the problem's other samples passed their visible tests is the one strong signal.**
  - First-repair success with 0 / 1 / 2 of the 2 other samples passing: lcb_pre 5.1% [0.0, 12.1] / 22.4% [7.9, 39.5] / 61.5% [34.6, 84.6]; q7 5.4% / 31.2% / 37.5%; HumanEvalComm 14.9% / 30.8% / 37.9%.
  - On lcb_pre and q7 the "none pass" stratum (about two thirds of failures) is below the `fast` threshold and the rest are above it. So one pooled rate gives the wrong decision for part of the attempts there. On HumanEvalComm every stratum is above it; on post-release almost every failure is in "none pass".
  - Asking on HumanEvalComm does not depend on agreement (`ask_q` 35.1 / 30.8 / 48.3%).
  - Public-test pass fraction, code length and difficulty do not separate beyond noise. After a repair that returned the same code, the next repair works 0–1.9% (small n), the direction the two-type model predicts.
- Interpretation. Where the help carries missing information (HumanEvalComm), the controller's ask decision follows the cost: it asks below a human cost of about 6.5 and stops by 20, which a fixed always-ask policy does not. Its value over the better fixed rule at each cost is small. The clearest place a controller could do better than a fixed rule is deciding per problem whether to keep trying, and agreement among samples is the visible signal for that. It needs extra samples up front (2 model calls), so a policy built on it has to be scored with those calls charged before any claim of a gain.
- Limits: one call per episode on HumanEvalComm, and the train split only (HumanEval, likely contaminated; the placebo and reach split are the controls). The simulated user is the same 32B. A9 is descriptive, with five signals by four datasets. On LCB, the fresh-draw rate split by agreement is circular (the fresh draws are those samples) and is not used.

**2026-12-04 20:57: Evaluation framework, with no data used: replay additions and A10, a synthetic regime map**
- Why: A6/A7 run on a model whose repair has barely started working (post-release first repair 4–6%), so they cannot say whether planning or attempt-indexed rates would matter once repair works. Decision: build the tools to answer that, and do not calibrate them on or draw conclusions from these preliminary recordings. A7 is not rerun as `final` for the same reason; it stays `pilot`.
- `repro/analysis/replay.py` (code only, not run on data):
  - `fit_rates` now also fits the two-type model by grid maximum likelihood over each chain, with one type per chain (`two_type`: share fixable, fix rate). Tested on simulated chains, where it recovers 0.3 / 0.6.
  - New policies `*_two_type` use the per-round rates implied by that fit.
  - A cross-fitted `best_baseline`: on the training folds, pick the better of submit untested and test once per column, score it on the held-out fold, and compute every policy's paired difference against it. This is the comparison A7 lacked.
- `repro/analysis/regime_map.py`, run A10 (`2026-12-04_A10_regime_map`, pilot): exact expected utility of every controller in a synthetic two-type world (c0, f, pi, r, q), enumerated over test outcomes, on a hand-set grid of 320 worlds × 3 cost columns, in 3 s.
  - It runs the unchanged wrapper controllers. The pooled planners get the rate a chain fit would measure; the `*_by_attempt` planners get the exact per-round rates.
  - Checked against Monte Carlo through `costs.run_trajectory` and against closed forms (16 tests). A tie-handling bug in the "best policy" share was found and fixed before the write-up.
- A10 on the grid (shares depend on the grid; the thresholds are what carry over):
  - `pomdp_by_attempt` beats the better baseline once p_1 = pi·r reaches about 0.125–0.19 in `fast` and 0.075–0.125 in `tara`, nearly independent of c0.
  - Attempt-indexed rates add up to +5.6 units in about a quarter of worlds and never lose more than 0.02. POMDP depth over one-step VoI adds at most 3.2.
  - In `slow` no planner ever repairs; the planners' gain is only giving up early.
- How to use: fit (c0, f, pi, r, q) on a dataset's training folds and call `regime_map.evaluate_world` to see which side of the thresholds it is on. Then score it for real with the cross-fitted replay. Placing our current datasets on the map is deliberately not done here.
- Limits: two types only, exact rates given to the planners (no fold noise), no ASK, s fixed at 0.95, and wrong fresh draws fixable at the same pi (which makes RESAMPLE's reset assumption exactly true).

**2026-12-04 21:17: E7 code: PPO in Tara's fitted model (code and smoke checks only; no results)**
- `repro/rl/env.py`: a Gymnasium environment that is her controller's own model with the fitted numbers (start, test, repair, rollback, RESAMPLE, submit, give-up), so PPO and the POMDP solve the same problem. Legal actions come from her controller's `actions()` (same 7-action budget, same model-call limit); belief updates use her functions and `attempt_rates.repair_step`. Reward is the planner's objective in the priors' units, no shaping (PPO sees it divided by `reward`, which changes no policy). ASK is not included.
- `repro/rl/policy.py`: `PPOController`, a trained network as one of her controllers, so it runs through her runner and `repro/analysis/replay.py` unchanged. Same observation function as the environment; with a `resample_limit` it masks RESAMPLE once the recording's fresh draws are used.
- `repro/rl/train_ppo.py`: MaskablePPO (sb3-contrib, default network and hyperparameters, CPU) on one fitted model, plus an in-model comparison with the POMDP, one-step VoI, fixed retry and the two trivial baselines on the same simulated episodes, with time per decision. `repro/analysis/replay_ppo.py`: per fold, PPO trained on the other folds' fit and replayed on the held-out fold next to her policies, in `replay.py`'s format plus `ppo − pomdp` / `ppo − best_baseline`.
- No defaults for the choices that define the experiment (to be decided with the team before any result): cost column, observation (`belief`: her belief plus the counters; `history`: counters and test results only), repair-rate model (`pooled` or `by_round`), RESAMPLE on or off, training budget (default 200k steps, a placeholder).
- Checks (`repro/tests/test_rl_env.py`, 9 tests): legality equals her controller's; mean return of "test, then submit" equals the hand calculation; with near-deterministic rates, her runner (with `PPOController`) and the environment produce identical observation sequences in both modes; per-round rates drive the environment and the belief; the POMDP beats blind submission in the environment; PPO trains and runs through `replay_episode`. `pytest repro/tests`: 262 pass. `src/` unchanged. Dependencies added to `repro/requirements.txt` (CPU torch, gymnasium, stable-baselines3, sb3-contrib).
- Smoke runs, pipeline only (not results; placeholder settings: `fast`, belief, by-round rates, no RESAMPLE): 20k steps on Q7 fold 0 trained in 6 s and learned "submit untested"; the cross-fitted replay on Q7 at 5k steps per fold ran in 22 s and reproduced A7's `pomdp_by_attempt − pomdp` (+0.76). Time per decision is not a fair compute comparison yet: her planner's search is cached across episodes.

**2026-12-04 21:25: A11, the regime map with ASK and the ask-threshold curve (synthetic; no model calls)**
- Why: A10 had no ask action, so HumanEvalComm, the one setting where repair and asking both work, could not be placed on it. `repro/analysis/regime_map.py --ask` adds ask to the same exact evaluator. Run folder `2026-12-04_A11_ask_regime_map`, pilot.
- Ask model, as in Tara's model and runner: one ask per episode; afterwards every repair fixes wrong code with probability `a`; price C_human plus one model call (the question call). The planners are told the true `a`. New policies in the map: `always_ask`, `fixed_escalation`, `one_step_voi_ask`, `pomdp_ask`, `pomdp_by_attempt_ask`. "Best fixed rule" is the best of the two baselines, fixed retry, always ask and fixed escalation, picked per cell (an oracle).
- Checks: exact results match Monte Carlo through `costs.run_trajectory` for the five ask policies; with one repair the threshold equals R (a − p_1) − C_gen; a planner with an unaffordable ask equals the planner without ask (`repro/tests/test_regime_map.py`, 26 tests).
- On the grid (576 cells per column; shares depend on the grid):
  - **Depth matters once asking is in the model.** `pomdp_ask` − `one_step_voi_ask` is > 0 in 33% (`fast`) and 44% (`tara`) of cells, by up to 17.7 and 44.5 units. Without ask (A10) depth added at most 3.2. The one-step rule counts only the next repair; the POMDP counts every later repair that keeps the answer.
  - `pomdp_ask` beats the best fixed rule in 22% (`fast`) and 43% (`tara`) of cells and is below it in 8–9% by at most 4.5; with per-round repair rates, 5.6% of cells.
  - `slow`: nobody asks or repairs.
- Threshold curve in the world with Q9's train rates (0.557 / 0.281 / 0.178), at the simulated user's a = 0.354: the one-step controller asks up to a human cost of 13 paper units (2.6 in her units, A5's corrected break-even) and the POMDP up to about 20 (4.0). Figure `eval/ask_threshold.png`, the one `paper/report.tex` has a TODO for.
- Caveat that decides how to read it: the POMDP's higher threshold assumes the answer helps the 2nd and 3rd repair as much as the first, which Q9 did not measure. Q10 (another session, in progress) measures later rounds on the train split.

**2026-12-04 21:35: E7 run plan, decided, not run (left for whoever runs it)**
- Decided with Iris: paper cost columns `fast` and `slow`; both observations (`belief`, `history`) as separate rows; RESAMPLE on. Left to my judgment (Iris asked for the tradeoffs to be logged): repair rates `by_round`; 200k steps, 1 seed, plus a convergence check; all three recordings. Nothing has been trained.
- **Cost columns `fast`, `slow`** (not `tara`). For: the paper's columns, with give-up, where A6/A7 found the policies differ most. Against: `tara` is her own scale; A6 found its POMDP equals "submit untested", so PPO would most likely match it, which is a result too but a dull one. Adding it later is one flag.
- **Both observations.** `belief` gives PPO the planner's own information (belief plus counters and test results), so PPO − POMDP measures planning versus learning with the same inputs. `history` leaves the belief out (counters and test results only), the usual model-free setup; belief − history shows what the belief features are worth. Cost: twice the training.
- **Repair rates `by_round`** (judgment call). For: matches the measured decay (A4; A7's per-fold fits, e.g. Q7 0.13–0.19 / 0.02–0.05 / 0.011–0.013). With the pooled rate (about 0.08 pre-release) every policy in `fast` stops repairing because it is below the break-even of 0.10 (A6), so PPO and the POMDP would trivially agree. With per-round rates the planner repairs on pre-release problems (A7), so there is something to compare. Against: it departs from Tara's model, so the POMDP compared is our `pomdp_resample_by_attempt` (`repro/adapters/attempt_rates.py`), not her `pomdp`; it brings in two unmeasured assumptions (the count k restarts after a fresh draw; k counts repairs since the last fresh solution); the third-round rate is fitted from few repairs. `pooled` stays one flag away (`--repair-rates pooled`) as a second run.
- **RESAMPLE on.** Consequences to report: in the replay a problem has only its other first attempts as fresh draws (usually 2). PPO gets RESAMPLE masked once they are used, and the planners switch to their version without it (`replay.FreshDrawLimit`). Both were trained or plan as if fresh draws never run out, so both are biased the same way. Fresh-draw success in the model is the training folds' P(another first attempt correct | this one failed), as in A7.
- **Budget: 200k steps, 1 seed, plus a convergence check.** For: about 1 minute per model (estimated from the 20k smoke run, 6 s; untested at 200k), about 60 models in total (3 recordings × 5 folds × 2 columns × 2 observations), so roughly an hour on a laptop CPU. Against: one seed means seed variance is not in the CIs, which are over problems only. The check below decides whether 200k is enough before any replay number is read.
- **All three recordings** (`q7`, `lcb_pre`, `lcb_post`). For: same folds and rates as A7, so PPO is a new row in A7's tables; `lcb_post` (45 problems, released after the model) is the uncontaminated one, and the other two show behaviour when more failures are fixable. Against: about 40 extra minutes over `lcb_post` alone; `q7` and `lcb_pre` are probably in the model's training data.
- **Hyperparameters:** MaskablePPO defaults (64×64 MLP), not tuned. If tuning is needed, tune on the training folds only (`train_ppo` on a fold's fit), never on the replay's held-out folds.
- Open item: time per decision is not yet a fair compute comparison, because her planner caches its search across episodes (`lru_cache` on the controller). Report PPO training time against the planner's time with a cold cache, or per episode with a fresh controller.
- **Commands** (run folder from `python repro/new_experiment.py`, e.g. `A10_ppo_replay`; local CPU, no Modal):

      # 1. convergence check (about 6 min): lcb_post fold 0, fast, belief
      for s in 0 1 2; do .venv/bin/python -m repro.rl.train_ppo --replay-json repro/experiments/2026-12-04_A7_offline_replay_fixed/eval/replay_lcb_post.json --fold 0 \
          --costs fast --observation belief --repair-rates by_round --resample on --timesteps 200000 --seed $s --out $RUN/convergence/200k_seed$s; done
      .venv/bin/python -m repro.rl.train_ppo --replay-json repro/experiments/2026-12-04_A7_offline_replay_fixed/eval/replay_lcb_post.json --fold 0 \
          --costs fast --observation belief --repair-rates by_round --resample on --timesteps 1000000 --seed 0 --out $RUN/convergence/1m_seed0
      # pass if the 200k runs' in-model return lies within the 1M run's CI and their action profile
      # (model calls, give-up rate) matches; otherwise raise --timesteps and rerun the check.
      # 2. main run (about 1 h); reuse A7's strict-label caches so nothing is regraded
      cp repro/experiments/2026-12-04_A7_offline_replay_fixed/eval/strict_cache_*.json $RUN/eval/
      for obs in belief history; do .venv/bin/python -m repro.analysis.replay_ppo --datasets q7 lcb_pre lcb_post --columns fast slow \
          --observation $obs --repair-rates by_round --resample on --timesteps 200000 --out $RUN/eval; done
      # optional: seed spread on lcb_post (--train-seed 1, 2); pooled-rate comparison (--repair-rates pooled)

- What to report: per recording and column, PPO (both observations) against `pomdp_resample_by_attempt`, `best_baseline` and `fixed_retry` (paired differences by problem, already in the output), PPO's action profile (model calls, tests, give-ups, fresh draws), and training time per model. Read it with A7's caveat: about 15 policies per cell, so single CIs that just exclude 0 are weak.
- Code changes for this plan: `replay_ppo.py` now writes one file per setting (observation, rates, RESAMPLE, seed), so the two observation runs do not overwrite each other, and has `--train-seed`, separate from the fold seed (folds stay A7's). The replay also includes `pomdp_by_attempt` and `pomdp_resample_by_attempt` rows. New test: the cross-fitted replay with RESAMPLE and per-round rates on a synthetic recording. `test_rl_env.py`: 10 pass.

**2026-12-04 21:37: A12, a controller that infers the problem type; Q10, later HumanEvalComm rounds (running)**
- A12 why: A7's controllers use one set of rates for every problem, so after a visible failure they act the same everywhere, while A9 found repair success depends strongly on the problem (5 / 22 / 62% on lcb_pre by how many other samples pass). `repro/adapters/latent_type.py`: a hidden type (easy / hard) with its own fresh-draw and per-round repair rates, fitted by EM on the training folds; the belief over (type, current code correct) comes only from the episode's own visible tests; exact expectimax in paper units. Replayed next to A7's policies on the same episodes (`repro/analysis/replay_latent.py`). Run folder `2026-12-04_A12_latent_type_replay`, pilot.
- Checks: 10 unit tests (EM recovers simulated parameters; belief and the planner's root value match simulation; identical types give the one-type decisions; runs in the real runner). A7's rows come out identical to A7's saved results (72 of 72 values). Off-chain 0–0.1%.
- **The type is real.** Held-out log-likelihood per problem, 2 types − 1: q7 +0.70 [0.55, 0.84], lcb_pre +1.00 [0.80, 1.19], lcb_post +0.40 [0.07, 0.79], HumanEvalComm +4.71 [4.22, 5.22]. On lcb_pre the easy type repairs at 0.60–0.83 on the first try, the hard type at 0.01–0.03.
- **It barely changes decisions.** At the first failure every problem looks the same to the controller, so its next action is identical in every episode (resample on q7 / lcb_pre, repair on HumanEvalComm, give up post-release and in `slow`). Against A7's best planner: lcb_pre `fast` +2.39 [−0.29, 4.71], q7 `fast` +0.73 [−1.04, 2.45], HumanEvalComm identical. Against the better baseline nothing is resolved on LCB; HumanEvalComm `fast` +2.07 [0.38, 3.71], which A7's planner already gets.
- **Even free, the sibling information is worth little to the repair decision.** Given the other samples' visible results at no cost, the controller repairs only where they pass (lcb_pre `fast`: repair 8%, give up 92%), but gains −0.09 to +0.50 over A7's planner in `fast` (all CIs include 0) and +0.47 [0.08, 0.83] on HumanEvalComm in her column. Only about a fifth of failed attempts come from the easy type; the rest are fixed 1–3% of the time.
- **Assumption that fails: false passes are correlated within a problem.** Given one wrong attempt passes its visible tests, another wrong attempt on the same problem passes 89% of the time on HumanEvalComm (pooled 28%), 75–78% on LCB (20–25%). A sibling's visible pass therefore says less than an independence model assumes, which is why the free-information variant loses in HumanEvalComm `slow` (−5.94 [−9.59, −2.95]).
- Interpretation: problems do differ, and a type model predicts better and is better calibrated in mean (her column, predicted vs observed at submission: lcb_pre 0.583 vs 0.575 against 0.670 vs 0.588 with one type). But on these recordings knowing the type changes the best action on few episodes, because hard problems are rarely fixed by anything and easy ones rarely fail. Not using the sibling signal is not what holds the controllers back here.
- Q10 why: HumanEvalComm has one recorded call per failure, so multi-step repair / ask paths could not be scored. `repro/ask/hec_rounds.py` continues Q9's 557 failed attempts with the same model, decoding, prompts, grader and paired seeds: N2, N3 after plain repair; Q2, Q3 and C2, C3 after Q9's asks; asking after one or two failed repairs (NQ2, NQ3, NC2, NC3, NNQ3, NNC3). Run folder `2026-12-04_Q10_hec_rounds_32b`.
- Q10 checks so far: the grader reproduces Q9's labels locally (2785 of 2785) and in the container (2784; `HumanEval/39` `ask_q` correctness, likely a timeout under parallel grading; visible results all match, so the tree is unaffected). Smoke run on 2 problems: 13 of 13 attempts ok, tree and hints as designed. Full run on A100-80GB launched 21:30, roughly 5700 calls. The Modal client needs `MODAL_IMAGE_BUILDER_VERSION=2025.06` (workspace builder 2026.10 unsupported), so the image was rebuilt with only vllm pinned; pairing does not depend on it.
- Next (Iris, not up for handoff): download Q10, per-round rates with CIs (`repro/analysis/hec_rounds_summary.py`, tested on the smoke rows), rerun A12 on HumanEvalComm with 3 calls (`replay_latent --datasets hec --q10 .../rounds.jsonl`, checked on the smoke rows), and extend the ask replay (A8) to multi-step paths.
- Up for handoff (self-contained, CPU only, not started): a latent-type model with correlated false passes, and A12's sensitivity to 3 types / 3 repair rates. Both are rows in `PROJECT_PLAN.md`, "Handoff: open work".

**2026-12-04 22:38: Q10 results: an answer helps the next repair only; asking later loses nothing; A12 unchanged with 3 calls**
- Q10 finished at 22:27 (launched 21:30). 557 of 557 failed attempts ok; the in-run regrade of Q9's round-1 nodes matches Q9 on every row; every tree complete. 27 of 3702 calls hit the token limit; the simulated user's reply failed to parse in 6.3% of asks (Q9 6.8%). Run folder `2026-12-04_Q10_hec_rounds_32b`, pilot. Summary: `repro/analysis/hec_rounds_summary.py`.
- Damaged descriptions, 537 failed attempts, 86 problems, correct after 3 rounds: plain repair 23.3% [16.9, 30.6] (rounds 2 and 3 fix 5.4% and 2.1% of what is left); answer at once 39.9% [32.5, 47.7]; plain repair, then the answer 44.1% [36.5, 52.0]; two plain repairs, then the answer 45.1% [37.2, 53.7]. Whole description at once 70.9%, after one plain repair 67.2%.
- **The answer is worth one repair.** The repair right after an answer fixes about a third whenever it comes (35.4% at once, 30.7% after one failed repair, 33.5% after two). The repair after that, with the answer still in the prompt, fixes 6.8% [3.3, 11.6] (Q2) and 6.6% (NQ3), about the plain later-round rate; whole description 12.7% then 3.7%.
- **Asking later loses nothing.** Answer at once minus answer after one plain repair, after 3 rounds: −4.3 [−8.7, 0.0] points. So "repair first, ask if it fails" gets the same final success and skips the ask on the 17.7% plain repair fixes.
- Consequence: A11's POMDP threshold (asks up to a human cost of about 20, against 13 for one-step VoI) rested on the answer helping every later repair as much as the first. It does not here, so the depth advantage A11 found for asking is not supported by the measured rates. Tara's model makes the same assumption (one `helpful_repair` rate for every repair after an ask); an ask model for E6 should use the first-repair rate for the repair right after the answer and the plain later-round rate after that.
- A12 rerun on HumanEvalComm with Q10's plain chains (3 calls, no ask): unchanged. In `fast`, the latent-type controller and `pomdp_by_attempt` both repair once and stop (+2.07 [0.38, 3.71] over the better baseline); repairing up to three times does worse (49.56 vs 52.75).
- Original descriptions (placebo): 20 failed attempts in 7 problems, too few for rates.
- Next: the ask replay (A8) on Q10's paths, so the planners with ask can be scored over 3 calls.

**2026-12-04 22:58: Q10 against Tara's ask model: it counts the answer on every later repair and favours asking early; measured, neither holds**
- Her model (`repair_belief`) gives every repair after an ask the same success rate. Fed Q9's round-1 rates (plain 0.177, realistic answer 0.354, whole description 0.670) and the false-pass rate of repair outputs (0.086), it predicts after 3 rounds: plain 41.0% (measured 23.3%), answer at once 68.6% (39.9%), plain repair then the answer 60.0% (44.1%), whole description at once 93.3% (70.9%).
- The order flips. The model puts asking at once 8.6 points above asking after a failed repair; measured it is 4.3 points below (−4.3 [−8.7, 0.0]). Reason: the second repair after an answer fixes 6.8% [3.3, 11.6], not 35.4%. So a planner using her model would value an ask too highly and lean toward asking at once; this is a prediction from her model, her planner was not run on these rates.
- Check: the same formula fed Q10's measured per-node rates reproduces every measured curve within 2.7 points, so the gap is the constant-rate assumption, not the formula.
- Suggested change, as a wrapper like `attempt_rates.py`: index the rate after an ask by repairs since the ask (first repair after it 0.31–0.35 realistic, 0.62–0.67 whole description; after that 0.05–0.07). A11's ask threshold for the POMDP should be rerun with these rates.
- Shown to teammates: `repro/INTEGRATION.md` section 4, "Q10" (table and the decision consequence), figure `experiments/2026-12-04_Q10_hec_rounds_32b/eval/summary.png`, generated by `repro/analysis/hec_rounds_summary.py`.

**2026-12-05 00:33: A13, replay over Q10's paths: asking after a failed repair beats asking at once with the realistic user; the planner picks it once its rates depend on the round (no GPU)**
- What: A8's replay extended to 3 model calls and one ask, walking Q10's recorded tree (`repro/analysis/replay_hec_rounds.py`). Her planner with her constant rates is compared against the same planner with rates by round and by repairs since the ask (`repro/adapters/ask_rates.py`, a wrapper). Fixed policies: retry, ask at once, and her `fixed_escalation` (ask after one failed repair). 5 folds over problems, C_human swept, CIs over problems. `experiments/2026-12-05_A13_hec_rounds_replay/results.md`.
- Fixed policies, realistic user: asking at once loses to asking after a failed repair in all 8 cells (fast and her column, C_human 0–50), e.g. −1.79 [−3.55, −0.12] in fast at 6.5 and −1.66 [−3.31, −0.13] in her column. Asking later is as accurate (69.6% vs 68.3%) with fewer asks (0.24 vs 0.32 per attempt). Off-chain at most 2.2%, so these do not depend on unrecorded outputs.
- With the whole description it reverses: asking at once wins (+1.48 [+0.45, +2.53] in fast at 6.5). The ceiling answer fixes 64–67%, so a plain repair first only costs.
- Timing, realistic user at C_human 6.5: her constant-rate planner asks at the first failure on every failed attempt. The round-indexed planner asks only after a failed repair (fast: every attempt whose first repair failed; her column: 81% after one, 14% after two). It matches `fixed_escalation` (+0.67 [+0.16, +1.20] in fast) and stops asking where asking loses (+10.80 [+7.66, +14.64] over it at C_human 50).
- Planner against planner is not resolved. Her constant-rate planner also repairs code that passed its visible tests, and Q9/Q10 have no such repairs (17% of its episodes off-chain in fast, 35–64% of failed first attempts). The round-indexed planner gains +3.93 [+2.27, +5.68] as replayed, but −1.05 [−3.26, +1.22] against her planner's upper bound (each off-chain episode counted as a correct submission). Settling it needs those repairs recorded.
- Where asking stops paying is unchanged from A8: realistic user up to C_human ≈ 6.5 (+0.46 [−1.27, +2.20], not resolved), whole description up to 20 (+5.15 [+2.28, +8.21]). With these rates the planner makes at most one plain repair, so its no-ask and ceiling rows equal A8's to the hundredth.
- Placebo (intact descriptions): neither planner asks. Slow column: every planner gives up, as in A8.
- Checks: with constant rates the adapter decides exactly as her controller on every history with up to 3 repairs and an ask; the belief value of an ask-after-k plan matches simulation; pooled rates match Q10's nodes; 16 tests in `repro/tests/test_ask_rates.py`.
- Interpretation: for E6 the timing question has a recorded answer on HumanEvalComm. With an answer of this quality, try one plain repair first and ask if it fails. A planner gets there by itself only if its rate after an ask covers just the next repair.

**2026-12-05 01:21: A14, Q12's planners' extra repairs are repairs of passing code; round-indexed rates remove them and move the ask after a failed repair (no GPU)**
- Q12's episodes, walked decision by decision (`repro/analysis/q12_decisions.py`; her controller reproduces all 4,995 recorded planner decisions). `experiments/2026-12-05_A14_q12_decisions/results.md`.
- Where the excess is, cost 0.5, repairs per episode: on failing code after an answer the POMDP makes 0.200 first and 0.210 later, always-ask 0.205 and 0.213. The planners' whole excess is repairing code that passed its visible tests (POMDP 0.176, one-step VoI 0.161, always-ask 0). So the excess is not later repairs of failing code; it is repairs after a pass, which the constant 0.354 makes look worth it.
- With Q9 + Q10 train rates by round and since the ask (0.178 / 0.056 / 0.024 plain; 0.334 first after ask, 0.052 later): at every state where the POMDP repaired passing code it submits instead (109, 114, 122 at costs 0.5, 1.3, 3). In every episode whose first test fails it repairs before asking (124, 124, 122). One-step VoI submits untested after ask and repair (her column has no give-up).
- Decisions change, so the rule "rerun live only if decisions change" says rerun. It would test two changes at once (no repairs of passing code, ask after a failed repair). In Q12 `fixed_escalation`, which the new planner resembles, was slightly below always-ask at cost 0.5, so a win is not assured. Needs the planner wired into the E6 runner (`realistic_user.run_trajectory` uses `repair_belief` directly, so the belief update must go through the controller) and GPU approval.

**2026-12-05 01:32: A14 follow-up: wired into the E6 runner; the corrected planner also needs a false-pass rate for repaired code (no GPU, no live run)**
- Wired: `run.py evaluate --policies pomdp_rounds one_step_voi_rounds --ask-rates <json>`. The controller makes the runner's belief updates after a repair and after a test; rates are recorded in the manifest and each trajectory. With constant rates the E6 trajectories equal her `pomdp` / `one_step_voi` exactly (tests in `repro/tests/test_ask_rates.py`).
- Found while testing: with her single false-pass rate (0.281), after a failed first attempt and one plain repair that passes, the corrected planner asks and repairs again. A14's first-divergence walk did not reach that state. On Q12's paths of all policies, at a pass on repaired code before any ask, it would ask 54 of 58 times at cost 0.5 and repair 55 of 64 at cost 1.3. So the round rates alone would have moved the over-repair from after the ask to before it.
- Cause: 0.281 is a first-attempt rate (train 0.280). On Q9 + Q10 train, wrong repair outputs pass their visible tests 6.8% of the time (2,840 outputs). With 0.068 for changed code, P(correct | pass after one plain repair) is 0.76 instead of 0.435. Q12's fixed policies submit 21–28 such passes per run, and 60–68% of them are correct. With 0.068 the planner submits at those passes (54 of 58, 64 of 64, 100 of 100 at costs 0.5, 1.3, 3); the 4 asks left follow two plain repairs.
- A14's other numbers are unchanged by this rate (same first divergences, same submits at passing repairs). The rate is in `experiments/2026-12-05_A14_q12_decisions/eval/ask_rates_train.json` and is used by the wired planner.
- Not measured: how repairs of code that passed behave. 0.068 comes from repairs of failing code and is applied to every changed version.
- Next: the live rerun on Q12's split with the two `_rounds` policies, which needs GPU approval.

**2026-12-05 13:58: A15, E6 with a give-up action (offline from Q12 and Q13): the planners quit at the first visible failure and beat the ask rules by not asking (no GPU)**
- Why: both live E6 runs used her cost column, which has no give-up, so every wrong submission paid C_ver = 50. The paper columns allow give-up. `repro/analysis/e6_give_up.py` walks each recorded episode with the same controller plus give-up. Where it would give up, the episode ends there and is scored exactly. Any other new action leaves the recording and is not scored. The controllers as run reproduce every recorded decision (0 mismatches). `experiments/2026-12-05_A15_e6_give_up/results.md`; tests `repro/tests/test_e6_give_up.py`.
- With give-up, her one-step VoI and POMDP and `one_step_voi_rounds` give up right after the first visible failure in every such episode at human costs 1.3, 3 and 5. One-step VoI does so at 0.5 too. Her POMDP at 0.5 still asks and repairs, and gives up at the end instead of submitting a failure.
- Q13, planner minus each rule (paper units): against fixed escalation +2.98 [+0.03, +6.88], +2.89 [+0.04, +6.17], +3.95 [+0.88, +7.99], +6.06 [+1.74, +11.05] at 0.5, 1.3, 3, 5; against fixed retry +1.75 to +2.47, all resolved; against always ask +1.66 [−0.44, +4.21] and +2.33 [−0.54, +5.70] at 0.5 and 1.3, resolved at 3 (+3.56) and 5 (+5.51). Q12 agrees.
- Among the fixed rules with give-up, asking no longer beats never asking: always ask − fixed retry +0.38 [−1.62, +2.09] at 0.5, −3.76 [−7.79, −0.18] at 5.
- `pomdp_rounds` is not scoreable: at a passing first attempt it would repair (6.69 against 6.36 for submitting). Its model gives every repaired version the 0.068 false-pass rate, which was measured on repairs of failing code, so "repair, then test" looks like a cleaner test. That needs fixing before it runs with give-up.
- Interpretation: in her column, asking pays on HumanEvalComm only because there is no way to stop. With give-up, the planners reduce to "test once, give up on a failure", and that beats the ask and repair rules on these episodes. A13's fast column (C_ver 5, train, offline) still found asking after a failed repair worth it, so whether asking pays depends on C_ver against the exit. The 13:38 report proposal ("matches the best fixed rule") holds only without give-up.
- Limits: offline; her column only; the realistic-user runner has no give-up action (a live run would need it wired); the same pilot limits as Q12 and Q13.

**2026-12-05 14:05: A16, give-up priced from 0 to 50 (offline from Q12 and Q13): whether asking beats quitting depends on what an unsolved task costs (no GPU)**
- Why: A15 used the paper's give-up value of 0, but leaving a task unsolved may cost something. Give-up is priced at −G paper units, swept over G = 0, 10, 20, 30, 40, 50 in planning and scoring (`PaperPriors.give_up_value`, default 0; `e6_give_up.py --penalties`). G = 50 (= C_ver) is her column without give-up, and every policy there reproduces its as-run utility. Each ask or repair rule is compared exactly with "test once, give up on a failure", the rule the planners turn into, on its own episodes. `experiments/2026-12-05_A16_give_up_penalty_sweep/results.md`.
- Each rule minus test-and-quit grows linearly with G (ask rules +0.08 to +0.12 per unit). Q13, always ask: −1.66, −0.08, +2.30 at G = 0, 20, 50 for human cost 0.5, and −5.51, −3.59, −0.71 at cost 5. Fixed escalation at cost 0.5: −2.98 [−6.88, −0.03] at G = 0 and +2.77 [+0.15, +5.58] at G = 50.
- Asking draws even with quitting at about G = 20–30 for human costs 0.5 and 1.3, about 40 at cost 3, and above 50 at cost 5 (Q13 point estimates; Q12 similar). Only the ends are resolved: quitting wins at G = 0 (and at cost 5 up to G = 10); fixed escalation wins at G = 50 for cost 0.5. Most of the range is not resolved with 36–39 problems.
- One-step VoI quits at the first failure up to G = 30 (20 at cost 0.5) and starts to try at 40. Her POMDP and `pomdp_rounds` leave the recording at most G values and are not scored there.
- Interpretation: E6 has no single answer to "does asking pay". It depends on what an unsolved task costs against a reviewed wrong answer, with a crossover near G = 20–30 when the human is cheap. Q12/Q13 (no give-up) and A15 (give-up at 0) are the two ends of this scale. The report should state G as an assumption or show E6 as a function of G.
- Limits: as A15 (offline, her column only, no live give-up, simulated user, pilot runs).

**2026-12-05 14:42: Repaired-code false-pass rate fixed; give-up wired into the E6 runner with a priced penalty (no GPU, no live run)**
- Fix (`repro/adapters/ask_rates.py`): 0.068 was measured on repairs of failing code, but the planner applied it to every repaired version, including repairs of passing code. Planning "repair, then test" then looked like a cheaper, cleaner test, so with give-up it wanted to repair passing first attempts (A15). Now 0.068 applies only to code made by repairing failing code; the first attempt and repairs of passing code keep her 0.281. The planner tracks this in its search state and in the real episode. Nothing forbids repairing passing code; it is just valued with the measured rate. A14's output is unchanged, and Q13's recorded `pomdp_rounds` decisions are all still reproduced.
- Effect (A16 regenerated; only `pomdp_rounds` rows changed): at G = 0 it now submits passing first attempts and quits at the first failure at human costs 1.3, 3 and 5 (21.55, 21.43, 21.46), like the other planners. At cost 3 it is scoreable up to G = 30.
- Wiring: `run.py evaluate --give-up-penalty G` (paper units; her column, E6 path). The planner gets give-up worth −G/5 in her units. Every policy gets the give-up action: fixed rules give up instead of submitting a visible failure, and always ask through `AlwaysAskGiveUp`, moved to `ask_policies.py`. The realistic-user runner ends the episode and records `gave_up`. `utility.json` charges −G on a give-up and records `give_up_penalty`. The manifest records the penalty and the priors. One G per run; a sweep is several runs.
- Tests: the E6 runner ends on give-up (and submits at G = 50); `evaluate` rejects a negative G and the paper columns, and scores every episode as 100·correct − 50 if submitted, −G if not, minus actions; the false-pass rate goes only to repairs of failing code; with give-up, a passing first attempt is submitted. Full `repro/tests` passes.
- For the live run: fixed rules need one run (rescore at every G offline, as A16). The planners need one run per G at which their policy changes; compute those G values before launching. The Modal launcher does not pass `--give-up-penalty` yet.

**2026-12-05 21:49: A18, E3b from R5's rule episodes: plain repair's fall with the attempt number is in which problems are left; repair after asking falls for another reason (no GPU)**
- Why: E3b (repair success by attempt number) on E1's full sets instead of the 39 to 68-problem pilots. Run folder `experiments/2026-12-05_A18_e3b_repair_by_round/`. Code: `repro/analysis/e3b_repair_rounds.py`.
- Method: from R5's exported rule episodes (G = 0), the k-th call on wrong code for three chains: plain repair (`fixed_retry`), repair after asking (`always_ask` episodes that asked) and fresh attempt (`fixed_resample`). Rates are pooled over calls, with 95% bootstrap over problems. Selection control: each round-k call is compared with round 1 of the same chain on the same task in the other repeats. Fresh attempts are the check, since a fresh attempt is a new draw for the same problem: against the first attempt in the other repeats, all six differences have intervals that include 0.
- Plain repair falls with the round: 18.0% → 5.0% → 2.9% on HumanEvalComm and 5.3% → 2.6% → 1.2% on `lcb_user`. On the same problems, round 2 minus round 1 is −0.8 [−3.2, +1.4] and +0.3 [−2.1, +2.7]; round 3 is −1.2 [−3.4, +0.7] and −1.1 [−3.1, +0.7]. The fall matches which problems reach later rounds. The intervals still allow a drop of about 3 points.
- Repair after asking on HumanEvalComm: 37.9% → 6.5% → 2.6%. On the same problems, round 2 is 6.0% against 23.7%, −17.6 [−24.3, −11.9], so not selection by problem. Either the first repair uses up what the answer adds, or a failed first repair picks out episodes whose answer did not help (the answer is fixed within an episode; the other repeats got other answers). This data cannot tell them apart. Either way, a second repair with the same answer is worth about a plain repair, as R5's `ask_later` (0.06) and A13 say. On LCB every rate is at most 7% and the same-problem drops are small.
- Also: the share of repairs that return code already tested grows from 19% (round 1) to 51% (round 3) on HumanEvalComm and from 18% to 42% on LCB. Repeating the same prompt fixes about 2 to 3%. Fresh attempts are far below repair on HumanEvalComm (5.6% vs 18.0%) and close on LCB (4.6% vs 5.3%). Repairing correct code that passed keeps it correct 95.8% (HumanEvalComm) and 86.6% (LCB) of the time. LCB post-release plain rates (4.1, 2.3, 1.2%) are at A4's level.
- Interpretation: for plain repair, a failed repair mostly tells you that you are on a problem repair rarely fixes. Round-indexed rates are right for a planner that cannot tell problems apart (R5: constant rates cost 3.1 [1.8, 4.5] utility at G = 25 on HumanEvalComm). A hidden "repairable" type with one rate per type (A11's two-type world) would be another way to model the same fall; not fitted here. E3c (attempt-dependent rates in the POMDP) is what R5 already runs.
- Limits: input R5 is `pilot`; one rule per chain; simulated user; many cells reported, so single borderline intervals are not read.

**2026-12-04 21:41: Handoff: repair success is the main open problem (no runs; needs an owner and a team decision)**
- Why (raised by Iris): E1 is code-ready but should not run yet. On its set (post-release LCB medium) a first repair fixes 4–6% of visible failures (A4; A7's folds 0.04–0.06), and later rounds less. Break-even for a repair is about 10% in `fast` (A6) and 4.5% at her costs (thread 4). Below it, every controller reduces to submit, test once or give up (A6, A7), so E1 would reproduce A6/A7 offline at GPU cost, and E3 (repair dynamics), E4 (restart) and E7 (PPO vs planning) would compare policies that all avoid repair. The 20:57 decision (do not draw conclusions from these recordings) applies to all of them, including the E7 plan at 21:35.
- What has been tried on post-release, all with the 32B: plain repair 4.8% (Q2); a hidden failing test as a hint −1.4 points; a simulated user's answers +1.0 (Q2); "the failing test may be a symptom, rethink" at most +2 (Q4); reasoning before code −0.5; 3 code-only rounds 5.8%; 3 rounds in one chat with reasoning 9.1% [3.8, 15.4], the best, not resolved (+3.4 [−1.8, +9.2], Q5; 14% of its repairs hit the 4,000-token limit). Prior work (thread 7, 12-03 19:28) reads LCB failures as wrong algorithms or misread constraints, which execution feedback does not fix.
- Where repair does work, same model and pipeline: pre-release LCB medium 15.5% plain, 20.9% with 3 rounds (Q6); LCB v2 / S*'s setting 17.5% for 2 rounds (Q7); HumanEvalComm 17.7% plain, 35.4% with the realistic user (Q9). Most of the pre-release gap is problems the model solves in another attempt (repairs there succeed about 40%, Q6), so fixability is per problem (A12). HumanEval+ and MBPP+ are prepared in the adapter (thread 4, 16:35) and never run.
- Research for whoever picks it up (none run):
  1. Prompt and scaffold on post-release: a larger token budget for `multi_reason_history` (it was cut off most often); feedback from more than one failing test; plan-then-code repair; repair from a fresh draw's idea rather than the failed code. Read the 2025–26 repair literature for LCB-type problems first.
  2. Problems within reach: pre-release LCB, LCB v2 (Q7) or HumanEval+ / MBPP+. Repair works there, but those problems likely predate the model (contamination); the post-release set was chosen to avoid that.
  3. A stronger or reasoning model. Departs from the paper's 32B baseline (E0 matched it), so E2's joint table loses its comparison with the paper.
- Decision rule (proposed, team to confirm): a setting is worth E1 if its first-repair rate, with CI, is above the break-even of the cost column being reported. If nothing on post-release clears it, choose among: (a) run E1 on a set where repair works and report contamination next to it, keeping post-release as the clean check; (b) change model; (c) keep post-release and report "repair does not pay; the controller's value is testing and giving up" as the E1 finding, which A6/A7 already show offline, so E1 on Modal becomes a confirmation run (small or skipped).
- Not affected: E6 (HumanEvalComm repair 17.7%, asking 35.4%, both above their break-evens) and E0.
- Docs: `PROJECT_PLAN.md` "Handoff: open work" (top row), E1 next step and E7 row updated.

**2026-12-05 21:50: Scope decision (Iris): E2, E5 and E7 mandatory, E8 optional (no runs)**
- Now that E1 has run (R5, thread 4, 21:10), the remaining experiments are: **E2** (joint table), **E5** (regime map with measured rates) and **E7** (PPO), all mandatory; **E8** (richer observations) optional, after those. E3, E4 and E6 unchanged; E1's ablations and HumanEvalComm set cover parts of them.
- Each mandatory item was defined before E1 and has to be redefined on E1's task sets (HumanEvalComm, `lcb_user`). Open per item, not decided here:
  - E2: which problems; whether the paper's controllers and the heuristics can be scored from R5's first attempts (3 repeats per task) or need new calls.
  - E5: which costs to sweep; rules can be rescored offline from R5's tape (their actions do not depend on costs), planners cannot wherever they take actions the tape does not contain.
  - E7: PPO trained in E1's fitted model per fold and price; scored offline on R5's tape or live. The 12-04 plan (21:35, A7's recordings) stays as a pipeline check.
- Docs: `PROJECT_PLAN.md` (scope line above the Experiments table; E1, E2, E5, E7, E8 status cells; Handoff table rewritten, the 12-04 repair item marked superseded by R5; Next steps 2 and 3), `README.md` Next row.

**2026-12-05 23:17: A19, E7 convergence check: PPO with default settings does not reach the POMDP, and more steps do not help; timing of training vs planning (local CPU, no GPU)**
- Why: the check written into the E7 plan (12-04 21:35) before any PPO run, and Iris's question how fast PPO is. Run folder `experiments/2026-12-05_A19_e7_ppo_convergence/`. A7's fold-0 fits, `fast`, belief, by-round rates, RESAMPLE on, MaskablePPO defaults; 3 seeds at 200k and 1 at 1M, in-model on 20,000 episodes. Added `lcb_pre` because on the plan's `lcb_post` every sensible policy is the same ("test, give up on a failure").
- **Fails.** `lcb_post`: 2 of 3 seeds at 200k and the 1M run match the POMDP; seed 1 learns "submit untested", −3.08 [−3.10, −3.05]. `lcb_pre`: all four runs (200k × 3, 1M) learn "submit untested", −3.82 [−4.24, −3.39] against the POMDP, which tests and then repairs or resamples (74.6% correct vs 61.9%). More steps do not fix it. Likely cause, not tested: the gain from testing first is about 0.04 per episode after the 1/R reward scaling, small against the return's spread, and the test's cost comes before its benefit. Candidates: entropy bonus, larger rollouts, reward scale; tune on training folds only (12-04 plan).
- **Timing (Apple M5 Pro, sequential):** PPO trains at about 5,100 steps/s (200k in 39–40 s, 1M in 185–188 s); a PPO decision takes 0.11 ms. Her POMDP with an empty search cache (new controller per episode, new `cold_planning` in `repro/rl/train_ppo.py`, its cache is per instance) takes 1.2–1.4 ms per episode (0.4–0.6 ms per decision); warm cache 0.008 ms. 40 s of PPO training is the planning time of about 30,000 cold POMDP episodes.
- Reading for E7: on these models the POMDP is optimal in its own model with no training and about 1 ms per episode, and default PPO does not find the multi-step policy at all. Before E7 is redefined on E1's model (21:50 entry), PPO needs tuning that passes this check; otherwise E7 reports "default PPO fails where planning succeeds", which is a weaker comparison. In-model only; one fold, one column.

**2026-12-06 11:30: A20, best of 2 repairs against 2 fresh tries (no new model calls)**
- Why: one more way to raise the repair rate before justifying it in the report. Same 104 failed post-release tries as A2 (39 problems). Repair is Q2 `none` with its 2 samples per try, fresh is the problem's 2 other first tries from F1, strict label. Run folder `experiments/2026-12-06_A20_best_of_two_repair/`.
- Results: one sample repair 4.8% against fresh 2.9%, +1.9 [-2.1, +6.2]. Best of 2 repair 7.7% against fresh 3.8%, +3.8 [-3.0, +10.7]. Neither is resolved. Choosing the better sample needs the answer key, so this is an upper bound for an agent.
- Checks: one-sample rates match A2 and Q2. 3 hand-computed tests pass. The first inline version gave the same rates; its one-sample interval was [-2.4, +6.2] because both comparisons shared one random stream.
- Status `pilot`, no audit.

**2026-12-06 21:18: A22 (E2, joint table) and A23 (E5, regime map) from R5's tape: the POMDP is never below the best fixed rule at any price, beats it on HumanEvalComm where calls are cheap and quitting is dear, and ties on LCB; the paper's controllers lose for lack of repair and ask (no model calls)**
- Why: E2 and E5 were made mandatory on 12-05 (21:50) and redefined on E1's task sets. Both are computed from R5 without new calls. R5's tape (every model call, visible-test result and grade) was copied read-only from `fr-results` to `repro/data/e1/r5_tape/` (gitignored, 151 MB). Code: `repro/analysis/cost_replay.py` (scores any method at any cost point) and `cost_tables.py`. Run folders `experiments/2026-12-06_A22_e2_joint_table/`, `2026-12-06_A23_e5_regime_map/`.
- Method:
  - **Rules:** rescored exactly, since their actions do not depend on costs. Added `give_up_now` (−G). Without it, at C_ver 90 and G = 0 the planners "beat" every rule only by quitting.
  - **Tara's POMDP and one-step VoI:** replanned at each price with the fold's rates and walked through the tape. A call the tape lacks makes the episode bounded, not scored.
  - **The paper's heuristics and Bayesian controllers** (A1's port): on each task's 3 first attempts, one per repeat, rotated so each episode starts from its own; "generate" takes the next one. Syntax and visible tests are the critics; the prior and likelihoods are fitted on the other folds, and give-up is worth −G (a new default-0 argument in `bayes_controllers.py`).
  - **Comparator:** the best fixed rule, cross-fitted as in R5. Strict label, bootstrap over problems.
- Check: at R5's costs the replay reproduces every R5 planner episode, 16,182 on HumanEvalComm and 4,770 on LCB, actions and utility, with 0 mismatched.
- **E2** (Tara's column, paper fast, paper slow; G = 0, 25, 50), POMDP minus best fixed rule:
  - HumanEvalComm: +1.7 [0.9, 2.5] at Tara's G = 25 (R5), +2.4 [1.3, 3.6] and +2.9 [1.1, 4.7] at paper fast G = 0 and 25, and 0 or unresolved elsewhere.
  - LCB, and its post-release 103 problems: 0 at every setting.
  - The paper's greedy and 3-step DP are never above the POMDP. At Tara's column, HumanEvalComm G = 25, they are −6.2 [−7.8, −4.7] and −6.7 [−8.2, −5.2]. Their only recovery is a new draw, which fixes about 6% of HumanEvalComm failures against 18% for repair and 38% after asking (A18).
  - The paper's baselines that verify twice or more need a verifier E1 does not have; they are reported, not compared.
- **E5** (C_ver 5 to 90 × C_gen 1 to 20, at each G): the POMDP is above the best fixed rule in 5, 9 and 10 of 28 cells on HumanEvalComm (G = 0, 25, 50), and in none on LCB. It is below in none of the 168 cells.
  - On HumanEvalComm the gain sits at C_gen 1 to 4.5 with C_ver up to about 50 to 70, and grows with G (up to +5.6 at G = 50).
  - On LCB the winner is always a rule that does not repair: submit untested when submitting is cheap or quitting dear, test once in between, give up at C_ver ≥ 70 with G = 0.
  - Unscored cells, from planners leaving the tape, are all at C_gen = 1: one per G on HumanEvalComm, 3 to 6 per G on LCB.
- Interpretation: the planner's value shows only where its extra actions work (repair and ask on HumanEvalComm). Where they do not (LCB), it reduces to the right simple rule at every price, without being told which. The paper's Bayesian controllers plan over a smaller action set, and that set, not the planning, is what loses.
- Limits: inputs `pilot` (R5 unaudited, Tara's confirmation pending); the paper's methods use other repeats as new candidates (the paper's LCB convention); human price, test and rollback fixed in E5; many cells, so read the pattern, not single cells.

**2026-12-06 21:26: A21 and A24, E7 on E1's model: PPO selected by its own return reaches the POMDP on 1 of 3 seeds and beats every fixed rule on all 3 (in-model, one setting; local CPU)**
- **Why A19 failed** (A21, exploratory, A7's `lcb_pre` model): after a failed test, default PPO gives up 60 to 80% of the time and values the state at about 0, where the POMDP repairs. With random actions after a test, testing first is worth 0.136 against 0.569 for submitting untested, so PPO learns to submit before it learns what to do after a test. sb3's default discount 0.99 also shrinks the POMDP's advantage by a quarter; E1's utility is undiscounted. Entropy bonus or discount 1.0 alone at 200k steps did not help; discount 1.0 + entropy 0.05 at 1M did (one seed). Chosen while looking at PPO − POMDP, so A21 is diagnosis, not selection.
- **Protocol for E7 (Iris, 12-06):** maximise PPO's own return. Discount 1.0 (the objective). Grid: entropy {0, 0.01, 0.05} × steps {200k, 1M} × seeds {0, 1, 2}, other settings sb3 defaults. Select the grid point with the highest mean PPO utility over seeds in the training fold's model; E1's planners not run before the selection is written. Then compare on new episodes. Written in `repro/rl/train_e1_ppo.py` before the run. (Iris asked whether the objective has a 0.9 discount: no; no planner, scorer or document in the repository discounts.)
- **E1's model as an environment** (`repro/rl/e1_env.py`): hidden (first version correct, current version correct), R5's per-fold rates (by repair round, after the ask, repair of passing code, fresh attempt, false-pass rate by kind of code), her costs, give-up at −G, legal actions and belief from `AllActionsController`. Checks (`repro/tests/test_e1_env.py`, 8): legality equals the controller's, the planner's belief is calibrated at submission on both sets, utility equals `all_actions.utility`, `test_only` matches its closed form, the POMDP is at least as good as every rule. In-model it reproduces R5's pattern (POMDP = `test_only` at G = 0 and on `lcb_user`; above every rule on HumanEvalComm at G = 25).
- **A24, HumanEvalComm fold 0, G = 25, belief:** every run at 200k learns `test_only` (16.42). Selected entropy 0.05 at 1M (mean 18.49; seeds 18.44, 17.87, 19.15). On new episodes: PPO 18.44, 17.76, 19.27 against the POMDP 19.27 (seed 2 takes the POMDP's actions; seeds 0 and 1 −0.84 [−1.14, −0.53] and −1.51 [−1.74, −1.28]); best rule 16.53 (`fixed_escalation`), `test_only` 16.48. Training: 3,024 CPU-seconds for the grid (one 1M run 3 to 6 minutes); the POMDP played the 20,000 episodes in 2.0 s.
- Reading: in its own model, tuned PPO learns most of what planning gets (2.0 of the POMDP's 2.8 points over `test_only` on average) and sometimes all of it, at a cost of minutes of training against seconds of planning; seed variance is large. In-model only (the POMDP is near-optimal there by construction).
- Check (21:40): the POMDP searched to the end of the budget instead of 5 deep takes the same action in all 20,000 comparison episodes (HumanEvalComm G = 25 and 50, `lcb_user` G = 25, fold 0), so it is the exact optimum of the model PPO trains in; in-model PPO can only tie it. PPO trained in the fitted model also inherits the model's errors on held-out tasks, so beating the POMDP would need PPO to learn from real episodes (model-free), not the fit. Framing decision open (Iris).
- Next (not run): the other 29 settings (2 sets × 5 folds × 3 G; at G = 0 and on `lcb_user` the target is `test_only`), the `history` observation, and the held-out comparison: R5's episodes record each version's kind, correctness and visible result but not code fingerprints, so an offline replay of PPO needs the tape (on Modal) or a live run.

---

**2026-12-06 22:54: A25, saved-run evaluation and measured fixed-rule cost analysis (local CPU, no model calls)**
- Rechecked R5's 130,794 exported rows: zero invariant failures for coverage, paired starts, fold exclusions, fit counts, input hashes, costs and utility. Raw model tapes, code and grade caches are absent from GitHub; code-level regrading and call provenance remain unavailable. No tasks, folds, rates or source runs changed.
- Recomputed equal-problem-weight policy tables and paired intervals, with 10,000 problem bootstrap draws, seed 238. Six primary utility comparisons also have Bonferroni-adjusted intervals. HumanEvalComm at G = 25: POMDP minus the cross-fitted best fixed rule is +1.666 [0.858, 2.505], adjusted [0.606, 2.811]; its correctness gain is unresolved. G = 50 is unresolved; G = 0 and all LiveCodeBench primary comparisons are exact ties.
- Latest main advanced to `7ea3f53` during review. A22/E2 and A23/E5 now have committed replay aggregates: their complete JSON summaries, including intervals, were reproduced exactly into `eval/latest_tables/`. E2 has no off-tape outcomes; A23 has 151 fully scored POMDP cells and 17 bounded cells. Grid intervals are exploratory and unadjusted; point winners are best among scored methods, not proven global winners. The earlier six-rule-only cost sweep remains a separate diagnostic.
- E7: A19 has eight auditable older-model PPO runs. The latest log describes newer A21/A24 PPO pilots but the reviewed main snapshot lacks their code/run files, so those numbers were not independently verified.
- Additional checks after the new upstream code: 15 passed, 2 skipped (some are rechecks of existing tests). Native source runs remain unchanged. Our evaluation uses A25 to avoid the concurrently used A20/A24 IDs.
- Reran repair-by-round and matched-problem analyses from R5. Preserved Q13's interrupted coverage (17,235 of 18,396 planned episodes) and its complete-case limitations in supplemental tables.
- Tests: 348 reproduction tests passed, 16 skipped; original suite 126 passed, 10 Docker checks skipped. One old integration test now skips when its pinned LiveCodeBench snapshot is absent instead of trying a dataset download. Original tests use unittest; reproduction tests use pytest.
- Results, figures, hashes, environment and commands: `experiments/2026-12-06_A25_saved_run_evaluation/`. Reproduction guide: `repro/EVALUATION.md`. Analysis source: `7e9cd70`. Status pilot pending team review and the unavailable raw-tape audit; no completed-run or source-run status was changed.

## Thread 7: ASK (human help, E6)

Scope: everything about the ask action: hint sources, the simulated user, measuring and
fitting hint dynamics, and later the C_human sweeps. Code in `repro/ask/`, run IDs
`Q<n>`. Integration choices: `INTEGRATION.md` I16 and section 4.

**2026-12-02 21:45: Q1, hint pilot smoke**
- Why: Tara's controller has default priors under which an ask raises repair success 0.40 → ~0.54 (`helpful_repair` 0.65, `misleading_repair` 0.20, `human_reliability` 0.75; placeholders until measured, since her fitter does not estimate them). If hints do not help on our problems, E6 gives "never ask". So measure first.
- Read HumanEvalComm (Wu and Fard, TOSEM 2025) in full; what we copy and why, and the tradeoffs vs a simulated user on LCB: `repro/ask/HINT_PILOT_SPEC.md`. Main things taken: an LLM user answering from privileged information with their evaluator prompt and 1–3 rating; no user call when the model asked nothing (their "false recovery" was 30–40% for several models); one question round; Okanagan's ask-after-code order; Good Question Rate not trusted.
- Design: F1's failed first attempts (32B) on the post-release problems that fail public and hidden tests, 104 attempts, 39 problems. Repairs with the adapter's prompt under `none`, `test_hint` (one hidden failing test, the shortest), `clarify` (model must ask; simulated user who knows the same test answers), `clarify_optional` (model may say `NO_QUESTIONS`; HumanEvalComm's setting). The hint test is excluded from grading in every condition. Decision rule written before the 32B run (spec section 4).
- Smoke, 7B Ollama, 4 problems: runs end to end. 0/4 repairs succeed in every condition (7B fixing 32B failures). The 7B ignored most hints (same code as `none` in 3/4 under `test_hint`). It asked 0/4 when asking was optional, which is why `clarify` forces questions (in our setting the controller decides to ask; the model only words the questions). The user kept the format 4/4, put no code in answers, and rated all question sets 3, including generic ones (HumanEvalComm's inflation). `pytest repro/tests`: 55 pass.
- Next: the 32B pilot on Modal, `modal run --detach repro/modal/ask_pilot.py --pool repro/experiments/2026-12-02_Q1_hint_pilot_smoke_7b/eval/pool.jsonl` (about 1,700 calls, roughly an hour on one A100). Not launched.

**2026-12-02 23:55: Q3, HumanEvalComm protocol on the 32B**
- Why: before modeling ASK, check whether the 32B ever chooses to ask under the published protocol, on HumanEvalComm and on our LCB problems. Also aligns our code with HumanEvalComm's actual code, not just the paper.
- Read their code at commit 794a91f (`external/human-eval-comm`, gitignored; no license, so the data stays out of our repo). Ported to `repro/ask/humanevalcomm.py`: round-1 and evaluator prompts from `config.yaml`, their routing rule (a response that starts with a code block is code, anything else goes to the evaluator), their evaluator regexes (missing field = empty string), the second round as a chat continuation with `PROMPT_2ND_ROUND`, the fallback to round-1 code, their HumanEval runner and their metrics. The ported runner matches theirs on 492 runs; `repro/tests/test_humanevalcomm.py` checks prompts and regex functions against the clone.
- Found in their code: (1) `ORIGINAL_PROMPT_START_0` has no `{problem}` slot, so the original-HumanEval prompt is sent without the problem; we append it. (2) HumanEval/32's tests are never executed by their runner (always 0); kept. (3) Open models are decoded greedily with `max_length=512` including the prompt; we use 512 new tokens, as the paper states. (4) The original descriptions go through the same multi-round flow, with a code-only prompt.
- Deviation: the evaluator is the same 32B (no OpenAI key), at their temperature 1.0.
- Result: the 32B asked real questions on 3/775 HumanEvalComm descriptions and 0/412 LCB items (original, 30/50/90% of the statement removed). Their communication rate reads 0.5% and 0–1.9%; the rest are code answers cut off at 512 tokens, which their routing sends to the evaluator. Pass@1 87.2% on original HumanEval vs 34.6% on the paper's 762 modified descriptions; LCB 26.2% original, 22.3/13.6/1.9% with 30/50/90% removed. Details: Q3 `results.md`.
- Consequence for E6: the model will not ask on its own, so ASK must be the controller's decision with forced question writing (Q2's `clarify`), and a model-initiated variant (Q2's `clarify_hec`) is close to plain repair.
- Launch note: the first launch (`modal run --detach`, 22:20) was cancelled for both Q2 and Q3 at 22:25 with no rows for Q3, most likely through the local launcher; relaunched via `modal deploy` and `Function.spawn`, which does not depend on a local process.

**2026-12-03 00:20: Q2, hint pilot on the 32B**
- Why: measure what an ask buys during recovery before E6 uses Tara's default hint priors. Pilot v2: the simulated user is HumanEvalComm's evaluator verbatim (T = 1.0, their parsing and routing), and `clarify_optional` is replaced by `clarify_hec` (their protocol at the repair step).
- Run: Q1's pool (104 failed attempts, 39 problems) × `none`, `test_hint`, `clarify`, `clarify_hec` × 2 samples = 832 repairs on one A100.
- Result: repair success 4.8% [1.4, 9.4] for `none`, 3.4% for `test_hint` (difference −1.4 [−4.6, +1.4]), 5.8% for `clarify` (+1.0 [−2.8, +4.9]), 2.9% for `clarify_hec` (−1.9 [−5.6, +1.4]). No hint helps, and on these LCB problems the CIs exclude the roughly +14 points that Tara's default priors give. The model changes its code for the hint (173/208 differ from `none`) but fixes even the shown test only 24% of the time: the attempts fail on the algorithm. Under `clarify_hec` it never asked (0/208). The user rarely passed on the expected output (at most 45/208 answers).
- Decision (rule from the spec): E6 on intact LCB gives "never ask". Also, repair success without a hint on this pool (4.8%) is far below the controller's default prior of 0.40.
- Next, not started: whether a hint helps where information is actually missing (LCB with words removed, Q3's sets, with forced questions and the removed text as the user's knowledge); and fitting repair rates for the controller from the recovery runs instead of 0.40.

**2026-12-03 01:50: why no hint helped (wording and prior work); Q4 launched**
- Our repair prompt says only that the public tests failed, shows the first failing test and says "Fix the code"; it never says hidden tests exist or that the approach may be wrong, so it invites a local patch (about 12% of repairs return the code unchanged; the shown test is fixed 24% of the time though 198/208 hint tests fail on a wrong answer). The simulated user, with HumanEvalComm's evaluator prompt, talks about requirements, not the bug. HumanEvalComm's round-1 prompt puts code first, and `clarify_hec` never says a knowledgeable user is available.
- Prior work (sources in Q2 `results.md`, section "Interpretation"): Olausson et al. (ICLR 2024) raised GPT-4 repair success from 33.3% to 52.6% with programmers' written diagnoses of what the code does wrong, and call raw error messages (what our `test_hint` is) low-signal. ClarifyGPT and TiCoder decide when to ask outside the model (disagreement between sampled solutions; generated tests shown to the user), as our controller does.
- Conclusion: Q2 shows that counterexamples and requirement answers do not fix these attempts under a fix-this-test prompt, not that help cannot.
- Next step (Iris, running): Q4, `repro/experiments/2026-12-03_Q4_ask_wording_32b/`. Same 104 attempts and seeds as Q2; conditions `deeper` and `test_hint_deeper` (repair prompt plus a paragraph: the failing test may be a symptom, hidden tests exist, rethink the approach), `clarify_hec_user` (`clarify_hec` plus "a user who knows exactly how the solution must behave ... is available"), `okanagan` (HumanEvalComm's Okanagan question prompt, `NO_QUESTIONS` allowed, on the repair context). Compared against Q2's `none` and `test_hint` rows (same seeds). Launched on Modal 01:45 via deploy + spawn. A diagnostic hint (Olausson-style) needs a correct solution to diagnose from; not started.

**2026-12-03 02:35: Q4, wording checks**
- Same 104 attempts and seeds as Q2; four new conditions, compared with Q2's rows. Run folder: `repro/experiments/2026-12-03_Q4_ask_wording_32b/`.
- Asking depends on how the choice is structured, not on the user's availability: adding "a user who knows exactly how the solution must behave ... is available" to HumanEvalComm's code-or-ask prompt gave 0/208 questions; Okanagan's separate "ask or NO_QUESTIONS" step gave 90/208 (43%).
- Asking still does not help: `okanagan` 4.3% vs `none` 4.8% (−0.5 [−2.9, +2.0]); answers contained the expected output in 11/90.
- The "deeper problems" paragraph helps a little at most: `deeper` +1.4 [−2.4, +5.7] vs `none`; `test_hint_deeper` +3.4 [+0.5, +6.5] vs `test_hint` but +1.9 [−0.5, +4.8] vs `none` (it mostly cancels the test hint's −1.4; one interval excluding 0 among seven comparisons is weak evidence). Unchanged-code repairs fall from 26 to 11.
- Conclusion for E6: no wording tried raises repair success by more than about 2 points; the +14 from Tara's default priors is outside every CI on LCB. Asking can be elicited with a dedicated question step, but on intact LCB it does not pay.

**2026-12-03 16:25: Q5, reasoning and memory in repair (launched)**
- Why: every repair prompt in R3, Q2 and Q4 says "output ONLY code" and shows only the latest code; Q2/Q4 never tested reasoning or memory. If debugging cannot be made to work, E1/E7 compare policies that barely differ (thread 4, 16:30). Megha's finding that a fresh try after a wrong one rarely works agrees with F1: 1.9% on these 39 problems.
- Design: Q2's 104 attempts × 2 samples. `reason` (one repair, explain why the code fails, then code) vs Q2's `none`; `multi_none` (up to 3 code-only, memoryless repairs, stop on public pass: Tara's loop) vs `none`; `multi_reason_history` (the same 3 rounds as one chat with reasoning) vs `multi_none`. Round 1 shares Q2's seeds. Success graded as in Q2 (hint test excluded). Code: `repro/ask/hint_pilot.py` (`run_rounds`), tests in `repro/tests/test_ask_pilot.py` (84 pass).
- Read before results: an improvement counts if its 95% CI over problems excludes 0. Three new comparisons, so one excluding 0 by a small margin is weak evidence.
- Run folder `repro/experiments/2026-12-03_Q5_debug_reasoning_32b/`; Modal call `fc-01M8Z6T15EPQ2KCW3811XKN2AJ`, launched 16:21.

**2026-12-03 19:25: Q5, results**
- Finished 18:02 (1 h 41 min on one A100). 624 rows, no failed requests, pool identical to Q2's. Details: Q5 `results.md`.
- Repair success (208 repairs each, CIs over 39 problems): `none` (Q2) 4.8% [1.4, 9.4]; `reason` 4.3% (−0.5 [−4.3, +3.3] vs `none`); `multi_none` 5.8% (+1.0 [−1.0, +3.4]); `multi_reason_history` 9.1% [3.8, 15.4] (+3.4 [−1.8, +9.2] vs `multi_none`, +4.3 [−0.9, +10.1] vs `none`; 10 problems solved vs 6).
- By the rule written at launch, nothing is resolved. Reasoning alone does nothing; extra memoryless rounds mostly repeat themselves (118/563 unchanged); reasoning with memory is the best condition in Q2–Q5, with its gain in round 2, but its CIs include 0.
- 14% of `multi_reason_history` repairs hit the 4,000-token limit (vs 2–3% elsewhere), which works against it.
- Consequence: on post-release LCB, repair stays at 5–9% under every prompt tried, far from the controller's default prior of 0.40. If the team adopts a repair prompt for E1, `multi_reason_history` is the candidate (it does no harm and may help), but the larger gain should come from problems within the model's reach (EvalPlus, thread 4 16:35), not the wording.

**2026-12-03 19:28: Prior work on repair with Qwen-class 32B models (no runs)**
- "On the Limits of Execution Traces for Repairing Assertion Failures in LLM-Generated Code" (arXiv 2611.09212), Qwen2.5-Instruct 7B–72B, 175 LCB problems: after a 5-repair loop fails, 6 fresh samples fix 6.5% of the remaining tasks, execution-trace repair 4.9%, all-trace 4.5%; the 32B repairs 8 of 109. Even judged on public tests only, traces give no gain on LCB (28.5% vs 27.8%). Their reading: LCB failures are wrong algorithms or misread constraints, not implementation slips; with hidden-test failures a repair loop should resample. On HumanEval the same loop fixes about half of the residual failures. Unchanged resubmissions 23–28% without traces. This matches R3/Q2/Q4/Q5 (repair 4–9%, 12–21% unchanged).
- "How Many Tries Does It Take?" (arXiv 2604.10508): on HumanEval/MBPP, prompt-only self-repair adds +5 to +30 points (Qwen3-32B +4.9 HumanEval, +17.5 MBPP), most of it in the first two rounds; chain-of-thought repair adds up to +5.5 points for capable models; logic (assertion) errors are the hardest to fix (~45%). On 50 LCB problems, Qwen3-32B goes 8% to 10%.
- Debugging Decay Index (Sci. Rep. 2025): repair effectiveness decays roughly exponentially per attempt; a fresh start (clear the history, restart from the problem) at the predicted point beats continued repair for all six models tested. So the "fresh try after a wrong one does not work" premise is not general: on our pool, a fresh sample is 1.9% [0.0, 4.6] vs repair 4.8% [1.4, 9.4], not resolved.
- Reasoning-tuned 32B models on LCB: DeepSeek-R1-Distill-Qwen-32B 57.2% pass@1 and QwQ-32B 63.4% vs Qwen2.5-Coder-32B-Instruct 31.4% (model cards; different LCB windows). They emit long chains of thought (R1 evaluated at 32k tokens), and switching the model breaks the paper replication, which uses Qwen2.5-Coder-32B.

**2026-12-03 19:40: Model ladder; prior work on QwQ repairing itself (no runs)**
- Stronger open model with an early cutoff: QwQ-32B-Preview (released 2024-11-28, Apache 2.0, base Qwen2.5-32B): 50.0% on LCB 2024-08..11 vs about 31% for Qwen2.5-Coder-32B (Qwen blog; Qwen2.5-Max blog). 10 of our 103 post-release problems (2024-11-16 and 11-23) predate it; dropping them leaves 93 problems released after both. Not worth it: Qwen2.5-72B 31.1, Llama-3.1-405B 30.2, DeepSeek-V2.5 29.2 on that window. Coder-7B/14B dropped (Iris): on post-release LCB they would only add zeros.
- QwQ self-repair, prior work is thin: S* (arXiv 2502.14382), LCB v4 medium (2024-08..11, before QwQ-Preview's release), best of 8 with oracle selection: 72.6 to 74.2 after 2 rounds of public-test debugging. In their main table the repairs for reasoning models were written by GPT-4o-mini, not by the model itself, so that table is not self-repair. "Think Twice" (arXiv 2503.19855): QwQ-32B (final) re-answering with its previous answer, no test feedback: LCB 63.0, 64.7, 65.2, 66.0 over 4 rounds, about 8% of its failures fixed over 3 extra rounds. Reasoning models gain a few points from repair; their gain is in the first attempt.
- Same paper (S*), Qwen2.5-Coder-32B with 2 rounds of self-debugging on LCB v2 (2023-05..2024-05, before its release): 47.4 to 59.5, so about 23% of failures fixed, against ~5% on our post-release pool. Either repair works much better on problems the model may have seen, or the difficulty mix differs (v2 includes easy). Testable with a Q2-style repair pilot on F1's failed attempts on the 162 pre-release problems.

**2026-12-03 19:45: Q6, repair on problems released before the model (launched)**
- Why: tests the S* explanation above. Both pools are LCB medium, so difficulty level is held fixed; the only planned difference is the release date relative to Qwen2.5-Coder-32B (2024-11-12).
- Pool: F1's first attempts that fail a public test and some hidden test, on medium problems dated on or before 2024-11-12. 158 attempts from 68 problems (2023-05-27 to 2024-11-02), against Q2's 104 from 39. Hidden pass of the failed code: 26 at 0, 80 under half, 52 at half or more.
- Conditions, 2 samples each, Qwen2.5-Coder-32B only, same prompts, seeds and grading as Q2/Q5: `none` (one code-only repair) and `multi_none` (up to 3 memoryless code-only repairs). `multi_reason_history` left out to keep cost near $3; the run is resumable if we want it.
- Read before results: primary comparison is Q6 `none` vs Q2 `none` (4.8%), secondary Q6 `multi_none` vs Q5 `multi_none` (5.8%). Different problem sets, so the difference gets an unpaired bootstrap over problems (each pool resampled separately, B = 1000). "Seen problems repair better" counts only if the 95% CI excludes 0. Even then, release date is not proof of contamination: older problems may be easier within the medium label, and the pool keeps only the seen problems the model still got wrong.
- Code: `repro/ask/hint_pilot.py` `pool --released-after "" --released-until 2024-11-12`. Run folder `repro/experiments/2026-12-03_Q6_repair_seen_32b/`; Modal call `fc-01M8ZJFYQY94FMFSFJA61SXWGQ`, launched 19:45.
- Token limit check: most truncations in Q2/Q5 are the model repeating itself, not long reasoning (`none` 9 of 9 truncated calls, `multi_none` 16 of 16, `multi_reason_history` 65 of 74), and no truncated repair succeeded. A higher limit would not help; a repetition penalty might lift `multi_reason_history` toward its untruncated rate (12.3%, 19/154). S* used a lower limit than us: its self-hosted models run through `dspy.LM` with no `max_tokens`, so DSPy 2.6.2's default of 1,000 tokens applies (SkyThought `test-time-scaling/evaluate_multiprocess.py`).

**2026-12-03 19:57: Q7, S*'s self-debugging setting on LCB v2 (launched)**
- Why: Q6 holds difficulty fixed; Q7 copies S*'s problem set, so we can check whether we reproduce their 23% of failures fixed at all. If we do, the gap with Q2/Q5 comes from the problems, not our pipeline.
- Data: LCB v2 = `test.jsonl` + `test2.jsonl` (2023-05-07 to 2024-05-25). Our pipeline is LeetCode-only, so 235 of S*'s 511 problems (79 easy, 113 medium, 43 hard). New option `generate.py --lcb-version v2` selects by release file; a date cutoff would add one problem from a later release.
- Step 1: first attempts with F1's prompt and decoding, 3 per problem, `modal run --detach repro/modal/lcb_baseline.py::run --n 235 --difficulty all --lcb-version v2 --out /results/lcb_v2_32b_modal`, app `ap-uw9jbS4AFAzcXWp3BtMYLG`, launched 19:57.
- Step 2 (after step 1): pool of attempts that fail a public test (`hint_pilot pool --difficulty all --released-after ""`), repaired with `multi_reason_history` (closest to S*: full history, asked to reason why the code fails, stop on public pass) and `multi_none`, 1 sample each. Our rounds go up to 3; we report round 2 for S*.
- Read before results: the main number is accuracy over all attempts after 2 rounds, (correct first attempts + repaired) / attempts, against S*'s 47.4 → 59.5 (23% of failures fixed), with 95% CIs over problems, overall and per difficulty. Reproduced if S*'s 23% lies inside our CI for the fraction of failures fixed. Differences from S*: LeetCode only, our prompts instead of DSPy's, 4,000 tokens instead of 1,000, success graded on hidden tests minus the hint test.
- Run folder `repro/experiments/2026-12-03_Q7_sstar_v2_selfdebug_32b/`.

**2026-12-03 20:46: Q6, results**
- Done by 20:41; 632 rows, no failed requests. Details: Q6 `results.md`.
- Repair success on pre-release medium problems (316 repairs each, 68 problems): `none` 15.5% [8.9, 23.5] vs Q2's 4.8%, difference +10.7 [+2.4, +19.7]; `multi_none` 20.9% [13.3, 30.1] vs Q5's 5.8%, difference +15.1 [+6.1, +24.3]. Both CIs exclude 0, so by the rule written at launch, repair works better on problems released before the model. Extra memoryless rounds also help here (+5.4 [+2.3, +9.4] over `none`), unlike post-release (+1.0 [-1.0, +3.4]).
- Most of the gap is which problems end up in the pool. 27 of the 68 pre-release problems are ones F1 solved in another of its 3 attempts, against 4 of 39 post-release; repairs on those succeed about 40% of the time (33/84 for `none`). On problems F1 never solved, pre-release is still higher (`none` 16/232 vs 7/196) but on small counts. This does not separate "seen" from "easier".
- 20:50, fresh-attempt baseline from F1's other 2 attempts on the same problems (strict label, corrected 21:02): 15.5% on the pre-release pool, 2.9% on the post-release pool. So on both pools a single repair does about as well as simply sampling again (15.5% vs 15.5%; 4.8% vs 2.9%). "Repair works better on pre-release problems" means these problems are more solvable, not that the model debugs better on them. Repair vs resampling at equal numbers of calls: thread 6, A4.

**2026-12-03 20:46: Q7, step 1 done, step 2 launched**
- First attempts: 705 records, 235 problems, no failed or truncated requests. Correct: 71.8% overall; easy 96.6% (237), medium 70.5% (339), hard 29.5% (129). Well above S*'s 47.4, which includes 276 AtCoder and Codeforces problems we leave out, so the starting points are not comparable; the fraction of failures fixed is the number to compare.
- Pool: 148 attempts from 72 problems (7 easy, 79 medium, 62 hard attempts), built with `hint_pilot pool --difficulty all --released-after ""`. Repairs launched 20:45: `multi_reason_history` and `multi_none`, 1 sample each, Modal call `fc-01M8ZNYNHWZSBW1619KAEG26JN`, out `/results/ask_q7_v2_32b`.

**2026-12-03 21:02: Correction, fresh-attempt rate on the post-release pool**
- The 1.9% [0.0, 4.6] quoted at thread 4 (Q2 entry), 16:25 (Q5) and 19:28 averaged all 3 F1 attempts per pool attempt, including the failed attempt itself, which is wrong by construction. Using only the other 2 attempts: 2.9% (strict label); 3.8% on hidden tests only. Repair without help (4.8%) is still not distinguishable from a fresh attempt. The conclusions of those entries do not change; "regenerating is worse than repairing" (Q2 entry) was never resolved and should read "about the same".

**2026-12-03 21:25: Note on this file**
- At 21:16 the uncommitted edits to tracked files since commit `0531116` (19:55) were reverted outside this log's workflow: this file, `repro/lcb/generate.py`, `repro/run/lcb_pipeline.sh`, `repro/modal/lcb_baseline.py`, `repro/ask/hint_pilot.py`. The entries 19:57 to 21:02 above and the 19:45 token-limit line were restored from the edits as written; the 21:05 analysis entry was replaced by thread 6, A4. Q7's `code.diff` records the code it ran with.

**2026-12-04 02:30: Decision, E6 runs on HumanEvalComm; task files and the Q8 pilot built (no GPU runs)**
- Decision (team, 12-03; `INTEGRATION.md` I17): ask is studied on HumanEvalComm's damaged descriptions of the HumanEval problems, with humanevalplus's visible tests, the EvalPlus suite as hidden tests, and the original description as the simulated user's answer (Tara's `human_hint`). The state and actions are the same as on LCB. LCB post-release stays the main setting. Rejected: asking on intact LCB (nothing to clarify, Q1–Q4), a damaged LCB of our own (not comparable, another dataset), and one dataset per action (no shared state). Why, the papers read (Ambig-SWE, Pareto-Dominant Clarification on Qwen2.5-Coder-7B + HEC, When Does Feedback Help?, ConvCodeWorld, ClarifyCoder, and others) and the contamination evidence: `repro/ask/HEC_SPEC.md`.
- Task files: `repro.adapters.run prepare --dataset humanevalcomm` (`repro/adapters/humanevalcomm_tasks.py`). One task per (problem, description) including the intact `original`: 157 problems, 680 train / 219 eval tasks. The split is by problem and identical to humanevalplus (118 / 39); a test checks this. Variants that hide the function name use `candidate` in their tests, so no test reveals the name; for those, the hint adds one line telling the agent to keep the name. HumanEvalComm has no license, so the files are built locally into `repro/data/` (now gitignored).
- Fix to `evalplus_tasks.py`: the split used to be drawn after the timed reference check, so a slow machine could drop a problem and reshuffle train/eval. HumanEval/59 (1.7 s today, over 2.5 s in the earlier build) did exactly that: 156 → 157 problems, and the humanevalplus split is now 118 / 39 instead of 117 / 39. The split is now drawn over the problems that build, and the reference check only removes problems from their side. No run used the old humanevalplus split.
- Q8 pilot (`repro/ask/hec_pilot.py`, Modal `ask_pilot.py::hec_main`), train split only, pre-registered in `HEC_SPEC.md` section 5. It uses Tara's agent prompts and decoding and her visible-feedback format. For each first attempt that fails its visible tests, it runs three paired repairs: `none`, `ask` (with the user's answer) and `fresh` (resample). The 2×2 is (original vs damaged description) × (none vs ask); on the original description the answer is a placebo. Every cell is stratified by whether the model solves the intact problem, with a cluster bootstrap over problems. The decision rule: ask pays if the CI of ask − none on damaged descriptions lies above 6.5 points (A4).
- Smoke (local 7B, 3 problems, 17 tasks, `/tmp`, not a run folder): runs end to end with no errors. At T = 0.2 a fresh attempt often returns the same code, so `fresh` is a weak baseline (noted in the spec). `pytest repro/tests`: 109 passed (new: `test_humanevalcomm_tasks.py`, `test_hec_pilot.py`).
- Next: Q8 on Modal (one A100, about an hour), waiting for approval.

**2026-12-04 14:30: Q8, results: the user's answer helps, far above the bar (train split)**
- Launched 02:36, approved. The first launch (02:32) was cancelled when the local `modal run` process was killed; relaunched in its own session. All 2,040 (task, sample) rows succeeded with no errors; 9 of 1,722 repairs hit the 1024-token limit. Run folder `repro/experiments/2026-12-04_Q8_hec_ask_train_32b/`.
- Decision rule (pre-registered): **above the bar.** On failed damaged-description attempts (552 attempts, 82 problems), repair success is 18.3% [12.7, 25.2] without the answer and 64.9% [54.8, 75.8] with it, a gain of +46.6 [36.5, 57.1] against a bar of 6.5.
- By stratum: +55.0 [44.6, 65.2] when the model solves the intact problem (69 problems), +16.5 [4.7, 31.5] when it does not (13). By damage type: incomplete 1p +66.1 (3.1% → 69.3%), ambiguous 1a +43.2, inconsistent 1c +5.1 [−7.7, 23.1] (the visible tests already settle most inconsistencies).
- End to end on damaged descriptions, with at most one repair: 62.0% correct with plain repair vs 77.3% with the answer (first attempt alone 56.0%).
- For Tara's model (train): `repair_success` 0.18, `helpful_repair` 0.65. Her defaults are 0.40 and 0.65: the hint default matches here, and measured plain repair is about half the default.
- Limits:
  - The answer is a best case (the full original description, always delivered).
  - The placebo cell (intact descriptions) has only 22 attempts on 8 problems, because the model rarely fails an intact description; it is not interpretable.
  - `fresh` is weak at T = 0.2 (2.2%).
  - HumanEval is contaminated, though the beyond-reach gain argues against pure recall.
- Contrast with LCB (Q2, Q4): there no help moved repair by more than about 2 points. Ask pays when information is missing and not otherwise, as the literature predicted. Next for E6: sweep `human_reliability` and C_human with these rates, and compare the controllers on the 39 eval problems.

**2026-12-04 14:40: Q8 used the wrong temperature; rerun needed**
- Q8 decoded at T = 0.2 / 1024 tokens because the adapter gives every assert dataset Tara's default. The LCB runs (E0–E5 through the adapter) and Q2–Q7 use T = 0.7 / 4000, so Q8's rates cannot be compared with theirs. Its weak `fresh` baseline (2.2%) is a symptom.
- Fix: `DECODING_BY_BENCHMARK` in `repro/adapters/run.py` gives HumanEvalComm the LCB decoding, both in `collect`/`evaluate` (E6) and in `hec_pilot` (now `hec_pilot_v2`, decoding recorded per row). Tara's MBPP, fixtures and EvalPlus keep 0.2. Tests pass.
- The rerun must write to a new Modal output path; otherwise the resume logic skips the rows done at 0.2.
- Also: `repro/INTEGRATION.md` section 4 had been deleted in the working copy (96 lines, probably overwritten from an open editor tab). Restored from `25cd7d3`.

**2026-12-04 14:50: What Q8 means for the project (team summary, no runs)**
- Q8 asked: when a coding task is missing information, does the user's answer make repair work? Yes, by a lot: 18% → 65% of failed attempts fixed (+47; about +15 end to end). On LCB, where nothing is missing, no help did anything (Q1–Q4). So ask is a real, priced action, but only where there is something to ask. A controller should never ask on LCB and should ask after a failed test on HumanEvalComm.
- The gain tracks what is missing (incomplete +66, ambiguous +43, inconsistent +5) and is smaller on problems the model cannot solve even when the description is intact (+16.5 vs +55).
- **For Tara:**
  - Measured `helpful_repair` 0.65 matches her default.
  - Measured `repair_success` is 0.18 here and 0.05–0.16 on LCB, against her default 0.40. Plugging in the measured rate is the next step for the LCB experiments too.
- **Caveats:**
  - T = 0.2 by mistake.
  - The simulated user hands over the whole description, a best case.
  - HumanEval is contaminated.
  - The placebo cell is too small.
- **Next:**
  - Q9 (running): T = 0.7, plus a realistic user who answers only the agent's questions. Its number replaces Q8's.
  - Then E6: Tara's controllers on the 39 eval problems with Q9's rates, sweeping user reliability and the cost of asking (simulator only, no GPU).
- Full write-up: Q8 `results.md`, sections "What it means for the project" and "Next".

**2026-12-04 14:31: Q9, Q8 rerun at T = 0.7 with a realistic user (launched)**
- Concern raised: the user's help in Q8 may be too strong, so a controller that pays 1.3 per ask would ask after every visible failure. Cost arithmetic with Q8's rates, in Tara's units (+10 / −10, ask 1.3):
  - Asking after a visible failure is worth 20 × 0.466 − 1.3 = +8.0 with a perfect user, and +5.8 at her default `human_reliability` 0.75.
  - It stops paying above a human cost of about 7–9.
  - It would still ask at most once per episode, and only after a visible failure (28% of Q8's first attempts); on LCB, never.
  - End to end the gain is +15 points (62.0 → 77.3%), similar to Ambig-SWE (+21) and ConvCodeWorld (+15).
  - The part that is too generous is the simulated user, which hands over the whole description unasked.
- New condition `ask_q` (`hec_pilot_v2`), pre-registered in `HEC_SPEC.md` section 5 as the decision condition, with `ask` as the ceiling. The agent writes clarifying questions with the LCB pilots' forced-ask prompt. The simulated user (32B, T = 1.0, HumanEvalComm's evaluator prompt, as in Q2–Q4) sees the original description and answers only those questions. The questions and answers go into Tara's repair as the hint. Local 7B smoke: works; the 7B user broke the answer format in 2 of 5 replies (the 32B user did so 0 times in Q2 and Q4).
- Launched 14:31, Modal app `ap-HbqrK1clfXd15fvaHm675J`, out `/results/ask_hec_q9_t07_32b` (new path, so nothing is resumed from Q8). Run folder `repro/experiments/2026-12-04_Q9_hec_ask_train_t07_32b/`. At 14:41: 260 / 2,040 rows, no errors, all at T = 0.7 / 4000; user format OK in 62 of 65 answers.

**2026-12-04 15:06: Q7, results: consistent with S*, and resampling does as well as self-debugging**
- Repairs had finished on Modal on 12-03 but were never downloaded; pulled now. 296 trajectories, no failed requests; the Modal pool is byte-identical to the local one.
- Analysis `repro/analysis/sstar_compare.py` regrades every round's code strictly (public AND all hidden tests; the hint pilot's own summary leaves one hidden test out). The denominator is all 206 strict failures among the 705 first attempts, as in S*'s 47.4 → 59.5.
- Pre-registered check: after 2 rounds, `multi_reason_history` fixes 17.5% [11.5, 24.2] of failures. S*'s 23% is inside the interval, near its top, so the result is **consistent with S*, not a confirmation**. Plain repair: 13.1% [7.5, 19.5], which excludes 23%.
- A fresh attempt at the same number of calls (the problem's other first attempts) does as well: 14.1% vs 12.6% after one round, 20.9% vs 17.5% after two. Not resolved either way; same finding as A4.
- Reasoning with history vs plain repair after 2 rounds: +6.1 points [−1.2, +13.3] on the 148 repaired attempts, not resolved. The summary's +8.8 [1.4, 15.9] is after 3 rounds and on the lenient label.
- By difficulty (2 rounds, reasoning with history, % of failures fixed): medium 21.9 [12.6, 31.7], hard 10.8 [3.8, 18.0], easy 8 failures only.
- What it settles: with the same model, prompts and grader, repair works on these 2023–24 problems and not on post-release ones (Q2: 4.8%). So our pipeline is not the reason for the low repair rates; the problems are. It does not separate "seen in training" from "easier".
- Corrections:
  - The 12-03 20:46 entry's 71.8% first-attempt rate is the hidden-only label; strict is 70.8%.
  - One attempt (`3376_p0`) has a timing-dependent grade.
  - 31 of 148 reasoning-with-history final calls hit the 4,000-token limit, which may understate that condition.
- Run folder `repro/experiments/2026-12-03_Q7_sstar_v2_selfdebug_32b/` (status pilot).

**2026-12-04 15:06: E0 marked done**
- E0, the replication of the paper's baseline, is done: F1 regraded with the shared grader. It matches the paper's fitted prior exactly (0.4839 vs 0.484); γ_syn, γ_test and the three comparable Table 7 deltas are inside our 95% CIs. Megha Prasad audited the numbers against the saved outputs on 12-03, and they match. Known difference, reported and not explained: P(public pass | correct) 0.991 [0.980, 0.996] vs the paper's 0.956.
- F1's folder status stays `pilot` in `config.json`. Its generation ran from code that was untracked at the time (no commit to record), and `new_experiment --check` does not allow `final` for such runs. The numbers are the ones the report uses.

**2026-12-04 15:12: What Q7 means for repair, and how prior work gets its controller's numbers**
- S*-style self-debugging is not a lead on post-release problems. It fixes 17.5% of failures on S*'s 2023–24 problems and 4.8% on post-release ones (Q2); our best post-release prompt reached 9.1% (Q5, not established). Even on S*'s problems a fresh attempt does as well.
  - Q7 tested only S*'s debugging part, not its full method (many samples, then a pick using tests the model writes itself). That selection step belongs with E4 (RESAMPLE), not with repair.
- Repair works when the repair prompt brings new information: Q8, the original description, 18% → 65% (wrong temperature, rerun as Q9); Olausson et al., human diagnoses; ConvCodeWorld, expert feedback. It fails when the model only re-reads its own failure.
  - For the controllers: self-debugging is weak on unseen problems (E1 measures it), restarting competes with it (E4), and asking pays off when the description is the cause (E6, after Q9).
- How the papers in `papers/` get the numbers their controller or policy uses. None fits a controller to the agent's unscripted behavior:
  - Counted from a frozen model under a scripted procedure: Papamarkou et al. (2606.24453) estimate the prior, critic likelihoods and p01/p10 by counting outcomes on calibration runs (3 patches per problem, then a fixed refinement loop), with add-one smoothing and a 75/25 split. Evaluation replays the controller over the saved pool. The Debugging Decay Index (2506.18403) fits an exponential decay to fixed debugging loops, then tests fresh starts as an intervention.
  - Controlled interventions: Ask Early, Ask Late (2605.07937) injects ground-truth clarifications at chosen points to measure value against timing. CLEAT (2610.12655) estimates the value of asking from paired rollouts (ask vs proceed from the same history). HumanEvalComm damages descriptions on purpose.
  - No fitting; the LLM reasons about its own beliefs with an LLM-simulated user: Dong et al. (2601.06407), REVOIR (2609.37588; its internal user model differs from the simulator on purpose).
  - Policies trained with RL against simulated users: CollabLLM, InfoPO, PROUR, CLEAT. These were read from abstracts only.
  - Unscripted behavior appears only as a diagnostic, and it is poor: in 300 unscripted sessions no frontier model asks inside the window that works (Ask Early, Ask Late); Qwen3-Coder never asks (Ambig-SWE).
- Why: rates logged from the agent's own choices are conditional on when it chose them (selection bias). To fit each action's effect, the action has to be applied in states where a policy might consider it, including ones a sensible policy would skip. Papamarkou's p10 needs repairs of correct code; Tara's collector (`src/collect_training.py`) repairs every visible failure up to 3 times and adds "calibration probes" on visible-passing code for the same reason.
- Where we stand: we already follow the first two kinds of design. Tara's E1 collection is the scripted kind; Q2/Q5/Q7/Q8 are controlled interventions (every condition on the same failures).
  - Gaps: her collector has no ASK or RESAMPLE, so those rates come from our pilots (Q9's realistic-user condition for ASK, the fresh-attempt comparisons for RESAMPLE).
  - Her model uses one repair rate for every round, which averages over attempt number while the decay paper and Q5/Q7 show later rounds add little; that is E3(c).

**2026-12-04 15:22: Q9, results: a realistic user's answers pay, by about a third of the ceiling**
- Finished; 2,040 rows, all ok, all at T = 0.7 / 4,000. Same split manifest as Q8 (sha256 `a666935a…`). Outputs downloaded to `repro/experiments/2026-12-04_Q9_hec_ask_train_t07_32b/`.
- On the 537 failed damaged-description attempts (86 problems), same failure for every condition:
  - plain repair 17.7% [12.8, 23.8];
  - realistic user (`ask_q`) 35.4% [28.9, 43.0];
  - whole description (`ask`) 67.0% [56.9, 77.8];
  - fresh attempt 4.3% [2.4, 6.6].
- **Pre-registered decision: `ask_q − none` = +17.7 [11.5, 24.3], above the 6.5-point bar.** The realistic user keeps about a third of the ceiling's gain (+49.3).
- Within reach +20.3 [12.6, 28.6], beyond reach +8.9 [2.2, 17.8]. Largest gains on incomplete descriptions (1p +34, 2cp +32), smallest on ambiguous + inconsistent (2ac +4).
- End to end on damaged descriptions: 55.8% first attempt; 61.4% with plain repair; 67.0% with `ask_q`; 77.1% with `ask`.
- Q8 vs Q9: plain repair 18.3 vs 17.7, whole description 64.9 vs 67.0. The T = 0.2 mistake did not change Q8's conclusion.
- Leak check: 40% of user answers are flagged `answer_has_code`. I read them: inline examples from the original description (e.g. "`count_up_to(0)` should return `[]`"), no implementations in any of the 218.
- Cost: +2.2 per ask after a visible failure at Tara's human cost 1.3; break-even about 3.5 [2.3, 4.9]. At a human cost of 5 the controller should not ask, which answers the 14:31 worry that it would always ask.
- For Tara's `Priors`: P(fixed after asking) = 0.354 already includes bad answers. Use `helpful_repair` 0.354 with `human_reliability` 1, or 0.405 with her defaults; 0.354 with 0.75 would count unreliability twice. `summary.json`'s note said otherwise; fixed in `hec_pilot.py`.
- Restart is the worst recovery on HumanEvalComm (4.3%) but matches repair on LCB (Q7): the best action depends on why the attempt failed.
- Caveats: the user is the same model and sees the original description (optimistic); placebo cell 20 attempts (asking on intact descriptions is untested); first-attempt failures only; HumanEval is likely in the training data.
- Updated: README (Q9 row), `PROJECT_PLAN.md` (coverage row, next steps 5–6), `INTEGRATION.md` section 4, `HEC_SPEC.md` status.

**2026-12-04 15:25: Q9's 35.4% is optimistic; E6 must sweep it; open question: a different model as the user?**
- Why optimistic:
  - The simulated user is shown the original description, the exact spec with its worked examples. It looks answers up and often quotes examples ("`count_up_to(0)` should return `[]`"), which are close to test cases. A real user answers from memory: they may not have thought about the case, may answer vaguely, or may be wrong.
  - The user is the same model as the coder (Qwen2.5-Coder-32B). It always answers, at length (median 408 characters), never misreads a question the way a person would, and may phrase things in a form the coder finds easy to use. Same-model errors could also cut the other way (shared misunderstandings).
  - Prior work finds over-helpful simulators overstate gains (FallibleUser; Ask Precisely, Assume Wisely). Size of the bias for us: unmeasured.
- Checks on the Q9 trajectories (by the simulated user's own question rating, so not independent):
  - Good questions (229): `ask_q` +29.7 points over plain repair. Fair (261): +10.3. Rated "no questions" (47): +0.0.
  - In those 47 the agent did ask reasonable questions, but the user returned empty answers ("[no answers provided]"): a failure of the simulated user, 8.8% of asks.
  - The gain tracks question quality, which fits real information transfer rather than a leak. HumanEvalComm's own manual check of its user (gpt-3.5-turbo) found the opposite failure, "false recovery": the user hands over the missing information when no question was asked, up to 41% for some models (`papers/2406.00215.txt`, Table 6). We did not see that here.
- How much slack: at Tara's human cost 1.3, asking pays iff P(fixed after asking) − 0.177 > 1.3 / 20, i.e. above 24.2%. We measured 35.4%, so a real user could be about a third less useful and asking would still pay at that cost. The general break-even is P(fixed after asking) = 0.177 + C_human / 20. At C_human 3.5 our optimistic user only breaks even.
- **Sweep concern (for E6):** do not plug 0.354 in as a fixed number. Sweep P(fixed after asking) from 0.354 down to 0.177 (an answer that adds nothing) jointly with C_human (0 to about 5, against C_ver). Report the region where the controller asks. A conclusion that holds only near 0.354 is a statement about our simulator, not about users. In Tara's `Priors` this is `helpful_repair` with `human_reliability` 1, or `human_reliability` swept with `misleading_repair` = 0.177.
- **Open question: do we need a different model as the user?** Not decided. Options:
  - (a) A different model family as the user, as HumanEvalComm (gpt-3.5-turbo) and Pareto-Dominant Clarification (GPT-4o-mini) do. Breaks the same-model coupling, but still sees the original description, so still optimistic about knowledge. Cost: an API key and a few dollars for the 537 asks, or another model on Modal (GPU credits).
  - (b) A degraded user from the same model: prompted to answer partly, vaguely or sometimes wrongly, or answers dropped at random. Maps directly onto `human_reliability` and makes the sweep's lower end measured rather than assumed. Same compute as Q9's `ask_q` step.
  - (c) A small human check: team members answer about 30 of the agent's questions blind, from memory of the original description, and we compare repair success with their answers vs the simulator's. The only option that measures realism, and the one HumanEvalComm used to validate its user. No GPU beyond 30 repairs.
  - Suggested order: run the E6 sweep first. If the controller's decision is the same over the whole swept range, a different user changes nothing and (a) is optional. If it flips inside the range, do (c), then (b), to locate where real users fall. Each new user run is a train-split pilot like Q9 and needs a go-ahead for Modal credits.

**2026-12-04 16:37: A5, E6 cost sweep: the user-realism question matters at Tara's default cost**
- Tara's `Controller` (unchanged), with Q9's damaged-description rates: initial correct 0.558, false pass 0.280, plain repair 0.177. Swept P(fixed after asking) from 0.177 to 0.354 (plus 0.45–0.670) against the human cost (0 to 6). No model calls; runs in under a second (`repro/analysis/e6_cost_sweep.py`, run folder `repro/experiments/2026-12-04_A5_e6_cost_sweep/`).
- Largest human cost at which it still asks after a visible failure: 3.5 at the simulated user's 0.354, falling roughly linearly to 0 at 0.177. With one repair (what Q9 measured), the POMDP, the one-step controller and the formula 20 × (p − 0.177) agree to the 0.1 grid step.
- At Tara's default cost 1.3 it asks if P(fixed after asking) is above about 0.24–0.26. The simulated user's 0.354 clears that; a real user giving less than about half its gain would not. **So the "different user model" question matters for human costs between about 0.3 and 4, including 1.3.** Outside that band the decision is the same for every user in the range.
- With her default 3 repairs, the POMDP sometimes repairs first and asks later (asks after a failed repair up to cost 5.0 at 0.354). Her model, like her runner, keeps the answer for every later repair; Q9 measured the success rate of the first repair after asking only.
- It never asks before testing (55.8% of first attempts are correct).
- Option to ask, worth per episode at cost 1.3 with one repair: +0.71 at 0.354, +2.73 with the whole description. This matches Q9's +2.2 per ask × 32% of episodes that fail visibly.
- Consequence for the open question of 15:25: E6 cannot skip user realism if it reports Tara's default cost. Cheapest next step is option (c), about 30 of the agent's questions answered by us blind, which needs only about 30 repair calls. Alternatively, report E6 as a threshold curve (asks iff cost < 20 × (P(fixed after asking) − 0.177)) and state where real users would need to fall.

**2026-12-04 16:40: A5 follow-ups: E6 decision needed; realistic-user extension for the runner**
- Framing: Tara's controller and runner are the baseline we build on, not ground truth. The points below are where we extend it (realistic user, attempt-dependent repair rates, sweeps), in wrappers under `repro/` so her `src/` stays runnable as the reference.
- Clarification to 16:37: "repairs first and asks later" is intended controller behavior. Her runner (`src/run_real.py`) keeps the answer in every later repair prompt, as her model does. What is unmeasured is a rate: her model uses the first-repair-after-asking rate (0.354) for the 2nd and 3rd repairs too, and Q9 measured only the first.
- Her runner's `ask` hands over `human_hint`, which on HumanEvalComm is the whole original description, matching Q8's whole-description condition (0.670). To run E6 with Q9's realistic user (0.354) as well, we add a realistic-user `ask` wrapper in `repro/adapters/` (like `resample.py`; `src/` unchanged) and report both.
- **Decision needed (team), recorded in `PROJECT_PLAN.md` next step 5.** To report E6 at Tara's default human cost, either:
  - (a) the human check: we answer about 30 of the agent's questions blind, then about 30 repairs on Modal (small, needs a go-ahead). Stronger claim.
  - (b) report E6 as a threshold curve, asks iff C_human < 20 × (P(fixed after asking) − 0.177), and state how helpful real users would need to be. No new run, weaker claim.

**2026-12-04 16:50: Realistic-user ASK wrapper for E6 (built, not yet wired into the CLI)**
- `repro/adapters/realistic_user.py`: Tara's `run_trajectory` with one branch changed. On `ask`:
  - the agent writes clarifying questions from the description it sees, its current code and that code's visible-test feedback;
  - a second agent, the simulated user, answers from the original description with HumanEvalComm's evaluator prompt;
  - the questions and answers become `simulated_human_hint` for every later repair, where her runner puts `human_hint`.
- This is Q9's `ask_q` protocol. `realistic_hint` moved here from `repro/ask/hec_pilot.py`, which now imports it, so Q9 and E6 share one implementation.
- No reliability draw: bad answers come from the user model itself. Use Q9's measured rate as `helpful_repair` = `misleading_repair` = 0.354.
- Tests (`repro/tests/test_realistic_user.py`, no model calls):
  - identical to her runner when no ask is taken;
  - the agent asks from what it sees (damaged description, current code, its feedback), and the user sees the original;
  - the first repair has no hint, and every repair after the ask gets the same hint;
  - ask seeds stay apart from repair seeds.
  - `pytest repro/tests`: 136 pass.
- Not done yet: an `--ask-user {hint,realistic}` option in `repro/adapters/run.py evaluate`, plus building the user agent (same model at T = 1.0, as Q9). `run.py` has uncommitted E4 edits by a teammate (RESAMPLE dispatch), so the CLI hookup waits until those are committed, to avoid conflicting changes. Combining RESAMPLE and the realistic user in one run is also not supported yet.

**2026-12-04 16:53: Q7 regrade is load-dependent on problem 2849 (audit, no GPU)**
- Reran `repro.analysis.sstar_compare` on a copy of the run folder. Pool, trajectories and summary are byte-identical. In `regraded_rounds.json`, 5 plain-repair rounds of `2849_p0` (rounds 1–3) and `2849_p1` (rounds 2–3) flipped from fail to pass, so this problem's grade depends on timing, like `3376_p0`.
- The pre-registered number does not move: `multi_reason_history` after 2 rounds is still 17.5% [11.5, 24.2]. What moves: plain repair after 2 rounds, 13.1% [7.5, 19.5] → 14.1% [8.1, 20.6] (still excludes 23%); reasoning with history minus plain repair, +6.1 [−1.2, +13.3] → +4.7 [−3.5, +12.3] (still not resolved). Hard problems, plain repair: 7.5% → 9.7%.
- No conclusion changes. Report plain repair as about 13–14%, and treat the reasoning-vs-plain difference as unresolved in either grading.

**2026-12-04 16:57: Realistic user wired into `run.py evaluate`**
- New `evaluate` options:
  - `--ask-user {hint,realistic}`: default `hint` is her runner unchanged; `realistic` uses `repro/adapters/realistic_user.py`, with the user built as the same model at T = 1.0 (as Q9).
  - `--ask-success P`: sets `helpful_repair` = `misleading_repair` = P. It also allows ASK with `--fitted-model`, where it was off because her fitter does not estimate hint rates. Origin recorded via `--ask-success-source`.
  - `--ask-price`: the ASK price in paper units.
  - All recorded in the manifest under `ask`.
- `paper_utility` had no price for ASK, so any evaluated episode that asked would have failed when computing utility. ASK is now priced at 5 × `--human-cost` in the `tara` column, the same ×5 scaling as her other costs; `fast` / `slow` need an explicit `--ask-price`.
- On tasks whose hint is not HumanEvalComm's, the simulated user knows the hint text (it knows the original description on HumanEvalComm, unchanged).
- `--ask-user realistic` with the RESAMPLE policies exits with an error (not combined yet).
- Tests: end-to-end `evaluate --ask-user realistic` on the fixtures with stub models (manifest, priors, ask event, priced utility); refusal with RESAMPLE policies. `pytest repro/tests`: 139 pass. `src/` unchanged.
- E6 command shape (eval split, needs GPU and a go-ahead): `evaluate --tasks-dir repro/data/humanevalcomm_tasks --ask-user realistic --ask-success 0.354 --ask-success-source "Q9 train ask_q" --human-cost <c> --policies fixed_retry fixed_escalation one_step_voi pomdp ...`, at the human costs A5 marks (about 0.5, 1.3, 3, 5). Repeat with `--ask-user hint --ask-success 0.670` for the whole-description condition.

**2026-12-04 17:00: Realistic user is now the default ASK user**
- `evaluate --ask-user` defaults to `realistic`; `--ask-user hint` switches back to her runner's `human_hint` (the whole original description on HumanEvalComm). This supersedes "default `hint`" in the 16:57 entry.
- The user model is built only when the tasks have hints. On LCB nothing changes, and the manifest records `none (no hints)`.
- The realistic user and the RESAMPLE policies still don't combine. On tasks with hints, `evaluate` exits and asks for `--ask-user hint`; LCB RESAMPLE runs are unaffected. `test_resample.py`'s fixtures run now passes `--ask-user hint`.
- Set `--ask-success` with the realistic user (0.354, Q9 train). Without it the controller plans with her default hint priors (0.65 / 0.20 / 0.75), which describe a different user.
- New test: `--ask-user hint` runs her runner and builds no user model.

**2026-12-04 17:07: `hint` is the default ASK user again; ASK experiments must pass `--ask-user realistic`; audit corrections (no GPU)**
- Reverses 17:00: `evaluate --ask-user` defaults to `hint` (her runner unchanged). **ASK experiments (E6) pass `--ask-user realistic --ask-success 0.354`.** The rule is in `repro/AGENTS.md`, the `--ask-user` help text and the `run.py` docstring, and `evaluate` prints a warning when `hint` runs on tasks with hints and asking allowed. The resample check from 17:00 now applies only with `--ask-user realistic`.
- Audit (12-04, 16:53 and later), what changed:
  - **The realistic user's ask was under-priced.** The agent's question-writing call is a model call (0.9 in Tara's units) and was not counted. `evaluate --ask-user realistic` now adds it to the controller's planning cost (`human_cost` + `debug_cost`) and to the utility (ASK price + one `model_call`); the manifest records `planning_cost` and `question_call_included`. Corrected numbers at human cost 1.3: +1.3 per ask after a visible failure (was +2.2 at 15:22); break-even human cost 2.6 [1.4, 4.0] (was 3.5); asking pays above P(fixed after asking) 0.287 (was 0.242 at 15:25; 0.24–0.26 at 16:37). A5's thresholds all drop by 0.9 for the realistic user; its option value at 1.3 is +0.43 (1 repair) / +0.90 (3), was +0.71 / +1.19. The whole-description user has no question call and is unchanged. This narrows the margin, so the user-realism question matters more. Updated: Q9 and A5 results, README, `PROJECT_PLAN.md` step 5, `INTEGRATION.md`.
  - "E6 can't run yet" was already fixed at 16:57 (`paper_utility` ASK price, `evaluate --ask-user realistic`).
  - Q7 regrade: confirmed by a second regrade, which also flips `3411_p0` round 3 (`multi_none`). Six plain-repair rounds differ, no reasoning-with-history round. Q7 results updated; second regrade saved as `eval/*_rerun_1204.json`.
  - Asking on intact descriptions is untested (20-attempt placebo cell; the controller cannot tell damaged from intact). Already a Q9 caveat. E6's eval split includes the original descriptions, so it will show what the controller does there, but it plans with the damaged-description rate.
  - Timestamps: entries first labeled 15:30, 15:35, 16:45, 16:55, 17:10, 17:25 and 17:35 were ahead of the clock. Relabeled 15:22, 15:25, 16:37, 16:40, 16:50, 16:57 and 17:00 (from commit and file times; 15:22/15:25 were in the 15:28 commit), and references updated. The 16:53 audit entry was moved into time order.
- `pytest repro/tests`: 140 pass. `src/` unchanged.

**2026-12-04 17:19: E6 launcher and the always-ask baseline (code only, no GPU)**
- `always_ask` (`repro/adapters/ask_policies.py`): test; submit on a public pass; on a visible failure ask once, then repair like `fixed_retry`. With `fixed_retry` (never ask) and her `fixed_escalation` (ask after a failed repair), E6 now has the three baselines in `PROJECT_PLAN.md`. Without hints it is `fixed_retry`; `evaluate` exits if it is requested while ASK is not allowed.
- It runs through `repro/adapters/realistic_user.run_trajectory`, which now also has `user_mode="hint"`: her ask branch copied exactly (reliability draw, `human_hint`), so `always_ask` also runs with the whole-description user. Test: in hint mode the trace equals her runner's, including an ask.
- `repro/modal/recovery.py::e6_main`: sends the local HumanEvalComm task files (gzipped, as `ask_pilot.py::hec_main`), then runs `evaluate` on the 219 eval tasks (39 problems) once per human cost (default 0.5, 1.3, 3, 5), with `--repeats 3`, the realistic user (`--ask-success 0.354`) and the five policies above, and `summarize_real.py` per run. `--priors` has no default, so a launch cannot fall back to Tara's default priors without saying so.
- Checked without GPU: the exact `evaluate` command it builds runs locally on the real task files up to the first model call (manifest: realistic user, planning cost 2.2 at human cost 1.3, price 11.0 paper units, 5 policies, 3 repeats). `pytest repro/tests`: 145 pass. `src/` unchanged.
- Still blocking E6: the controller cannot yet be given Q9's measured rates (`--fitted-model` needs a HumanEvalComm collect and fit; `--allow-assumed-priors` is her defaults: initial correct 0.3, plain repair 0.4, false pass 0.4, vs Q9's 0.558 / 0.177 / 0.280).
- Precision (from Q9's train trajectories, resampled at eval size, 3 repeats): ask − plain repair is resolved (+17.5 [6.5, 29.8] points), but even the largest policy contrast, always vs never ask, is not resolved in utility (+0.36 [−0.23, +1.07] per episode at human cost 1.3). E6 should report when each controller asks and A5's threshold curve, not a ranking of controllers by utility.
- Updated: `HEC_SPEC.md` new section 5b (how to run E6, the blocker, what 39 problems can show), `INTEGRATION.md` (E6 setup), README (A5 row, Q7 grading note, Next row), `PROJECT_PLAN.md` step 5.

**2026-12-04 21:40: E6 live: measured priors, Q11 smoke (passed), Q12 full run launched (running)**
- The blocker from 17:19 is resolved (code committed in `4b8d7da`):
  - `repro/ask/hec_priors.py` writes the rates the controller plans with, measured on Q9's train trajectories (damaged descriptions, Beta(1,1)): first-try correct 0.557 (940 / 1,686), false pass 0.281 (209 / 746), plain repair 0.178 (95 / 537). The file carries the counts, the split hash, the decoding and the train task ids. `preserve_correct` stays at Tara's 0.95 (unmeasured).
  - `evaluate --measured-priors <file>` (`repro/adapters/run.py`) uses them and labels trajectories `TRAIN_MEASURED`. It exits if the split, manifest hash, model or decoding differ, or if any eval task is in the file's train ids. It cannot be combined with `--fitted-model` or `--allow-assumed-priors`.
  - `repro/modal/recovery.py::e6_main` takes `--measured-priors` (exactly one of it and `--priors`).
  - Tests: `repro/tests/test_measured_priors.py` (17, including Q9's counts and an end-to-end `evaluate` with stub models).
- Q11, smoke, `repro/experiments/2026-12-04_Q11_e6_hec_eval_smoke_32b/`: first 12 eval tasks (3 problems), 1 repeat, human costs 1.3 and 3.
  - Both runs complete, 0 task errors, all trajectories `TRAIN_MEASURED`, asks answered by the simulated user and priced (11.0 and 19.5 paper units).
  - The planners ask as predicted on the 2 visible failures: both at 1.3; at 3 the POMDP asks and one-step VoI does not (A11: one-step stops at 2.6, the POMDP at about 4.0).
  - **Generation is not reproducible across runs with the same seeds:** 10 of 12 first attempts are the same code in the two cost runs. Policies within a run share the first attempt, so within-run differences are paired; across human costs, pair by problem only.
  - 3 problems: no number in it is a result.
- Q12, full run, `repro/experiments/2026-12-04_Q12_e6_hec_eval_32b/`, **running**, launched 21:30: 219 eval tasks × 5 policies × 3 repeats × human costs 0.5, 1.3, 3, 5, realistic user, `--ask-success 0.354`, 32 workers. Output on the Modal volume `fr-results`, `e6_hec_eval_q12_32b/`. What will be reported and what counts was written in its `results.md` before any result. How to finish it: same file.
- `repro/analysis/e6_live.py` (new): `extract` turns the raw `evaluate` folders into one row per episode without task text (the raw trajectories contain HumanEvalComm's descriptions and are about 22 KB per episode, so they stay on the volume); `summarize` gives, per human cost and for damaged / original descriptions, correctness, utility, asks and repairs with bootstrap intervals over problems, paired differences, how often each policy asks, and how reproducible episodes are across the cost runs. Tests: `repro/tests/test_e6_live.py` (5). Run on Q11's output.
- Modal: the installed client 1.5.1 is rejected by the workspace's image builder version; runs used client 1.7.0 from a separate venv. The image was rebuilt (vLLM still 0.34.0; other packages unpinned, so they may differ from Q9's image). Sandbox Python on Modal is 3.12.
- Updated: `HEC_SPEC.md` section 5b.
- `pytest repro/tests`: 288 pass (includes other sessions' uncommitted tests). `new_experiment --check`: 31 run folders ok.

**2026-12-05 01:20: Q12, E6 live on the HumanEvalComm eval split: results (pilot), two problems with the run, and why the planners lose to a fixed rule**
- Run folder `repro/experiments/2026-12-04_Q12_e6_hec_eval_32b/`. 219 eval tasks (39 problems) × 5 policies × 3 repeats × human costs 0.5, 1.3, 3, 5; realistic user; priors measured on train (Q9). 12,503 finished episodes.
- **Problem 1, task errors.** 19, 18, 19, 11 of 219 tasks per cost stopped with `Repair revisited a non-original version; unsupported belief history` (the runner raises when a repair returns code an earlier repair produced; `evaluate` then drops the rest of the task). Not random: 183 tasks are complete at every cost, and more than half of all visible failures are in the others (59 / 549 never-ask episodes fail visibly on complete tasks vs 122 / 618 over all finished episodes, cost 0.5). Q11 did not catch it (12 tasks, none raised).
  - `repro/analysis/e6_live.py` now reports two summaries: tasks complete for every policy and cost (main, fair but easier than the eval split) and every finished episode (sensitivity). `extract` records the unfinished episodes. New test; `test_e6_live.py`: 6 pass.
- **Problem 2, cancellation.** The first job was cancelled at 23:54 during cost 5 when the local launcher lost its connection; `modal run --detach` did not protect it. Cost 5 was rerun alone, same code and arguments, as a deployed function (`modal deploy` + `spawn`), which does not depend on the launching machine. **Launch long runs that way.**
- Results (complete tasks, 95% bootstrap over problems; utility in paper units):
  - When the planners ask, of episodes with a visible failure: one-step VoI 100%, 100%, 0%, 0% and the POMDP 100%, 100%, 100%, 0% at costs 0.5, 1.3, 3, 5. Never without a visible failure. Exactly the prediction (21:40 entry; A11).
  - Ask at the first failure − never ask: correctness +4.5 [1.8, 7.6], +4.2 [1.7, 6.9], +4.1 [1.7, 6.9], +4.1 [1.6, 7.1] points; utility +4.0 [1.3, 7.0], +3.2 [0.9, 5.8], +1.9 [-0.4, 4.6], +0.5 [-2.2, 3.1].
  - POMDP − one-step VoI: resolved only at cost 3, where only the POMDP asks: correctness +4.5 [1.7, 7.8], utility +1.8 [-0.7, 4.8].
  - POMDP − ask at the first failure, utility: -1.7 [-3.4, -0.4], -0.9 [-2.3, 0.4], -0.5 [-2.8, 1.3], -0.9 [-3.6, 1.9]. Neither planner beats this fixed rule at any cost.
  - The all-episodes summary has the same signs, with the planners somewhat worse.
- **Why the planners lose:** after a repair passes the visible tests, the planners repair again in 417 of 417 episodes (POMDP 237, one-step 180); the fixed rules never do (0 of 665). Episodes end correct in 70% (POMDP) and 65% (one-step) of those cases vs 83% for ask-at-first-failure (different episodes, not paired). The planner's model says to: it applies the train false-pass rate (0.281) to repaired code and assumes another repair fixes wrong code at the first-repair rate, so a pass after a repair leaves it at about 0.44 (0.66 after an ask) and another repair looks worth 4.5. Both rates were measured on first attempts, not on repaired code that passes. So this is a wrong model input, not a planning failure.
- Generation is not reproducible across runs with the same seeds: 86% of first attempts are identical in all four runs. Policies are paired within a run only.
- Status `pilot`: the pre-registered pipeline check failed on task errors, and there is no audit.
- Next (not started): rates that depend on what the planner has seen (after a visible pass; per round after an ask, Q10), checked offline on these episodes first; make the runner handle a repeated repair, agreed with Tara; then rerun. `paper/report.tex` not changed.

**2026-12-05 01:50: Q13 launched: E6 live with the round-indexed planners; the repeated-repair error fixed in our runner; long runs launched as deployed calls (running)**
- Why: Q12's planners lose to "ask at the first failure" because of two model inputs (A14, thread 6, 01:21 and 01:32). This run tests the corrected planners live, `pomdp_rounds` and `one_step_voi_rounds` (`repro/adapters/ask_rates.py`, rates `experiments/2026-12-05_A14_q12_decisions/eval/ask_rates_train.json`), next to Q12's five policies in the same runs so comparisons are paired. Run folder `repro/experiments/2026-12-05_Q13_e6_hec_eval_rounds_32b/`; 219 eval tasks × 7 policies × 3 repeats × human costs 0.5, 1.3, 3, 5.
- **Runner change, every policy** (`repro/adapters/realistic_user.py`; `src/` unchanged): when a repair returns an earlier version of the code other than the original, Tara's runner raises and `evaluate` drops the rest of the task (Q12 lost 11 to 19 of 219 tasks per run, the hardest ones). Ours now restores the belief held when that version was last current, records `revisited_version` on the event and continues. Same code has the same correctness, and the restored belief includes that version's visible-test result. Approximation: evidence gathered on the versions in between is not carried back. Her comment at that line asks for exactly this ("a larger checkpoint belief"). Tara to confirm. Test: a repair sequence bad1, bad2, bad1 raises in her runner and completes in ours with the belief restored (`test_realistic_user.py`, 3 policies).
- Launch: `repro/modal/e6_spawn.py` (new) spawns one call per human cost on a deployed app, each with its own GPU, so the run does not depend on the launching machine and the costs run in parallel. `recovery.py::e6` takes the ask-rates file. Smoke first (12 tasks, cost 1.3): `evaluate` accepted `--ask-rates` and was producing episodes when the full run was launched at 01:48; the smoke's output is checked in the results.
- Predictions, written in the run's `results.md` before any result (from walking each planner offline with these priors and rates): `pomdp_rounds` never repairs passing code; after a failure it repairs once and tests, submits on a pass, and on a second failure asks at costs 0.5, 1.3, 3 and submits at 5. `one_step_voi_rounds` asks at the first failure at 0.5 and 1.3 only, repairs once and submits. Primary outcome: `pomdp_rounds` minus the better of `always_ask` and `fixed_escalation`, and minus `pomdp`; expected at most 1 to 2 utility points, possibly unresolved.
- `repro/analysis/e6_live.py`: knows the two `_rounds` policies, adds their paired differences, and keeps `revisited_version`.

**2026-12-05 13:30: Q13 results (pilot): the corrected planners behave as designed and do not beat the fixed rules; the run was cut off when Modal credits ran out**
- Run folder `repro/experiments/2026-12-05_Q13_e6_hec_eval_rounds_32b/`.
- **Interrupted.** All four calls stopped at 02:32, 44 minutes in: the workspace's $30.00 of credits were used up (`modal billing summary`: $30.86 metered; this run $12.42). 4,096 to 4,478 of 4,599 episodes per cost finished and were saved. 175 of 219 tasks (36 of 39 problems) are complete at every cost (main summary); every finished episode is the sensitivity summary. **Any further Modal run needs credits or a payment method.** (My 02:46 note in the session that the calls were still running was wrong: they had already stopped.)
- The repeated-repair error is gone: 0 task errors; 98 repairs returned an earlier version and the episodes continued (pomdp 31, one_step_voi 30, fixed_retry 17, always_ask 17, fixed_escalation 2, pomdp_rounds 1).
- Behaviour as predicted: the corrected planners never repair code that passed (0 of 76; Q12's POMDP 211 of 211, one-step 178 of 178). `pomdp_rounds` asks only after a failed repair at 0.5, 1.3, 3 and not at 5. One deviation: `one_step_voi_rounds` asks in 22% of visible failures at cost 3 (predicted 0), when the first repair returns the same code; the offline walk did not cover that case.
- Outcome (complete tasks, 95% bootstrap over problems, utility):
  - `pomdp_rounds` − `always_ask`: -0.8 [-2.7, 1.2], -1.2 [-3.0, 0.4], -0.2 [-2.2, 1.8], +1.5 [-1.1, 4.5] at 0.5, 1.3, 3, 5. − `fixed_escalation`: -1.2 [-2.6, 0.2], -1.0 [-2.4, 0.2], -0.5 [-1.9, 0.9], +1.8 [-0.4, 4.4]. Not better anywhere; lower in correctness than `fixed_escalation` at 0.5 and 1.3.
  - `pomdp_rounds` − `pomdp`: +0.0 [-1.9, 2.1], +0.1 [-2.2, 2.2], +0.4 [-1.4, 2.3], +1.1 [0.2, 2.2]. Fewer repairs (0.24 vs 0.35 per episode) but slightly fewer correct; resolved only at cost 5.
  - `one_step_voi_rounds` − `one_step_voi`: +0.5 [-0.6, 1.6], +0.5 [-0.8, 1.8], +1.8 [0.6, 3.2], +1.2 [0.5, 2.1].
  - `pomdp_rounds` − `one_step_voi_rounds`: includes 0 at every cost.
  - At cost 5 the corrected planners beat never-ask by about 1 point (`pomdp_rounds` +0.7 [0.0, 1.7]) by repairing once and stopping.
- Reading: correcting the planner's inputs removes its visible mistake but does not make planning beat a one-line rule on this benchmark. All seven policies are within about 2 utility points at each cost; single-policy intervals are about ±12. What the planner adds is stopping (asking, repairing) as the price rises, which a fixed rule cannot do without being told the price.
- Not done: finishing the run (full rerun, about 4 GPU-hours, needs credits); Tara's confirmation of the restored belief. `paper/report.tex` not changed.

**2026-12-05 13:38: E6 for the team: is the POMDP worse than a heuristic? What Q12 and Q13 support, and a proposal for how to report it (no new run)**
- Short answer: the corrected POMDP is not resolved worse or better than the simple rules on HumanEvalComm. It matches the best fixed rule at each human cost and does not beat it.
  - Original POMDP (Q12): resolved worse than "ask at the first failure" at human cost 0.5, utility -1.7 [-3.4, -0.4]. Cause: it repaired code that already passed, because two of its inputs were measured on first attempts (01:20 entry; A14).
  - Corrected POMDP (Q13, `pomdp_rounds`): that mistake is gone (0 of 76). Against `always_ask` and `fixed_escalation` every interval includes 0: point estimates -0.2 to -1.2 utility at costs 0.5 to 3, +1.5 and +1.8 at cost 5 (13:30 entry).
  - Its only resolved gain over a fixed rule: at cost 5, +0.7 [0.0, 1.7] over never-ask; the interval only just excludes 0.
- Why planning has little to gain here: the episode is close to one choice, ask or repair, at the first visible failure. Asking is right at low prices and not asking at high prices, so one fixed rule is near the best at each price. All seven policies are within about 2 utility points at each cost; a single policy's interval is about ±12.
- What the POMDP does that no single fixed rule does: it changes behaviour with the price (asks at 0.5 to 3, stops at 5). This is clear in its actions and weak in utility. A fixed rule gets the same result only if someone picks the right rule for the price.
- Proposal for the report (team to decide; `paper/report.tex` not changed):
  1. The live planner asks when the model predicts it should (Q12, Q13; A11's thresholds).
  2. Correcting its inputs removed a measured failure (Q12 to Q13).
  3. It matches, and does not beat, the best fixed rule at each price on HumanEvalComm with this model. Do not claim the POMDP beats the heuristics in E6.
- Limits to state with it: both runs are `pilot`; one model, 39 eval problems, a simulated user; Q13 is 89% to 97% complete per cost (175 of 219 tasks complete at every cost); rates measured on the train split.
- Not finishing Q13 (Iris's call, can be reversed): a full rerun is about 4 GPU-hours and Modal has no credits; the gaps are small against the intervals, so the missing 44 tasks are unlikely to change the conclusion.
- Open for others: Tara to confirm the restored belief when a repair returns an earlier version (01:50 entry). `PROJECT_PLAN.md` handoff table updated (E6 rows).

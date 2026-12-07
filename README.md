# Failure recovery for coding agents

> Shared experiments (Bayesian-control baseline replication on LiveCodeBench, and this
> pipeline run on the same problems through an adapter) live in [`repro/`](repro/README.md).
> Rules for adding runs: [`repro/BEST_PRACTICES.md`](repro/BEST_PRACTICES.md). What was
> chosen when combining the two setups: [`repro/INTEGRATION.md`](repro/INTEGRATION.md).

The latest evaluation of the saved real Qwen runs is in [`repro/EVALUATION.md`](repro/EVALUATION.md), with tables, figures, reproducible commands and remaining data gaps.

This project compares rules for deciding when a coding agent should test, repair,
roll back, ask for help, or submit. It includes a synthetic POMDP simulator and a
Qwen debugging pipeline that runs code in Docker.


## Setup

Use Python 3.10 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The default tests use mocked model responses. Live Docker tests are opt-in:

```bash
docker build -t cs238-python-sandbox:1 sandbox
RUN_DOCKER_TESTS=1 python -m unittest discover -s tests -v
```

## Simulation

```bash
python src/run_experiments.py --episodes 160 --sensitivity-episodes 36
```

The script saves episode logs, summaries, and figures under
`results/audited_simulation/`. These are synthetic states and abstract action
costs, not executed coding tasks or API costs.

| Policy | Correct, 160 episodes | Mean action cost |
|---|---:|---:|
| Fixed retry, 3 repairs | 51.9% | 1.91 |
| One-step VoI | 85.0% | 3.17 |
| Two-step lookahead | 91.25% | 2.97 |
| POMDP, depth 5 | 91.25% | 2.97 |

Two-step and five-step planning chose the same actions on all 160 main seeds.
On a separate 36-seed ablation, removing the assumed repair improvement after
rollback made all three belief policies reach 69.4%. The simulation does not
establish a benefit from deeper planning or from real-agent control.

## Qwen experiments

See [SETUP.md](SETUP.md) for the full commands. Configure `QWEN_BASE_URL`,
`QWEN_MODEL`, and `QWEN_API_KEY` in a private `.env` file with permissions 600.
The scripts read that file directly. `.env` and local datasets are ignored by Git.

The workflow is:

1. Prepare the pinned MBPP subset with 20 training and 20 evaluation tasks.
2. Run one task with at most one repair and no checkpoint branches.
3. Collect training trajectories and fit supported transition probabilities.
4. Compare fixed retry, one-step VoI, and POMDP on held-out tasks.

Every repair uses visible feedback from the current code version. Offline
correctness requires both visible and withheld tests to pass. Withheld results
never enter model prompts or policy decisions. Policies share an initial solution
and common action/repair caps; actual usage and incomplete runs are reported.

Candidate code runs only in Docker, with no network or host mounts, a read-only
root, non-root user, explicit seccomp, and CPU, memory, process and time limits.
Docker or grader failures remain errors rather than wrong-code labels.

## Files

- `src/recovery.py`: synthetic environment and policies.
- `src/run_experiments.py`: simulation runs and plots.
- `src/qwen_agent.py`: hosted model requests.
- `src/docker_sandbox.py`: restricted execution.
- `src/collect_training.py`: generation, repair, saved checkpoints and offline grading.
- `src/fit_real_model.py`: training-only counts, smoothing and support checks.
- `src/real_policies.py`: fixed rules, one-step VoI and POMDP planning.
- `src/run_real.py`: held-out policy comparisons.
- `src/summarize_training.py` and `src/summarize_real.py`: tables and figures.
- `scripts/`: MBPP and HumanEval preparation.
- `data/fixtures/`: five original smoke tasks, not MBPP or HumanEval.
- `tests/`: regression and Docker checks.

## Limits

The real controller uses a coarse binary correctness model. Fitting requires
support from distinct training tasks; correlated checkpoint probes are counted
separately. Human-help effects are not fitted, so ASK is disabled in fitted
comparisons. Equal action caps do not imply equal API spending.

MBPP grading tests are public upstream and may occur in pretraining. Passing
these tests is a limited correctness measure, not official MBPP scoring or a
security guarantee. Docker isolation also does not make grading tamper-proof.

Sources: [MBPP](https://github.com/google-research/google-research/tree/master/mbpp),
[HumanEval](https://github.com/openai/human-eval),
[Qwen API](https://www.alibabacloud.com/help/en/model-studio/qwen-api-via-openai-chat-completions),
[Docker](https://docs.docker.com/engine/containers/run/).

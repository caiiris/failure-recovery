# Instructions for people and coding agents working in `repro/`

Read `repro/README.md` for what is here and `repro/BEST_PRACTICES.md` for the full rules.
The short version:

- Every run gets its own folder `repro/experiments/YYYY-MM-DD_<ID>_<slug>/`, created with
  `.venv/bin/python -m repro.new_experiment --id <ID> --slug <slug> --component <c> --owner <you> --question "..."`.
  It must contain `results.md` and `config.json` (model, snapshot, every hyperparameter,
  dataset and split, exact commands, git commit). Outputs go in `tasks/`, `train/`,
  `fit/`, `eval/`, `plots/`, `logs/`. New run = new folder and new ID; never overwrite.
- Log every run and every decision that affects results in `repro/EXPERIMENT_LOG.md`,
  in the thread for your component (table in `BEST_PRACTICES.md` section 6), newest
  entry at the bottom of the thread, header `**YYYY-MM-DD HH:MM: <ID>, <what>**`. A new
  component gets a new thread.
- Do not edit another component's code; `src/`, `tests/`, `scripts/` and `sandbox/` are
  Tara's. Wrap them from `repro/adapters/` or open a pull request for the owner.
- Do not change the shared setup in `repro/PROJECT_PLAN.md` (problems, split, model,
  decoding, prompts, grader, label, costs) without a Global decisions entry in the log.
  Anything about how Tara's pipeline and the baseline fit together is recorded in
  `repro/INTEGRATION.md`; read it first, and update its row when a choice changes.
- Grade LCB code only through `repro/lcb/grader.py` (D5): `generate.py`, `--regrade` and
  the adapter already do. Do not call the paper's `run_solution_functional` /
  `check_tests` directly: they pass test inputs via argv, which fails large tests on
  Linux and macOS differently. Records carry `"grader": "lcb_args_file_v1"`;
  `heuristics.py` warns on records without it. Regrade old runs before comparing.
- Run from the repository root. Before pushing: `.venv/bin/python -m pytest repro/tests`
  (includes `python -m repro.new_experiment --check`).
- Never commit model weights, dataset downloads, `wandb/`, `.env`, keys, absolute home
  paths, or files over 50 MB. Do commit raw responses and trajectories.
- Check the significance bars before claiming anything: every comparison (policies,
  runs, ours vs the paper) gets a 95% bootstrap CI over problems, and "matches" or
  "beats" must follow from it (`BEST_PRACTICES.md` section 7). A CI that includes 0
  is "not resolved".
- **ASK experiments (E6) use the realistic user: pass `--ask-user realistic` to
  `repro.adapters.run evaluate`, with `--ask-success` from a measured rate (0.354, Q9 train,
  HumanEvalComm).** The default `--ask-user hint` is Tara's runner unchanged: on HumanEvalComm
  it hands over the whole original description unasked, which is Q9's ceiling condition
  (0.670), not a realistic user. Use it only as the labelled ceiling, alongside a realistic
  run. `evaluate` prints a warning whenever `hint` runs on tasks with hints. Why:
  `EXPERIMENT_LOG.md` thread 7 (Q9, A5) and `repro/adapters/realistic_user.py`.
- Report failures and caveats as plainly as results. Numbers in `results.md` name the
  file they come from.

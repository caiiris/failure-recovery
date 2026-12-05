# Q12: E6 live on the HumanEvalComm eval split (219 tasks, 32B, Modal)

| | |
|---|---|
| Date | 2026-12-04 |
| Owner | iris |
| Component | ask |
| Status | running |
| Log entry | `repro/EXPERIMENT_LOG.md`, thread 7, entry "2026-12-04 21:40" |
| Code | `4b8d7da` (`code.diff` holds other sessions' uncommitted files, none used by this run, plus `repro/analysis/e6_live.py`, which only reads the output) |

**Running. Launched 2026-12-04 21:30 PST; no results yet.**

## What and why

E6 on the HumanEvalComm eval split (39 problems, 219 tasks, live). The controllers plan with
rates measured on the train split (Q9) and the realistic simulated user. Questions: when does
each controller ask as the human cost rises (0.5, 1.3, 3, 5 in Tara's units), and how do fixed
retry, fixed escalation, always ask, one-step VoI and the POMDP compare in correctness and
utility?

What it checks, decided before the run:

- When each controller asks. Prediction from the priors and A11: after a visible failure both
  planners ask at 0.5 and 1.3; at 3 the POMDP asks and one-step VoI does not; at 5 neither asks.
- Paired differences in correctness and utility, 95% bootstrap over problems. A difference
  counts only if its interval excludes 0. Utility differences between policies are expected to
  be unresolved with 39 problems (thread 7, 17:19).
- Pipeline failure: a run not `complete`, task errors, or `priors_source` not `TRAIN_MEASURED`.

## Setup

As Q11 (the smoke), with all 219 eval tasks, 3 repeats, four human costs and 32 workers. See
`config.json`.

## Command

See `config.json` (`command`). Raw output: Modal volume `fr-results`, `e6_hec_eval_q12_32b/`.

## Results

None yet.

## To finish (Iris)

Iris is finishing this run; it is not up for handoff. The steps are written down so the
write-up can be checked. Nothing below needs a GPU or a new launch unless the run failed.

**1. Needs.** Iris's Modal workspace, and Modal client 1.7 or later
(1.5.1 is rejected by the workspace). One way that leaves your environment alone:

    python3 -m venv ~/.cache/fr-modal-client && ~/.cache/fr-modal-client/bin/pip install "modal>=1.7"
    M=~/.cache/fr-modal-client/bin/modal

**2. Is it done?** Launched 2026-12-04 21:30 PST; expected to end between 23:00 and 23:45 (100 to 150
episodes a minute, 13,140 episodes). The function times out after 12 h.

    $M app list                                              # the `fr-lcb-recovery` app is no longer running when finished
    $M volume ls fr-results e6_hec_eval_q12_32b/eval         # four folders: human_cost_0.5, _1.3, _3, _5

Done means all four folders exist and each `human_cost_*/<timestamp>/manifest.json` says
`"status": "complete"` with empty `task_errors` (`extract` prints both and step 4 shows them).

**3. Download, outside the repository.** The raw trajectories contain HumanEvalComm's
descriptions (no license) and are about 300 MB. Never copy them into the repository.

    mkdir -p /tmp/q12dl && cd /tmp/q12dl
    $M volume get fr-results e6_hec_eval_q12_32b/eval .
    $M volume get fr-results e6_hec_eval_q12_32b/logs .

**4. Analyse, from the repository root.**

    R=repro/experiments/2026-12-04_Q12_e6_hec_eval_32b
    .venv/bin/python -m repro.analysis.e6_live extract --raw /tmp/q12dl/eval --out $R/eval/episodes.jsonl.gz
    .venv/bin/python -m repro.analysis.e6_live summarize --episodes $R/eval/episodes.jsonl.gz --out $R/eval
    cp /tmp/q12dl/logs/vllm.log $R/logs/

Expected: 13,140 episodes, 219 tasks, 39 problems, 4 runs `complete`, 0 task errors. Check
that `episodes.jsonl.gz` is under 50 MB (Q11's 120 episodes were 16 KB).

**5. Write up.** In this file replace "Results: None yet" with numbers from `eval/e6_live.txt`:

- per human cost, how often each planner asks after a visible failure, next to the prediction above;
- paired differences with intervals (`pomdp - one_step_voi`, planners minus `fixed_retry`,
  `always_ask` and `fixed_escalation`), for all, damaged and original descriptions;
- the reproducibility block (Q11 found only 10 of 12 first attempts identical across cost
  runs, so compare across human costs by problem, not by episode);
- caveats: 39 problems; simulated user (same model); the controllers assume the answer helps
  every later repair as much as the first (unmeasured; Q10 measures it); utility differences
  whose interval includes 0 are not results.

Then set the status to `pilot` here and in `config.json` (`final` only after an audit), fill
`config.json` `outputs` and `compute.wall_time`, add an entry at the bottom of thread 7 in
`repro/EXPERIMENT_LOG.md`, run `.venv/bin/python -m repro.new_experiment --check`, and commit
this folder. `logs/modal_launch.log` had the launcher's home path replaced by a placeholder;
the check fails if a home path comes back.

**If the run failed or a human cost is missing.** Relaunch only the missing costs into a new
output folder, then put its `human_cost_*` folders next to the others before `extract`
(`extract` requires exactly one run per human cost):

    $M run --detach repro/modal/recovery.py::e6_main --measured-priors $R/fit/measured_priors.json --out /results/e6_hec_eval_q12b_32b --workers 32 --human-costs 3,5

A full run costs roughly 1.5 h of one A100-80GB. Record the relaunch in `config.json` and the log.

**Not decided here (team):** whether E6 in the report is this live run, the threshold curve
(A5, A11), or both; and whether to run the ceiling user (`--ask-user hint --ask-success 0.670`).
`paper/report.tex` has not been changed.

## Files

| Path | What |
|---|---|
| `config.json` | setup and hyperparameters |
| `fit/measured_priors.json` | train-measured rates given to the controllers |
| `logs/modal_launch.log` | launcher output |

## Audit

| Audited by | Date | What was checked | Outcome |
|---|---|---|---|

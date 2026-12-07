# Evaluation from saved runs

The completed analysis is in
[`experiments/2026-12-06_A20_final_saved_run_evaluation/results.md`](experiments/2026-12-06_A20_final_saved_run_evaluation/results.md).
Its `eval/` folder contains CSV tables, JSON results and the integrity audit;
`plots/` contains PNG and PDF figures. The original runs are unchanged.

The analysis reads saved GitHub files only. It does not import a model client,
launch a server, execute generated code, or make inference requests.

## Repeat the analysis

Run from the repository root in a Python 3.11 or newer environment with
`pip install -r repro/requirements-eval.txt`. Use a new output folder so the
completed analysis remains unchanged:

```bash
R5=repro/experiments/2026-12-05_R5_e1_full_32b
OUT=repro/scratch/evaluation_check

python -m repro.analysis.final_audit --run-dir "$R5" --out "$OUT/eval/r5_integrity.json"
python -m repro.analysis.final_evaluation --run-dir "$R5" --out "$OUT/eval"
python -m repro.analysis.final_figures --summary "$OUT/eval/evaluation.json" --outdir "$OUT/plots"

python -m repro.analysis.measured_costs --episodes "$R5/eval/episodes_hec.jsonl.gz" \
  --dataset humanevalcomm --give-up-penalties 0 25 50 --out "$OUT/eval/cost_sweep"
python -m repro.analysis.measured_costs --episodes "$R5/eval/episodes_lcb_user.jsonl.gz" \
  --dataset lcb_user --give-up-penalties 0 25 50 --out "$OUT/eval/cost_sweep"
python -m repro.analysis.measured_cost_figures --cost-dir "$OUT/eval/cost_sweep" \
  --out "$OUT/plots/fixed_rule_cost_sweep"
python -m repro.analysis.final_pilots --outdir "$OUT/eval"
python -m repro.analysis.e3b_repair_rounds --run "$R5" --out "$OUT/eval/recovery"
```

The default uncertainty calculation uses 10,000 problem-level bootstrap draws
and seed 238. Variants and repeats remain together within their problem.
The cross-fitted rule comparator is chosen using other folds. Six primary
utility comparisons also receive Bonferroni-adjusted intervals; secondary
comparisons remain descriptive.

Run the two test suites with their intended runners:

```bash
python -m pytest repro/tests -q
python -m unittest discover -s tests -v
```

External benchmark, paper-copy and optional RL checks skip when their local
dependencies are absent. The original Docker tests are opt-in.
The analysis environment's exact versions are saved in the run's
`logs/environment.txt`; NumPy/SciPy ranges also allow the shared Python 3.11 setup.

## What this evaluation can establish

- Compare the twelve policies actually recorded in R5 on their common tasks.
- Check exported scores, action costs, budgets, fold exclusions and fit counts.
- Reprice the six recorded fixed rules at 120 dataset/cost combinations.
- Reproduce repair-success analysis and summarize the earlier Q13 and PPO pilots.

R5's raw model-call tapes, code and grade caches are absent from GitHub. Their
absence prevents independent code regrading, hidden-only label reconstruction,
and scoring new policy paths. In particular, the existing `Tape.call` method
makes a real model call on a cache miss: running a planner is not an offline
evaluation unless every required outcome is already present and misses stop.

The fixed-rule cost grid does not measure a newly optimized POMDP at those
costs. A19's PPO results are from an older fitted simulator; they are not an
E1-based PPO comparison. These gaps are listed in A20's report rather than
filled with invented outcomes.

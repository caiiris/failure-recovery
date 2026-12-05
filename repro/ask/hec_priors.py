"""Measured train-split rates for the E6 controllers on HumanEvalComm, from Q9's trajectories.

E6 (repro/ask/HEC_SPEC.md section 5b) evaluates Tara's controllers on the eval split. They need
rates measured on the train split, and her fitter cannot produce them here: it needs a `collect`
run on HumanEvalComm, and it does not estimate hint rates. Q9 already recorded, on the train
split with the same agent class, prompts and decoding as `evaluate` uses for HumanEvalComm, a
first attempt per (task, sample) and one plain repair per visible failure. This script counts
those into a file that `repro.adapters.run evaluate --measured-priors` reads.

Counted on damaged descriptions only (the controller plans with the damaged-description rates;
EXPERIMENT_LOG.md thread 7, 2026-12-04 17:07), strict label (visible and hidden tests), with
Beta(1,1) smoothing as her fitter and repro/analysis/replay_hec.py use:

  initial_correct  first attempts that are correct
  false_pass       wrong first attempts that pass their visible tests
  repair_success   visible failures made correct by one plain repair (condition `none`)
  true_pass        1 by the strict label

Not measured, so left at her default and listed under `unmeasured`: preserve_correct (Q9 never
repaired code that passed its visible tests). Q9 has one repair per failure, so repair_success
is the first-repair rate and nothing is known about the second and third. The rate after asking
(`ask_q`) and the fresh-draw rate are recorded for reference; `evaluate` takes the former from
--ask-success.

  .venv/bin/python -m repro.ask.hec_priors --tasks-dir repro/data/humanevalcomm_tasks \\
      --model Qwen/Qwen2.5-Coder-32B-Instruct --out <run>/fit/measured_priors.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

Q9 = Path("repro/experiments/2026-12-04_Q9_hec_ask_train_t07_32b/eval/trajectories.jsonl")
KIND = "train_measured_rates_v1"


def smoothed(successes: int, total: int) -> float:
    return (successes + 1) / (total + 2)


def measure(rows: list[dict]) -> dict:
    """Rates and counts from Q9 rows (already restricted to the tasks to count)."""
    wrong = [r for r in rows if not r["first"]["correct"]]
    failed = [r for r in rows if not r["first"]["visible_passed"]]
    if any(not r["repairs"] for r in failed) or any(r["repairs"] for r in rows if r["first"]["visible_passed"]):
        raise ValueError("every visible failure, and only those, must have recorded repairs")
    if any(r["first"]["correct"] and not r["first"]["visible_passed"] for r in rows):
        raise ValueError("strict label violated: correct code that fails its visible tests")
    fixed = lambda c: sum(r["repairs"][c]["correct"] for r in failed)
    counts = {"initial_correct": [sum(r["first"]["correct"] for r in rows), len(rows)],
              "false_pass": [sum(r["first"]["visible_passed"] for r in wrong), len(wrong)],
              "repair_success": [fixed("none"), len(failed)]}
    reference = {"ask_q": [fixed("ask_q"), len(failed)], "ask": [fixed("ask"), len(failed)],
                 "fresh": [fixed("fresh"), len(failed)]}
    return {"parameters": {**{k: smoothed(*v) for k, v in counts.items()}, "true_pass": 1.0},
            "counts": counts,
            "reference_rates": {k: {"successes": s, "total": n, "smoothed": smoothed(s, n)}
                                for k, (s, n) in reference.items()}}


def build(trajectories: Path, tasks_dir: Path, model: str) -> dict:
    manifest_path = tasks_dir / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    rows = [json.loads(line) for line in trajectories.open()]
    if any(r["status"] != "ok" for r in rows):
        raise ValueError("Q9 has rows that are not ok")
    decoding = {json.dumps(r["decoding"], sort_keys=True) for r in rows}
    if len(decoding) != 1:
        raise ValueError("Q9 rows differ in decoding")
    train = set(manifest["train_task_ids"])
    if not {r["task_id"] for r in rows} <= train:
        raise ValueError("Q9 has tasks outside the train split of these task files")
    damaged = [r for r in rows if r["category"] != "original"]
    return {"kind": KIND, "split": "train", "selection": "damaged descriptions (every category except original)",
            "source": str(trajectories), "source_sha256": hashlib.sha256(trajectories.read_bytes()).hexdigest(),
            "split_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "requested_model": model, "decoding": json.loads(decoding.pop()),
            "smoothing": "Beta(1,1): (successes + 1) / (total + 2)",
            "label": "strict (visible and hidden tests)",
            **measure(damaged),
            "unmeasured": {"preserve_correct": "her default (0.95); Q9 has no repairs of passing code",
                           "repair_success after the first repair": "Q9 has one repair per visible failure"},
            "training_task_ids": sorted({r["task_id"] for r in damaged}),
            "n_problems": len({r["problem_id"] for r in damaged})}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trajectories", type=Path, default=Q9)
    ap.add_argument("--tasks-dir", type=Path, required=True)
    ap.add_argument("--model", required=True, help="the model id evaluate will be run with")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    payload = build(args.trajectories, args.tasks_dir, args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps({k: payload[k] for k in ("parameters", "counts", "reference_rates", "n_problems")}, indent=1))


if __name__ == "__main__":
    main()

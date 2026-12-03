"""Attach a run's heuristics results and plots to its wandb run (no-op without WANDB_PROJECT).

Usage: python -m repro.run.wandb_summary <gen_dir>
"""
import json
import os
import sys
from pathlib import Path

PAPER_TABLE7 = {"best_of_3_repo": -21.9, "gate_syn": -1.0, "gate_test_repo": -4.3}


def flatten(h: dict, tag: str) -> dict:
    out = {}
    for cohort, c in h["cohorts"].items():
        cal = c["calibration"]
        pre = f"{tag}/{cohort}"
        out[f"{pre}/n_problems"] = c["n_problems"]
        out[f"{pre}/prior"] = cal["prior"]
        for crit in ("L0_syntax", "L2_public_tests"):
            out[f"{pre}/gamma_{crit}"] = cal[crit]["gamma"]
        for regime, r in c["regimes"].items():
            for pol, v in r["policies"].items():
                for k in ("delta_vs_ref", "ci95_lo", "ci95_hi", "mean_utility", "solve_rate"):
                    out[f"{pre}/{regime}/{pol}/{k}"] = v[k]
    return out


def main() -> None:
    if not os.environ.get("WANDB_PROJECT"):
        return
    import wandb
    d = Path(sys.argv[1])
    run = wandb.init(resume="allow", job_type="summary")
    summary = {f"paper_table7/{k}": v for k, v in PAPER_TABLE7.items()}
    for name, tag in (("heuristics.json", "prelude_harness"), ("heuristics_repo_harness.json", "paper_harness")):
        if (d / name).exists():
            summary.update(flatten(json.loads((d / name).read_text()), tag))
    run.summary.update(summary)
    run.log({p.stem: wandb.Image(str(p)) for p in (d / "delta.png", d / "cver_sweep.png") if p.exists()})
    run.finish()


if __name__ == "__main__":
    main()

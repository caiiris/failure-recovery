"""Attach a run's heuristics results and plots to its wandb run (no-op without WANDB_PROJECT).

Usage: python -m repro.run.wandb_summary <gen_dir>
"""
import json
import os
import sys
from pathlib import Path

PAPER_TABLE7 = {"best_of_3_repo": -21.9, "gate_syn": -1.0, "gate_test_repo": -4.3}
PAPER_CALIBRATION = {"prior": 0.4839, "p1_L2_public_tests": 0.9559, "p0_L2_public_tests": 0.1901,
                     "gamma_L2_public_tests": 0.766}
FILES = (("heuristics.json", "prelude_harness"), ("heuristics_repo_harness.json", "paper_harness"),
         ("heuristics_strict.json", "prelude_harness_strict"),
         ("heuristics_post_release_hidden.json", "post_release"))


def flatten(h: dict, tag: str) -> dict:
    out = {f"{tag}/grader": ",".join(h.get("grader", ["argv_pre_D5"]))}
    for cohort, c in h["cohorts"].items():
        cal, ci = c["calibration"], c.get("calibration_ci95", {})
        pre = f"{tag}/{cohort}"
        out[f"{pre}/n_problems"] = c["n_problems"]
        out[f"{pre}/prior"] = cal["prior"]
        if "prior" in ci:
            out[f"{pre}/prior_ci95_lo"], out[f"{pre}/prior_ci95_hi"] = ci["prior"]
        for crit in ("L0_syntax", "L2_public_tests"):
            for key, name in (("gamma", "gamma"), ("P_pass_Y1", "p1"), ("P_pass_Y0", "p0")):
                out[f"{pre}/{name}_{crit}"] = cal[crit][key]
                if crit in ci:
                    out[f"{pre}/{name}_{crit}_ci95_lo"], out[f"{pre}/{name}_{crit}_ci95_hi"] = ci[crit][key]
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
    summary.update({f"paper_calibration/{k}": v for k, v in PAPER_CALIBRATION.items()})
    for name, tag in FILES:
        if (d / name).exists():
            summary.update(flatten(json.loads((d / name).read_text()), tag))
    if os.environ.get("SUMMARY_NOTE"):
        summary["note"] = os.environ["SUMMARY_NOTE"]
    run.summary.update(summary)
    run.log({p.stem: wandb.Image(str(p)) for p in (d / "delta.png", d / "cver_sweep.png") if p.exists()})
    run.finish()


if __name__ == "__main__":
    main()

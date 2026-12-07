"""Offline figure inputs must preserve saved intervals and complete cohorts."""
import csv
import json

import pytest

from repro.analysis import final_figures as f


def summary():
    rows, contrasts = [], []
    for dataset in f.DATASETS:
        for penalty in (0, 25, 50):
            for policy in ("test_only", "pomdp"):
                metrics = {metric: {"mean": 1.0, "lo": 0.9, "hi": 1.1} for metric in f.METRICS}
                metrics["correct_submitted"] = {"mean": 0.6, "lo": 0.5, "hi": 0.7}
                rows.append({"experiment": "R5", "dataset": dataset, "cohort": "complete", "policy": policy,
                             "give_up_penalty": penalty, "human_cost": 1.3, "n_problems": 10,
                             "n_episodes": 30, "metrics": metrics})
            contrasts.append({"experiment": "R5", "dataset": dataset, "give_up_penalty": penalty,
                              "human_cost": 1.3, "comparison": "pomdp - best_rule_crossfit", "metric": "utility",
                              "mean": 0.0, "lo": -0.5, "hi": 0.5, "n_problems": 10, "n_pairs": 30})
    return {"metadata": {"schema_version": 1, "bootstrap_unit": "problem", "limitations": [],
                          "inputs_sha256": {}}, "rows": rows, "contrasts": contrasts}


def write_summary(tmp_path, data):
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(data))
    return path


def test_full_offline_export_preserves_saved_numbers_and_creates_vector_figures(tmp_path):
    data = summary()
    data["contrasts"][1]["family_ci95"] = {"lo": -0.9, "hi": 0.9}
    path = write_summary(tmp_path, data)
    out = tmp_path / "plots"
    f.make_figures(path, out, ("test_only", "pomdp"))
    for stem in ("cost_correctness_g25", "planner_advantage", "recovery_actions"):
        assert (out / f"{stem}.png").read_bytes().startswith(b"\x89PNG")
        assert (out / f"{stem}.pdf").read_bytes().startswith(b"%PDF")
    with (out / "figure_data.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12
    assert float(rows[0]["correct_submitted_lo"]) == 0.5
    assert "does not establish an advantage or equivalence" in (out / "figure_captions.md").read_text()
    assert "Bonferroni" in (out / "figure_captions.md").read_text()


def test_rejects_duplicate_rows_and_nonfinite_estimates(tmp_path):
    data = summary()
    data["rows"].append(data["rows"][0])
    with pytest.raises(ValueError, match="duplicate"):
        f.load_summary(write_summary(tmp_path, data))
    data = summary()
    data["rows"][0]["metrics"]["action_cost"]["mean"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        f.load_summary(write_summary(tmp_path, data))


def test_a_missing_policy_cannot_silently_disappear_from_a_panel():
    data = summary()
    data["rows"] = [r for r in data["rows"] if not (r["dataset"] == "humanevalcomm"
                      and r["give_up_penalty"] == 25 and r["policy"] == "pomdp")]
    with pytest.raises(ValueError, match="missing policies"):
        f.select_rows(data, "humanevalcomm", ("test_only", "pomdp"), 25)


def test_only_complete_same_cost_r5_rows_enter_panels():
    data = summary()
    extra = dict(data["rows"][0], experiment="Q13", cohort="partial", human_cost=5)
    data["rows"].append(extra)
    selected = f.select_rows(data, "humanevalcomm", ("test_only", "pomdp"), 0)
    assert len(selected) == 2
    assert all(r["experiment"] == "R5" and r["human_cost"] == 1.3 for r in selected)

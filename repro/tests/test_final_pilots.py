"""Pilot packaging preserves saved metrics and labels incomplete/simulated evidence."""
import csv
import gzip
import json
from pathlib import Path

import pytest

from repro.analysis import final_pilots as f


def test_saved_pilots_keep_all_eight_runs_and_partial_coverage(tmp_path):
    summary = f.pilot_summaries(Path("repro/experiments"))
    coverage = summary["q13"]["coverage"]
    assert (coverage["planned_episodes"], coverage["finished_episodes"], coverage["missing_episodes"]) == (18396, 17235, 1161)
    assert (coverage["balanced_variant_tasks"], coverage["balanced_problems"], coverage["balanced_episodes"]) == (175, 36, 14700)
    assert len(summary["a19"]["runs"]) == 8
    assert len(summary["q13"]["policy_rows"]) == 56
    assert all(len(run["policies"]) == 6 for run in summary["a19"]["runs"])
    f.write_outputs(summary, tmp_path)
    saved = json.loads((tmp_path / "supplemental_pilots.json").read_text())
    first = saved["a19"]["runs"][0]
    source = json.loads((Path("repro/experiments") / f.A19 / first["run"] / "run.json").read_text())
    assert first["policies"] == source["in_model_comparison"]
    assert first["cold_planning"] == source["cold_planning"]
    with (tmp_path / "supplemental_pilots.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert any(row["cohort"] == "fitted_model_simulation" for row in rows)
    assert any(row["cohort"] == "all_finished_sensitivity" for row in rows)
    assert any(row["metric"] == "cold_seconds_per_episode" for row in rows)
    assert all(len(value) == 64 for value in saved["inputs_sha256"].values())


def test_duplicate_episode_is_refused_before_counting_coverage(tmp_path):
    folder = tmp_path / "eval"
    folder.mkdir()
    row = {"human_cost": 1.3, "task_id": "a", "policy": "pomdp", "repeat": 0, "problem_id": "a"}
    with gzip.open(folder / "episodes.jsonl.gz", "wt") as stream:
        stream.write((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError, match="duplicate Q13 episode"):
        f.q13_coverage(tmp_path, {}, {}, {})

"""Train-measured priors for evaluate (repro/ask/hec_priors.py, run.py --measured-priors). No model calls."""
import hashlib
import json
import sys

import pytest

from repro.adapters import run as adapter
from repro.ask import hec_priors
from repro.tests.test_realistic_user import FakeUser, StubServerAgent


def row(task, category, correct, visible, fixed=None):
    repairs = {} if visible else {c: {"correct": c in (fixed or ())} for c in ("none", "ask_q", "ask", "fresh")}
    return {"task_id": task, "problem_id": task.split("#")[0], "category": category, "status": "ok",
            "decoding": {"temperature": 0.7, "max_tokens": 4000},
            "first": {"correct": correct, "visible_passed": visible}, "repairs": repairs}


ROWS = [row("P/0#1a", "1a", True, True), row("P/0#1a", "1a", False, True), row("P/0#1a", "1a", False, False, {"none"}),
        row("P/1#1p", "1p", False, False, {"ask_q", "ask"}), row("P/1#1p", "1p", False, False),
        row("P/1#original", "original", True, True)]


def test_measure_counts_and_smooths():
    m = hec_priors.measure(ROWS[:5])
    assert m["counts"] == {"initial_correct": [1, 5], "false_pass": [1, 4], "repair_success": [1, 3]}
    assert m["parameters"] == {"initial_correct": 2 / 7, "false_pass": 2 / 6, "repair_success": 2 / 5, "true_pass": 1.0}
    assert m["reference_rates"]["ask_q"] == {"successes": 1, "total": 3, "smoothed": 2 / 5}


def test_measure_refuses_a_failure_without_repairs():
    bad = row("P/2#1a", "1a", False, False)
    bad["repairs"] = {}
    with pytest.raises(ValueError):
        hec_priors.measure([bad])


def write_inputs(tmp_path, rows=ROWS, train=("P/0#1a", "P/1#1p", "P/1#original")):
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    (tasks / "split_manifest.json").write_text(json.dumps({"train_task_ids": list(train), "eval_task_ids": ["P/9#1a"]}))
    traj = tmp_path / "q9.jsonl"
    traj.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return tasks, traj


def test_build_uses_damaged_train_rows_only(tmp_path):
    tasks, traj = write_inputs(tmp_path)
    out = hec_priors.build(traj, tasks, "m")
    assert out["kind"] == adapter.MEASURED_KIND and out["split"] == "train"
    assert out["training_task_ids"] == ["P/0#1a", "P/1#1p"] and out["n_problems"] == 2
    assert out["counts"]["initial_correct"] == [1, 5]
    assert out["split_manifest_sha256"] == hashlib.sha256((tasks / "split_manifest.json").read_bytes()).hexdigest()
    assert out["decoding"] == {"temperature": 0.7, "max_tokens": 4000}


def test_build_refuses_rows_outside_the_train_split(tmp_path):
    tasks, traj = write_inputs(tmp_path, train=("P/0#1a",))
    with pytest.raises(ValueError):
        hec_priors.build(traj, tasks, "m")


def test_q9_rates_match_the_reported_ones():
    """Q9's results.md: first attempts 55.8% correct, plain repair 17.7%, ask_q 35.4% of 537 failures."""
    from pathlib import Path
    tasks = Path("repro/data/humanevalcomm_tasks")
    if not hec_priors.Q9.exists() or not tasks.exists():
        pytest.skip("Q9 trajectories or the HumanEvalComm task files are not on this machine")
    out = hec_priors.build(hec_priors.Q9, tasks, "m")
    assert out["counts"] == {"initial_correct": [940, 1686], "false_pass": [209, 746], "repair_success": [95, 537]}
    assert out["reference_rates"]["ask_q"]["successes"] == 190 and out["n_problems"] == 118


def measured_file(tmp_path, tasks, **changes):
    manifest = json.loads((tasks / "split_manifest.json").read_text())
    data = {"kind": adapter.MEASURED_KIND, "split": "train",
            "split_manifest_sha256": hashlib.sha256((tasks / "split_manifest.json").read_bytes()).hexdigest(),
            "requested_model": "stub", "decoding": {"temperature": 0.7, "max_tokens": 64},
            "parameters": {"initial_correct": 0.558, "false_pass": 0.28, "repair_success": 0.177, "true_pass": 1.0},
            "training_task_ids": manifest["train_task_ids"], **changes}
    path = tmp_path / "measured.json"
    path.write_text(json.dumps(data))
    return path


def evaluate(monkeypatch, tasks, out, *extra):
    monkeypatch.setattr(adapter, "make_agent", lambda *a, **k: StubServerAgent())
    monkeypatch.setattr(adapter, "make_user", lambda *a, **k: FakeUser())
    monkeypatch.setattr(sys, "argv", ["run", "evaluate", "--tasks-dir", str(tasks), "--out", str(out), "--model", "stub",
                                      "--limit", "1", "--workers", "1", "--ask-user", "realistic", "--ask-success", "0.354",
                                      "--human-cost", "0.5", "--policies", "fixed_escalation", "pomdp", *extra])
    adapter.main()


@pytest.fixture
def fixtures(tmp_path, monkeypatch):
    tasks = tmp_path / "tasks"
    monkeypatch.setattr(sys, "argv", ["run", "prepare", "--dataset", "fixtures", "--out", str(tasks)])
    adapter.main()
    return tasks


def test_evaluate_plans_with_measured_priors_and_labels_them(tmp_path, monkeypatch, fixtures):
    path = measured_file(tmp_path, fixtures)
    evaluate(monkeypatch, fixtures, tmp_path / "eval", "--measured-priors", str(path))
    run_dir = next((tmp_path / "eval").iterdir())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["status"] == "complete" and manifest["priors_source"] == "TRAIN_MEASURED"
    assert manifest["measured_priors"]["parameters"]["repair_success"] == 0.177
    p = manifest["priors"]
    assert (p["initial_correct"], p["false_pass"], p["repair_success"]) == (0.558, 0.28, 0.177)
    assert p["preserve_correct"] == 0.95 and p["helpful_repair"] == 0.354 and p["allow_human"] is True
    for policy in ("fixed_escalation", "pomdp"):
        trace = json.loads((next(run_dir.glob(f"task000-rep0-{policy}")) / "trajectory.json").read_text())
        assert trace["priors_source"] == "TRAIN_MEASURED" and trace["measured_priors_source"] == str(path)
        assert trace["priors"]["repair_success"] == 0.177


@pytest.mark.parametrize("changes", [
    {"split": "eval"}, {"kind": "other"}, {"split_manifest_sha256": "0" * 64}, {"requested_model": "another"},
    {"decoding": {"temperature": 0.2, "max_tokens": 64}}, {"training_task_ids": []},
    {"parameters": {"initial_correct": 0.5, "false_pass": 0.3}},
    {"parameters": {"initial_correct": 0.5, "false_pass": 0.3, "repair_success": 0.2, "human_cost": 0.0}},
])
def test_evaluate_refuses_a_measured_file_that_does_not_fit(tmp_path, monkeypatch, fixtures, changes):
    path = measured_file(tmp_path, fixtures, **changes)
    with pytest.raises(SystemExit) as error:
        evaluate(monkeypatch, fixtures, tmp_path / "eval", "--measured-priors", str(path))
    assert "--measured-priors" in str(error.value)
    assert not (tmp_path / "eval").exists()


def test_evaluate_refuses_rates_measured_on_the_evaluated_tasks(tmp_path, monkeypatch, fixtures):
    manifest = json.loads((fixtures / "split_manifest.json").read_text())
    path = measured_file(tmp_path, fixtures, training_task_ids=manifest["eval_task_ids"])
    with pytest.raises(SystemExit):
        evaluate(monkeypatch, fixtures, tmp_path / "eval", "--measured-priors", str(path))


def test_evaluate_refuses_two_prior_sources(tmp_path, monkeypatch, fixtures):
    path = measured_file(tmp_path, fixtures)
    with pytest.raises(SystemExit):
        evaluate(monkeypatch, fixtures, tmp_path / "eval", "--measured-priors", str(path), "--allow-assumed-priors")

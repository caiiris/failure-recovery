"""repro/analysis/e6_live.py: extraction drops the task text, and the summary's numbers are the
per-problem means it says they are. No model calls."""
import json

import pytest

from repro.analysis import e6_live as e6

SECRET = "the original HumanEvalComm description"


def write_episode(run, number, task, policy, repeat, events, correct, utility, human_cost):
    d = run / f"task{number:03d}-rep{repeat}-{policy}"
    d.mkdir(parents=True)
    trace = {"status": "submitted", "task_id": task, "policy": policy, "seed": 1000 + number, "priors_source": "TRAIN_MEASURED",
             "problem": {"prompt": SECRET, "human_hint": SECRET},
             "versions": [{"code": f"code{i}", "call": {"raw_response": f"r{i}", "messages": [{"content": SECRET}]}}
                          for i in range(1 + sum(e["action"] == "debug" for e in events))],
             "events": [{"action": "generate", "version": 0}, *events, {"action": "submit", "version_before": 0}],
             "final_version": 0}
    (d / "trajectory.json").write_text(json.dumps(trace))
    (d / "utility.json").write_text(json.dumps({"repeat": repeat, "correct": correct, "submitted": True,
                                                "utility": utility, "action_cost": 0.0}))
    (d / "grading.json").write_text(json.dumps({"initial": {"passed": False}}))


def run_test(passed):
    return {"action": "test", "version_before": 0, "observation": {"passed": passed, "feedback": SECRET}}


ASK = {"action": "ask", "version_before": 0, "observation": {"hint": "Q and A", "user": {"quality": 3}, "answer_chars": 7},
       "ask_call": {"raw_response": "q", "messages": [{"content": SECRET}]}, "user_call": {"raw_response": "a"}}
DEBUG = {"action": "debug", "version_before": 0, "same_code": False}


@pytest.fixture
def raw(tmp_path):
    for cost in (0.5, 3.0):
        run = tmp_path / f"human_cost_{cost:g}" / "20260101T000000Z"
        run.mkdir(parents=True)
        price = 5 * cost + 4.5
        (run / "manifest.json").write_text(json.dumps({
            "status": "complete", "task_errors": {}, "settings": {"human_cost": cost}, "task_ids": ["P/0#1a", "P/1#original"],
            "ask": {"price_paper_units": price}, "priors": {}, "priors_source": "TRAIN_MEASURED"}))
        # problem P/0 (damaged): visible failure; problem P/1 (original): visible pass
        write_episode(run, 0, "P/0#1a", "fixed_retry", 0, [run_test(False), DEBUG], False, -56.5, cost)
        write_episode(run, 0, "P/0#1a", "always_ask", 0, [run_test(False), ASK, DEBUG], True, 43.5 - price, cost)
        write_episode(run, 0, "P/0#1a", "pomdp", 0, [run_test(False), ASK, DEBUG] if cost < 1 else [run_test(False), DEBUG],
                      cost < 1, (43.5 - price) if cost < 1 else -56.5, cost)
        for policy in ("fixed_retry", "always_ask", "pomdp"):
            write_episode(run, 1, "P/1#original", policy, 0, [run_test(True)], True, 48.0, cost)
    return tmp_path


def test_extract_keeps_outcomes_and_drops_task_text(raw, tmp_path):
    episodes, runs = e6.extract(raw)
    assert len(episodes) == 12 and [r["human_cost"] for r in runs] == [0.5, 3.0]
    assert SECRET not in json.dumps(episodes) and SECRET not in json.dumps(runs)
    e = next(e for e in episodes if e["policy"] == "always_ask" and e["task_id"] == "P/0#1a" and e["human_cost"] == 0.5)
    assert e["problem_id"] == "P/0" and e["category"] == "1a" and e["ask_price"] == 7.0
    assert [x["action"] for x in e["events"]] == ["test", "ask", "debug", "submit"]
    assert e["events"][0]["passed"] is False and e["events"][1]["hint"] == "Q and A"
    assert e["versions"][1] == {"code": "code1", "call": {"raw_response": "r1"}}
    out = tmp_path / "x" / "episodes.jsonl.gz"
    e6.write_episodes(episodes, runs, out)
    assert e6.read_episodes(out) == episodes and (out.parent / "runs.json").exists()


def test_extract_refuses_a_cost_folder_that_disagrees_with_its_manifest(raw):
    run = next((raw / "human_cost_3").iterdir())
    manifest = json.loads((run / "manifest.json").read_text())
    manifest["settings"]["human_cost"] = 1.3
    (run / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        e6.extract(raw)


def test_summary_is_per_problem_means_and_paired_differences(raw):
    episodes, _ = e6.extract(raw)
    s = e6.summarize(episodes)
    assert s["n_problems"] == 2 and s["human_costs"] == [0.5, 3.0]
    cheap = s["strata"]["all"]["0.5"]
    assert cheap["policies"]["fixed_retry"]["correct"]["est"] == pytest.approx(0.5)
    assert cheap["policies"]["always_ask"]["utility"]["est"] == pytest.approx((43.5 - 7.0 + 48.0) / 2)
    assert cheap["policies"]["pomdp"]["asks_share_of_visible_failures"] == 1.0
    assert cheap["policies"]["pomdp"]["asks_before_first_repair"] == 1.0
    d = cheap["differences"]["pomdp - fixed_retry"]
    assert d["utility"]["est"] == pytest.approx((43.5 - 7.0 + 56.5) / 2) and d["utility"]["n_pairs"] == 2
    assert d["correct"]["est"] == pytest.approx(0.5)
    dear = s["strata"]["all"]["3.0"]
    assert dear["policies"]["pomdp"]["asks_share_of_visible_failures"] == 0.0
    assert dear["differences"]["pomdp - always_ask"]["utility"]["est"] == pytest.approx((-56.5 - (43.5 - 19.5)) / 2)
    # strata: the placebo problem has no visible failure and nobody asks
    placebo = s["strata"]["original"]["0.5"]["policies"]["always_ask"]
    assert placebo["visible_failures"] == 0 and placebo["asks_share_of_episodes"] == 0.0
    assert s["strata"]["damaged"]["0.5"]["policies"]["always_ask"]["correct"]["n_problems"] == 1
    assert "== damaged, human cost 3.0" in e6.text_report(s)


def test_repricing_a_fixed_policy_changes_only_the_ask_price(raw):
    episodes, _ = e6.extract(raw)
    s = e6.summarize(episodes)
    in_run = s["strata"]["all"]["3.0"]["policies"]["always_ask"]["utility"]["est"]
    assert s["strata"]["all"]["3.0"]["repriced_fixed"]["always_ask"]["est"] == pytest.approx(in_run)
    assert (s["strata"]["all"]["3.0"]["repriced_fixed"]["fixed_retry"]["est"]
            == pytest.approx(s["strata"]["all"]["0.5"]["policies"]["fixed_retry"]["utility"]["est"]))


def test_reproducibility_counts_identical_episodes_across_cost_runs(raw):
    episodes, _ = e6.extract(raw)
    r = e6.reproducibility(episodes)
    assert r["fixed_retry"] == {"n": 2, "identical_episode": 1.0, "identical_first_code": 1.0, "same_correctness": 1.0}
    assert r["pomdp"]["identical_episode"] == 0.5 and r["pomdp"]["same_correctness"] == 0.5


def test_a_task_cut_short_by_an_error_is_dropped_for_every_policy_and_cost(raw):
    # P/0#1a loses its pomdp episode in the dearer run: the trajectory exists, the utility does not
    run = next((raw / "human_cost_3").iterdir())
    (run / "task000-rep0-pomdp" / "utility.json").unlink()
    episodes, runs = e6.extract(raw)
    assert len(episodes) == 11
    assert runs[1]["unfinished_episodes"] == [{"task_id": "P/0#1a", "repeat": 0, "policy": "pomdp"}]
    assert runs[0]["unfinished_episodes"] == []
    assert e6.complete_tasks(episodes) == {"P/1#original"}
    s = e6.summarize(episodes)
    assert s["task_set"]["tasks_complete"] == 1 and s["task_set"]["tasks_incomplete"] == ["P/0#1a"]
    assert s["task_set"]["incomplete_by_category"] == {"1a": 1} and s["n_tasks"] == 1 and s["n_episodes"] == 6
    assert "damaged" not in s["strata"]
    assert s["strata"]["all"]["0.5"]["policies"]["fixed_retry"]["correct"]["est"] == 1.0
    everything = e6.summarize(episodes, complete_only=False)
    assert everything["n_episodes"] == 11 and everything["task_set"]["tasks_incomplete"] == ["P/0#1a"]
    assert everything["strata"]["all"]["0.5"]["policies"]["fixed_retry"]["correct"]["est"] == pytest.approx(0.5)
    assert "1 incomplete" in e6.text_report(s)

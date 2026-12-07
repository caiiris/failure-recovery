"""Offline cost arithmetic/cohort tests; manufactured rows stay temporary."""
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from repro.analysis import measured_costs as m


def row(problem, rule, fold, repeat=0, penalty=25.0, actions=None, correct=True, task=None):
    actions = actions or ["submit"]
    item = {"task_id": task or problem, "problem_id": problem, "fold": fold, "repeat": repeat,
            "policy": rule, "kind": "rules", "correct": correct,
            "submitted": actions[-1] == "submit", "give_up_penalty": penalty, "human_cost": 1.3,
            "actions": actions, "tests_passed": [], "versions": [], "final_version": 0,
            "initial_correct": correct,
            **{field: actions.count(action) for action, field in m.ACTION_FIELDS.items()}}
    item["utility"] = m.price(m.features(item), 50.0, 4.5, penalty)[0]
    return item


def rows():
    return [row(f"p{fold}", rule, fold, penalty=penalty)
            for fold in range(2) for rule in m.RULES for penalty in (0.0, 25.0, 50.0)]


def write(path, records):
    with gzip.open(path, "wt") as handle:
        for item in records:
            handle.write(json.dumps(item) + "\n")
    return path


def test_ask_question_reprices_with_model_cost_and_generation_stays_free():
    source = row("p", "always_ask", 0, actions=["test", "debug", "test", "ask", "debug", "test", "submit"])
    values = m.features(source)
    assert values["charged_model_calls"] == 3
    assert m.price(values, 50, 4.5, 25) == (24.0, 26.0)
    assert m.price(values, 50, 10, 25) == (7.5, 42.5)
    assert m.price(m.features(row("p", "submit_untested", 0)), 50, 20, 25) == (50.0, 0.0)
    stopped = row("p", "test_only", 0, actions=["test", "give_up"], correct=False)
    assert m.price(m.features(stopped), 90, 20, 25) == (-27.0, 2.0)


def test_price_duplicate_rows_are_not_new_episodes(tmp_path):
    path = write(tmp_path/"episodes.jsonl.gz", rows())
    loaded, checks = m.load_rules(path)
    assert len(loaded) == 12
    assert checks["input_rows"] == 36
    assert checks["price_duplicate_rows_removed"] == 24
    assert checks["units_per_rule"] == 2


def test_changed_behavior_or_bad_action_counts_are_refused(tmp_path):
    source = rows()
    changed = row("p0", m.RULES[0], 0, penalty=25, correct=False)
    source[1] = changed
    with pytest.raises(ValueError, match="changed its recorded behavior"):
        m.load_rules(write(tmp_path/"changed.gz", source))
    source = rows()
    source[0]["n_debug"] = 1
    with pytest.raises(ValueError, match="action counts"):
        m.load_rules(write(tmp_path/"counts.gz", source))


def test_missing_rule_units_fold_leakage_and_wrong_source_utility_are_refused(tmp_path):
    source = [item for item in rows() if not (item["problem_id"] == "p0" and item["policy"] == "always_ask")]
    with pytest.raises(ValueError, match="same task/repeat cohort"):
        m.load_rules(write(tmp_path/"missing.gz", source))
    source = rows()
    for item in source:
        if item["policy"] == "always_ask":
            item["fold"] = 7
    with pytest.raises(ValueError, match="multiple folds"):
        m.load_rules(write(tmp_path/"fold.gz", source))
    source = rows()
    source[0]["utility"] += 1
    with pytest.raises(ValueError, match="original costs"):
        m.load_rules(write(tmp_path/"utility.gz", source))


def test_each_problem_has_equal_weight_despite_more_variants_and_repeats():
    source = [row("a", "submit_untested", 0, repeat=repeat, correct=True) for repeat in range(9)]
    source += [row("b", "submit_untested", 1, correct=False)]
    records = m.problem_features(source)
    means = m.policy_mean(records, 50, 4.5, 25)
    assert means["correct_submitted"] == .5
    assert means["mean_utility"] == 0.0
    assert means["n_units"] == 10 and means["n_problems"] == 2


def test_crossfit_best_rule_never_uses_its_held_out_fold_to_choose():
    records = []
    for fold in range(3):
        for number in range(4):
            for rule in m.RULES:
                utility = -10
                if rule == "fixed_retry":
                    utility = 0 if fold == 0 else 10
                if rule == "test_only":
                    utility = 20 if fold == 0 else 5
                records.append({"problem_id":f"p{fold}-{number}", "fold":fold, "policy":rule, "n_units":1,
                                **{feature:0.0 for feature in m.FEATURES},
                                "correct_submitted":(utility+50)/100, "submitted":1.0})
    cell, selected = m.grid_cell(records, 50, 4.5, 25)
    assert cell["crossfit_best"]["choices_by_fold"] == {"0":"fixed_retry", "1":"test_only", "2":"test_only"}
    assert len(selected) == 12
    assert cell["crossfit_best"]["mean_utility"] == pytest.approx(10/3)


def test_exact_training_ties_use_the_same_alphabetical_rule_as_e1():
    records = m.problem_features([row(f"p{fold}", rule, fold) for fold in range(2) for rule in m.RULES])
    cell, _ = m.grid_cell(records, 50, 4.5, 25)
    assert cell["crossfit_best"]["choices_by_fold"] == {"0": min(m.RULES), "1": min(m.RULES)}


def test_bootstrap_is_paired_by_problem_and_reproducible():
    left = [{"problem_id":p,"n_units":units,**{feature:0.0 for feature in m.FEATURES},
             "correct_submitted":correct,"submitted":1.0} for p,units,correct in (("a",9,.6),("b",1,.5))]
    right = [{**item,"correct_submitted":.5} for item in left]
    first = m.bootstrap_difference(left,right,50,4.5,25,1000,np.random.default_rng(238))
    second = m.bootstrap_difference(left,right,50,4.5,25,1000,np.random.default_rng(238))
    assert first == second
    assert first["mean"] == 5.0 and first["n_problems"] == 2 and first["n_pairs"] == 10
    assert first["lo"] <= first["mean"] <= first["hi"]


def test_only_recorded_rules_appear_in_grid_and_anchor_outputs(tmp_path):
    source = rows()+[{"policy":"pomdp","kind":"plan"},{"policy":"probe_repair_pass","kind":"rules"}]
    path = write(tmp_path/"episodes.gz",source)
    report = m.analyze(path,"humanevalcomm",bootstrap=100)
    assert len(report["grid"]) == 20
    assert len(report["anchors"]) == 1
    assert set(report["grid"][0]["policies"]) == set(m.RULES)
    assert report["validation"]["excluded_policy_rows"] == {"pomdp":1,"probe_repair_pass":1}
    assert "reoptimization" in report["evaluation"]
    assert len(report["source"]["sha256"]) == 64
    json_path,csv_path = m.write_outputs(report,tmp_path/"eval")
    assert json.loads(json_path.read_text())["kind"] == "recorded_fixed_rule_cost_sweep_v1"
    assert "best_rule_crossfit" in csv_path.read_text()
    with pytest.raises(FileExistsError):
        m.write_outputs(report,tmp_path/"eval")


def test_custom_give_up_grid_is_scoring_only_and_invalid_grids_fail(tmp_path):
    source = rows()
    path = write(tmp_path/"episodes.gz",source)
    report = m.analyze(path,"lcb_user",verify_costs=(50,),model_costs=(4.5,),penalties=(0,25,50),bootstrap=100)
    assert len(report["grid"]) == 3 and len(report["anchors"]) == 3
    for bad in (-1,float("nan"),float("inf")):
        with pytest.raises(ValueError):
            m.analyze(path,"lcb_user",verify_costs=(bad,),anchors=(),bootstrap=100)
    with pytest.raises(ValueError,match="anchor"):
        m.analyze(path,"lcb_user",verify_costs=(5,),bootstrap=100)
    with pytest.raises(ValueError,match="positive bootstrap"):
        m.analyze(path,"lcb_user",bootstrap=0)

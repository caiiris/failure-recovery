"""Checks for problem weighting and the saved-episode comparisons."""
import numpy as np
import pytest

from repro.analysis.final_evaluation import (POLICIES, bootstrap_weights, choose_rules,
    compare, estimate, group_policies, problem_values)


def row(problem, task, policy, value, fold=0):
    return {"problem_id": problem, "task_id": task, "repeat": 0, "policy": policy,
            "fold": fold, "utility": value, "correct": True, "submitted": True}


def test_variants_do_not_overweight_one_problem():
    rows = [row("a", "a1", "pomdp", 0), row("a", "a2", "pomdp", 0),
            row("b", "b1", "pomdp", 10)]
    means = problem_values(rows, ("utility",))
    assert np.mean(list(means.values())) == 5


def test_rule_choice_excludes_the_evaluated_fold():
    groups = {}
    for policy in POLICIES:
        groups[policy] = [row("a", "a", policy, 0, 0), row("b", "b", policy, 0, 1)]
    groups["fixed_retry"][0]["utility"] = 100
    groups["test_only"][1]["utility"] = 100
    _, chosen = choose_rules(groups)
    assert chosen == {0: "test_only", 1: "fixed_retry"}


def test_paired_difference_uses_same_problem_and_episode():
    left = [row("a", "a", "pomdp", 12), row("b", "b", "pomdp", 3)]
    right = [row("b", "b", "fixed_retry", 1), row("a", "a", "fixed_retry", 10)]
    result = compare(left, right, ("utility",), bootstrap_weights(2, 100, 1))["utility"]
    assert result["mean"] == result["lo"] == result["hi"] == 2
    assert result["n_pairs"] == result["n_problems"] == 2


def test_missing_pairs_are_rejected():
    with pytest.raises(ValueError, match="Missing"):
        compare([row("a", "a", "pomdp", 1)], [], ("utility",), np.ones((100, 1)))


def test_duplicate_and_incomplete_policy_cohorts_are_rejected():
    rows = [row("a", "a", p, 0) for p in POLICIES]
    with pytest.raises(ValueError, match="Duplicate"):
        group_policies(rows + [rows[0]])
    rows[-1] = row("b", "b", POLICIES[-1], 0, 1)
    with pytest.raises(ValueError, match="Incomplete"):
        group_policies(rows)


def test_bootstrap_is_repeatable_and_adjusted_interval_is_wider():
    weights = bootstrap_weights(4, 1000, 238)
    assert np.array_equal(weights, bootstrap_weights(4, 1000, 238))
    result = estimate(np.array([0, 1, 4, 9]), weights, family_size=6)
    assert result["family_ci95"]["lo"] <= result["lo"]
    assert result["family_ci95"]["hi"] >= result["hi"]


def test_one_task_cannot_refer_to_different_problems():
    rows = [row("a", "shared", p, 0) for p in POLICIES]
    rows[-1]["problem_id"] = "different"
    with pytest.raises(ValueError, match="task maps"):
        group_policies(rows)

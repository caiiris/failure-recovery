"""E1 tables (repro/analysis/e1_summary.py): units, pairing, the cross-fitted best rule, strata."""
import numpy as np
import pytest

from repro.analysis import e1_summary as s


def row(problem, policy, utility, fold=0, repeat=0, task=None, penalty=0.0, human_cost=1.3, stratum="pre_easy",
        correct=True, submitted=True):
    return {"task_id": task or problem, "problem_id": problem, "fold": fold, "stratum": stratum, "repeat": repeat,
            "policy": policy, "kind": "plan" if policy in s.PLANNERS else "rules", "give_up_penalty": penalty,
            "human_cost": human_cost, "utility": utility, "correct": correct, "submitted": submitted,
            "n_test": 1, "n_debug": 0, "n_resample": 0, "n_rollback": 0, "n_ask": 0}


def rng():
    return np.random.default_rng(0)


def test_a_problem_counts_once_however_many_episodes_it_has():
    rows = [row("a", "pomdp", 10.0, repeat=i) for i in range(9)] + [row("b", "pomdp", 0.0)]
    assert s.boot(s.problem_means(rows, "utility"), rng())["mean"] == 5.0


def test_differences_use_only_the_pairs_both_policies_ran():
    rows = [row(p, "pomdp", 12.0) for p in "abc"] + [row(p, "fixed_retry", 10.0) for p in "ab"]
    d = s.paired([r for r in rows if r["policy"] == "pomdp"], [r for r in rows if r["policy"] == "fixed_retry"],
                 "utility", rng())
    assert (d["mean"], d["lo"], d["hi"], d["n_pairs"], d["n_problems"]) == (2.0, 2.0, 2.0, 2, 2)


def test_the_best_rule_for_a_fold_is_chosen_on_the_other_folds():
    rows = []
    for fold in range(3):
        for i in range(4):
            problem = f"p{fold}{i}"
            # fixed_retry is best everywhere except on fold 0, where test_only happens to win
            rows.append(row(problem, "fixed_retry", 0.0 if fold == 0 else 10.0, fold))
            rows.append(row(problem, "test_only", 20.0 if fold == 0 else 5.0, fold))
            rows.append(row(problem, "pomdp", 10.0, fold))
    by = {p: [r for r in rows if r["policy"] == p] for p in ("fixed_retry", "test_only")}
    comparator, chosen = s.best_rule_crossfit(by, ["fixed_retry", "test_only"])
    assert chosen[0] == "fixed_retry"        # not test_only, which wins only on fold 0 itself
    assert chosen[1] == chosen[2] == "test_only"   # fold 0's 20 lifts test_only's mean on the other folds
    assert len(comparator) == 12
    t = s.table(rows, rng())
    primary = t["differences"]["pomdp - best_rule_crossfit"]
    assert primary["primary"] and primary["utility"]["mean"] == pytest.approx((10 + 5 + 5) / 3, abs=1e-3)
    assert not t["differences"]["pomdp - fixed_retry"]["primary"]


def test_settings_strata_and_tasks_without_a_user():
    rows = []
    for i in range(6):
        problem, fold = f"HumanEval/{i}", i % 2
        for task, user in ((f"{problem}#1a", True), (f"{problem}#original", False)):
            for penalty in (0.0, 50.0):
                cost = 1.3 if user else None
                rows.append(row(problem, "pomdp", 8.0 - penalty / 10, fold, task=task, penalty=penalty, human_cost=cost))
                rows.append(row(problem, "fixed_retry", 5.0, fold, task=task, penalty=penalty, human_cost=cost))
                if user:
                    rows.append(row(problem, "always_ask", 6.0, fold, task=task, penalty=penalty, human_cost=cost))
        rows.append(row(problem, "probe_repair_pass", 99.0, fold, task=f"{problem}#1a"))
    rows = [r for r in rows if r["policy"] not in s.PROBES]
    out = s.summarize(rows, "humanevalcomm")
    assert [(x["give_up_penalty"], x["human_cost"]) for x in out["settings"]] == [(0.0, 1.3), (50.0, 1.3)]
    first = out["settings"][0]
    assert "probe_repair_pass" not in first["policies"]
    assert first["policies"]["pomdp"]["n_episodes"] == 12 and first["policies"]["always_ask"]["n_episodes"] == 6
    assert first["differences"]["pomdp - always_ask"]["utility"]["n_pairs"] == 6     # only tasks with a user
    assert first["differences"]["pomdp - fixed_retry"]["utility"]["n_pairs"] == 12
    assert set(first["strata"]["category"]) == {"1a", "original"}
    assert out["settings"][1]["policies"]["pomdp"]["utility"]["mean"] == 3.0
    assert out["completeness"]["units"] == 12 and out["completeness"]["units_with_user"] == 6
    assert "PRIMARY" in s.render(out)


def test_lcb_strata_are_release_and_difficulty():
    assert s.strata_of(row("1", "pomdp", 0.0, stratum="post_hard"), "lcb_user") == {"release": "post", "difficulty": "hard"}

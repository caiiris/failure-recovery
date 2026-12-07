import pytest

from repro.analysis import cost_replay as cr
from repro.analysis import cost_tables as ct

TARA = cr.COLUMNS["tara"]


def test_score_matches_r5_utility_at_her_column():
    counts = {"test": 2, "debug": 1, "ask": 1}
    # R5: 100 correct - 50 submitted - 2 tests (2 each) - one call (4.5) - ask (6.5 + 4.5)
    assert cr.score(counts, "submit", True, TARA, 25) == pytest.approx(100 - 50 - 4 - 4.5 - 11)
    assert cr.score(counts, "give_up", False, TARA, 25) == pytest.approx(-25 - 4 - 4.5 - 11)


def test_oracle_methods_pay_every_verification_and_g_when_nothing_is_found():
    p = cr.Point(5, 10, c_test=1, c_rollback=0)
    assert cr.score({"verify": 2, "resample": 1}, "found", True, p, 50) == pytest.approx(100 - 10 - 10)
    assert cr.score({"verify": 3, "resample": 2}, "give_up", False, p, 50) == pytest.approx(-50 - 15 - 20)


def meta(task, rep, fold=0):
    return {"task_id": task, "problem_id": task, "fold": fold, "stratum": "all", "repeat": rep}


def test_paper_gate_takes_the_next_first_attempt_and_gives_up_after_three():
    pools = {"t": [{"Y": 0, "L2_public_tests": False, "L0_syntax": True, "patch_id": 0},
                   {"Y": 1, "L2_public_tests": True, "L0_syntax": True, "patch_id": 1},
                   {"Y": 0, "L2_public_tests": False, "L0_syntax": True, "patch_id": 2}],
             "u": [{"Y": 0, "L2_public_tests": False, "L0_syntax": True, "patch_id": r} for r in range(3)]}
    m = {(t, r): meta(t, r, fold=i) for i, t in enumerate(pools) for r in range(3)}
    rows = cr.paper_episodes(pools, m, {"t": 0, "u": 1}, [TARA], [25.0])
    gate = {(e["task_id"], e["repeat"]): e for e in rows if e["policy"] == "gate_test"}
    # repeat 0 starts from candidate 0: test (fail), next (4.5), test (pass), submit correct
    assert gate[("t", 0)]["utility"] == pytest.approx(100 - 50 - 2 - 4.5 - 2)
    # repeat 1 starts from its own first attempt, which passes
    assert gate[("t", 1)]["utility"] == pytest.approx(100 - 50 - 2)
    # nothing passes: three tests, two calls, give up
    assert gate[("u", 0)]["utility"] == pytest.approx(-25 - 6 - 9) and not gate[("u", 0)]["submitted"]


def test_give_up_now_is_minus_g():
    rows = cr.rule_episodes([], {("t", 0): meta("t", 0)}, [TARA], [0.0, 25.0])
    assert [e["utility"] for e in rows] == [0.0, -25.0]


def test_replay_tape_refuses_calls_it_does_not_hold(tmp_path):
    tape = cr.ReplayTape(tmp_path, "replay")
    with pytest.raises(cr.OffTape):
        tape.call("t", 0, "repair", ("a", "b"), 0, lambda seed: {"code": "x"})
    with pytest.raises(cr.OffTape):
        tape.visible("t", "code", lambda: {"passed": True})


def test_best_fixed_rule_is_chosen_on_the_other_folds():
    point = TARA.name
    # rule a is better on fold 0's problem, rule b on fold 1's: each fold gets the other's winner
    cells = {}
    for rule in ct.FIXED:
        cells[f"{rule}|{point}|0"] = {"p0": [1, 0, -100.0, -100.0, 0, 1], "p1": [1, 0, -100.0, -100.0, 0, 1]}
    cells[f"test_only|{point}|0"] = {"p0": [1, 0, 10.0, 10.0, 1, 1], "p1": [1, 0, 0.0, 0.0, 0, 1]}
    cells[f"fixed_retry|{point}|0"] = {"p0": [1, 0, 0.0, 0.0, 0, 1], "p1": [1, 0, 10.0, 10.0, 1, 1]}
    data = {"cells": cells, "fold_of_problem": {"p0": 0, "p1": 1}}
    values, chosen = ct.best_fixed(data, point, 0.0)
    assert chosen == {"0": "fixed_retry", "1": "test_only"}
    assert values["p0"][0] == 0.0 and values["p1"][0] == 0.0

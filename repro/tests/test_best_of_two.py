from repro.analysis.best_of_two import diff_ci, mean_of, rows_by_problem


def rec(y, pub):
    # a fake F1 record, strict label is Y and public
    return {"Y": y, "L2_public_tests": pub}


def toy():
    # problem "a": try 0 failed. its repairs are [0, 1]. the other tries (1, 2) are right and wrong
    # problem "b": try 1 failed. its repairs are [0, 0]. the other tries (0, 2) are both wrong
    by = {
        "a": {0: rec(0, 0), 1: rec(1, 1), 2: rec(0, 0)},
        "b": {0: rec(0, 0), 1: rec(0, 0), 2: rec(0, 0)},
    }
    pool = {"a": [0], "b": [1]}
    rep = {("a", 0): [0, 1], ("b", 1): [0, 0]}
    return by, pool, rep


def test_rows_by_hand():
    by, pool, rep = toy()
    byp = rows_by_problem(by, pool, rep)
    # a: best of 2 repair 1, best of 2 fresh 1 (try 1 is right), one repair 0.5, one fresh 0.5
    assert byp["a"] == [(1, 1, 0.5, 0.5)]
    # b: nothing works
    assert byp["b"] == [(0, 0, 0.0, 0.0)]


def test_mean_of_by_hand():
    by, pool, rep = toy()
    byp = rows_by_problem(by, pool, rep)
    assert mean_of(byp, ["a", "b"], 0) == 0.5
    assert mean_of(byp, ["a", "b"], 2) == 0.25


def test_diff_zero_when_same():
    by, pool, rep = toy()
    byp = rows_by_problem(by, pool, rep)
    # best of 2 repair and best of 2 fresh are equal here, so the difference is exactly 0
    est, lo, hi = diff_ci(byp, 0, 1, n_boot=50)
    assert est == 0.0 and lo == 0.0 and hi == 0.0

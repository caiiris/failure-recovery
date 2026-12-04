from repro.analysis.fresh_vs_repair import boot, fresh_after_failed, second_try_after_failed_first, ok_strict


def rec(y, pub):
    return {"Y": y, "L2_public_tests": pub}


# problem a: try 0 fails, tries 1 and 2 are right. problem b: all three fail.
BY = {
    "a": {0: rec(0, False), 1: rec(1, True), 2: rec(1, True)},
    "b": {0: rec(0, False), 1: rec(0, False), 2: rec(0, False)},
}


def test_second_try_by_hand():
    rows = second_try_after_failed_first(BY, ["a", "b"], ok_strict)
    # both first tries fail, second try right on a only
    assert rows == [(1, 1), (0, 1)]


def test_fresh_other_tries_by_hand():
    pool = {"a": [0], "b": [0, 1, 2]}
    rows = fresh_after_failed(BY, pool, ok_strict, "other_tries")
    # a: other two tries both right -> 1.0 out of 1 failed try. b: nothing right -> 0 out of 3
    assert rows == [(1.0, 1), (0.0, 3)]


def test_all_three_samples_counts_the_failed_try_too():
    pool = {"a": [0]}
    rows = fresh_after_failed(BY, pool, ok_strict, "all_three_samples")
    # 2 of 3 samples right, the failed one is in the average, so 2/3 not 1
    assert abs(rows[0][0] - 2 / 3) < 1e-9


def test_boot_estimate_is_ratio_of_sums():
    r = boot([(1, 1), (0, 3)])
    assert abs(r["est"] - 0.25) < 1e-9

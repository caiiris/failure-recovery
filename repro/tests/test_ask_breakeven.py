from repro.analysis.ask_breakeven import diff_ci, rate


# two problems, two samples each
BASE = {"a": [0, 0], "b": [1, 0]}      # 1 of 4 right
HELP = {"a": [1, 0], "b": [1, 1]}      # 3 of 4 right


def test_rate_by_hand():
    assert rate(BASE, ["a", "b"]) == 0.25
    assert rate(HELP, ["a", "b"]) == 0.75


def test_diff_point_estimate():
    est, lo, hi = diff_ci(HELP, BASE)
    assert abs(est - 0.5) < 1e-9
    assert lo <= est <= hi


def test_no_difference_gives_zero():
    est, lo, hi = diff_ci(BASE, BASE)
    assert est == 0 and lo == 0 and hi == 0

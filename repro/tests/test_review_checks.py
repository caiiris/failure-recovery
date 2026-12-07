import numpy as np

from repro.analysis import review_checks as rc


def test_family_holds_r5_rules_once_each():
    names = [r.name for r in rc.family()]
    assert len(names) == len(set(names)) == 23
    extended = [r.name for r in rc.extended_family()]
    assert extended[:23] == names and len(set(extended)) == 35
    for spec in rc.AS_R5.values():
        assert spec.name in names


def test_rates_from_counts_reproduce_the_fitted_rates():
    counts = {"initial_correct": [1, 2], "false_pass": [0, 0], "preserve_correct": [3, 4],
              "false_pass_repaired": [0, 2], "resample_success": [1, 8], "repair_after_pass": [0, 1],
              "false_pass_after_pass": [2, 2], "plain_1": [2, 8], "plain_2": [1, 4], "plain_3": [0, 2],
              "ask_first": [3, 6], "ask_later": [1, 4]}
    r = rc.rates_from_counts(counts)
    assert r["initial_correct"] == 2 / 4 and r["false_pass"] == 1 / 2
    assert r["plain"] == (3 / 10, 2 / 6, 1 / 4)
    assert r["constant_repair"] == 4 / 16 and r["constant_ask"] == 5 / 12


def test_scaled_rates_stay_probabilities():
    r = rc.scaled({"plain": (0.8, 0.1, 0.0), "ask_first": 0.9}, ("plain", "ask_first"), 1.5)
    assert r["plain"] == (0.95, 0.15000000000000002, 0.001) and r["ask_first"] == 0.95


def test_simultaneous_intervals_are_wider_than_one_cell():
    rng = np.random.default_rng(0)
    diffs = {f"c{i}": {p: float(v) for p, v in enumerate(rng.normal(0, 1, 200))} for i in range(10)}
    s = rc.simultaneous(diffs, np.random.default_rng(1))
    assert s["n_live"] == 10 and 2.3 < s["critical_value"] < 3.5


def test_simultaneous_ignores_cells_without_variance():
    diffs = {"a": {0: 0.0, 1: 0.0}, "b": {0: 0.0, 1: 0.0}}
    s = rc.simultaneous(diffs, np.random.default_rng(0))
    assert s["n_live"] == 0 and s["cells"]["a"] == {"mean": 0.0, "lo": 0.0, "hi": 0.0}

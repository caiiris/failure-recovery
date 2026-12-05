"""Q7 comparison with S* (repro/analysis/sstar_compare.py) on synthetic records."""
from repro.analysis import sstar_compare as sc


def rec(q, patch, ok):
    return {"instance_id": q, "patch_id": patch, "L2_public_tests": ok, "Y": int(ok)}


def test_fraction_fixed_uses_all_failures_and_fresh_uses_other_attempts():
    records = [rec("a", 0, False), rec("a", 1, True), rec("a", 2, False),  # 2 failures
               rec("b", 0, False), rec("b", 1, False), rec("b", 2, False)]  # 3 failures
    rows = [{"key": f"{q}_p{p}", "instance_id": q, "patch_id": p, "condition": c,
             "rounds": [{"code": "x"}, {"code": "y"}]}
            for q, p in (("a", 0), ("b", 0)) for c in sc.CONDITIONS]
    graded = {(r["key"], r["condition"], k): (r["instance_id"] == "a" and k >= 2) for r in rows for k in sc.ROUNDS}
    problems = sc.per_problem(records, rows, graded, {"a": "easy", "b": "hard"})
    assert problems["a"]["failures"] == 2 and problems["a"]["pool"] == 1 and problems["a"]["fresh"] == {1: 0.5, 2: 1.0}
    s = sc.summarize(problems)
    assert s["n_failures"] == 5 and s["n_pool"] == 2
    assert s["all"]["multi_none_r1"]["fraction_of_failures_fixed_pct"]["est"] == 0
    assert s["all"]["multi_none_r2"]["fraction_of_failures_fixed_pct"]["est"] == 20  # 1 of 5 failures
    assert s["all"]["multi_none_r2"]["pool_repair_pct"]["est"] == 50
    assert s["all"]["fresh_2"]["fraction_of_failures_fixed_pct"]["est"] == 20
    assert round(s["sstar"]["fraction_of_failures_fixed_pct"]) == 23


def test_round_code_carries_the_last_round_forward():
    row = {"rounds": [{"code": "a"}, {"code": "b"}]}
    assert sc.round_code(row, 1) == "a" and sc.round_code(row, 3) == "b"

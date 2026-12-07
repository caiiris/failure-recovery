"""repro.analysis.sibling_agreement: value comparison, mutated inputs, the subprocess, detector math."""
import random

from repro.analysis import sibling_agreement as sa


def test_canon_treats_equal_numbers_alike_and_keeps_types_apart():
    assert sa.canon(1) == sa.canon(1.0)
    assert sa.canon(0.1 + 0.2) == sa.canon(0.3)
    assert sa.canon([1, 2]) != sa.canon((1, 2))
    assert sa.canon("1") != sa.canon(1)
    assert sa.canon({"b": 1, "a": 2}) == sa.canon({"a": 2, "b": 1})
    assert sa.canon({2, 1}) == sa.canon({1, 2})


def test_mutants_are_new_distinct_and_repeatable():
    visible = [[[1, 2, 3], 5], ["abc", 2]]
    a = sa.mutants(visible, "task")
    assert a == sa.mutants(visible, "task")
    assert a != sa.mutants(visible, "other task")
    reprs = [repr(x) for x in a]
    assert len(set(reprs)) == len(reprs)
    assert not set(reprs) & {repr(v) for v in visible}
    assert all(len(x) in (2,) for x in a)
    assert len(a) == 2 * sa.MUTANTS_PER_TEST


def test_mutate_keeps_the_type():
    rng = random.Random(0)
    for v in (3, 2.5, "hello", [1, 2, 3], (1, 2), {"a": 1}, True):
        for _ in range(20):
            assert type(sa.mutate(v, rng)) is type(v)


def test_visible_args_assert_reads_literal_arguments():
    lines = ["assert (_got := f([1, 2], 'x')) == 3, f'f returned {_got!r}'",
             "assert (_got := f(g(1))) == 3, 'not a literal'"]
    assert sa.visible_args_assert(lines) == [[[1, 2], "x"]]


HIDDEN = '''
def assertion(out, exp, atol):
    assert out == exp

def check(candidate):
    inputs = [[1], [2], [3]]
    results = [2, 4, 6]
    for i, (inp, exp) in enumerate(zip(inputs, results)):
        assertion(candidate(*inp), exp, 0)

check(double)
'''


def job(code, **kw):
    return {"budget": 10, "limit_hidden": 1, "limit_mutated": 1, "method": None, "entry_point": "double",
            "json_roundtrip": False, "json_args": False, "hidden_check": HIDDEN,
            "mutated_args": ["[5]", "[0]"], "code": code, **kw}


def test_worker_records_every_hidden_input_and_does_not_stop_at_a_failure():
    good = sa.run_job(job("def double(x):\n    return 2 * x\n"))
    bad = sa.run_job(job("def double(x):\n    print('noise')\n    return x * x\n"))
    assert good["hidden_ok"] == [True, True, True]
    assert bad["hidden_ok"] == [False, True, False]
    assert good["mutated"] == [sa.short_hash(10), sa.short_hash(0)]
    assert sa.differ(good["hidden"], bad["hidden"]) is True
    assert sa.differ(good["mutated"], bad["mutated"]) is True       # 10 vs 25


def test_worker_marks_errors_and_time_limits():
    slow = sa.run_job(job("def double(x):\n    while x == 5:\n        pass\n    return [][0]\n"))
    assert slow["mutated"] == [sa.TIMEOUT, sa.ERROR]
    assert slow["hidden_ok"] == [False, False, False]
    broken = sa.run_job(job("def double(x:\n"))
    assert broken["fatal"] == "SyntaxError" and broken["hidden"] == []


def test_worker_lcb_style_method_and_json_arguments():
    code = "class Solution:\n    def f(self, a, b):\n        return (a + b, a)\n"
    out = sa.run_job({"budget": 10, "limit_hidden": 1, "limit_mutated": 1, "method": "f", "entry_point": None,
                      "json_roundtrip": True, "json_args": True, "hidden_args": ["[1, 2]"],
                      "mutated_args": ["[3, 4]"], "code": code})
    assert out["hidden"] == [sa.short_hash([3, 1])]      # tuple becomes a list, as in the grader
    assert out["mutated"] == [sa.short_hash([7, 3])]


def test_differ_ignores_skipped_inputs():
    assert sa.differ(["a", sa.SKIP], ["a", "b"]) is False
    assert sa.differ([sa.SKIP], ["a"]) is None
    assert sa.differ(["a", "b"], ["a", "c"]) is True


def attempt(repeat, sha, vis, hid, mutated, hidden):
    return {"repeat": repeat, "sha": sha, "visible_passed": vis, "hidden_passed": hid,
            "mutated": mutated, "hidden": hidden, "hidden_ok": [hid] * len(hidden), "fatal": None}


def toy_tasks():
    # task 1: wrong attempt that passes; one sibling differs on a mutated input, one fails visible tests
    t1 = {"task_id": "t1", "problem_id": "p1", "attempts": [
        attempt(0, "a", True, False, ["x", "y"], ["h1"]),
        attempt(1, "b", True, True, ["x", "z"], ["h2"]),
        attempt(2, "c", False, False, ["q", "q"], ["h3"])]}
    # task 2: three correct attempts that agree everywhere
    t2 = {"task_id": "t2", "problem_id": "p2", "attempts": [
        attempt(r, s, True, True, ["x", "y"], ["h1"]) for r, s in enumerate("abb")]}
    return [t1, t2]


def test_detector_rates_on_a_hand_checked_case():
    rows = sa.attempt_rows(toy_tasks())
    assert len(rows) == 5 and sum(r["wrong"] for r in rows) == 1
    wrong = next(r for r in rows if r["wrong"])
    assert sa.flag(wrong, "vis", 1) == 0.5 and sa.flag(wrong, "vis", 2) == 1.0
    assert sa.flag(wrong, "mut", 1) == 1.0 and sa.flag(wrong, "hid", 2) == 1.0
    r = sa.rates(rows, "mut", 2)
    assert r["tpr"] == 1.0
    assert r["fpr"] == 0.25               # t1's correct attempt is flagged, t2's three are not
    assert r["p_wrong_if_flag"] == 0.5 and r["p_wrong_if_clear"] == 0.0


def test_value_of_a_flag_that_means_give_up():
    rows = sa.attempt_rows(toy_tasks())
    episodes = {(t, r): 1 for t in ("t1", "t2") for r in range(3)}
    oracle = sa.value(rows, episodes, "oracle", 0, 0.0)
    assert oracle["gross"] == 50 / 6 and oracle["net"] == oracle["gross"]
    assert sa.value(rows, episodes, "oracle", 0, 50.0)["gross"] == 0.0
    v = sa.value(rows, episodes, "mut", 2, 25.0)
    assert abs(v["gross"] - ((50 - 25) - (50 + 25)) / 6) < 1e-9          # one true flag, one false flag
    assert abs(v["net"] - (v["gross"] - (5 / 6) * 2 * (sa.COST_FRESH + sa.COST_TEST))) < 1e-9


def test_pick_largest_agreeing_group():
    picks = sa.pick_accuracy(toy_tasks())
    assert picks["p1"] == [(0.5, 0.5, 1.0)]           # two passing attempts disagree: no majority
    assert picks["p2"] == [(1.0, 1.0, 0.0)]

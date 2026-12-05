"""repro/adapters/attempt_rates.py: attempt-indexed repair rates (E3c). With a constant tuple
every decision, value and belief must equal the wrapped controller's; with falling rates the
planner and the runner's belief must use the rate of the repair being made. No model calls."""
import itertools
import json
import random
import types

import pytest

from repro.adapters import attempt_rates as ar
from repro.adapters import costs
from repro.adapters import resample as rs
from repro.adapters.run import cost_priors
from repro.tests.test_cost_patch import decisions
from repro.tests.test_resample import PROBLEM, FakeAgent, FakeSandbox

import real_policies as original

# A4, LCB medium, Qwen2.5-Coder-32B: P(repair k correct | earlier repairs failed), by the hint
# pilots' label (one hidden test held out). Used here as plausible numbers, not as results.
PRE = (0.158, 0.052, 0.013)
POST = (0.043, 0.011, 0.006)
FAST = {"allow_human": False, "reward": 100.0, "verify_cost": 5.0, "test_cost": 1.0,
        "debug_cost": 10.0, "rollback_cost": 0.0, "allow_give_up": True}


def constant(module_priors=costs.PaperPriors):
    """A module-like namespace whose Controller is ours with (p, p, p), p = priors.repair_success."""
    return types.SimpleNamespace(
        Controller=lambda kind, p: ar.AttemptRateController(kind, p, repair_rates=(p.repair_success,) * 3),
        Priors=module_priors, initial_belief=original.initial_belief, test_belief=original.test_belief)


WRAPPED = types.SimpleNamespace(Controller=costs.GiveUpController, Priors=costs.PaperPriors,
                                initial_belief=original.initial_belief, test_belief=original.test_belief)


def failed(priors):
    return original.test_belief(original.initial_belief(priors), False, priors)


@pytest.mark.parametrize("config", [
    {"allow_human": False},
    {"allow_human": False, "repair_success": 0.05, "false_pass": 0.16},
    FAST,
    {**FAST, "repair_success": 0.05, "false_pass": 0.16},
], ids=["her_defaults", "lcb_rates", "fast", "fast_lcb_rates"])
def test_constant_rates_decide_exactly_like_the_wrapped_controller(config):
    assert decisions(constant(), config) == decisions(WRAPPED, config)


def test_constant_rates_with_her_priors_are_her_controller():
    assert decisions(constant(), {"allow_human": False}) == decisions(original, {"allow_human": False})


def test_constant_rates_give_the_same_planner_values():
    p = costs.PaperPriors(initial_correct=0.3, repair_success=0.2, allow_human=False)
    ours = ar.AttemptRateController("pomdp", p, repair_rates=(0.2,))
    theirs = costs.GiveUpController("pomdp", p)
    for h, left in itertools.product(range(1, 6), range(4)):
        for action in theirs.actions(h, True, False, False, False, left):
            args = (action, failed(p), h, True, False, False, False, True, left)
            assert ours.action_value(*args) == pytest.approx(theirs.action_value(*args), abs=1e-12)


def test_constant_rates_decide_like_the_resample_controllers():
    p = costs.PaperPriors(initial_correct=0.2, repair_success=0.05, allow_human=False, max_repairs=4)
    for policy in rs.RESAMPLE_POLICIES:
        ours = ar.make_controller(policy, p, (0.05, 0.05), resample_success=0.1)
        theirs = costs.make_controller(policy, p, resample_success=0.1)
        for n, remaining, resets in itertools.product(range(5), range(6), (True, False)):
            ours.resample_resets = resets
            for history in ([{"action": "debug"}] * n, [{"action": "debug"}, {"action": "resample"}] * (n // 2)):
                state = (failed(p), remaining, True, bool(history), False, False, True, {"passed": False}, history)
                assert ours.choose(*state) == theirs.choose(*state)


def test_two_type_rates_reproduce_the_fit_and_fall():
    rates = ar.two_type_rates(0.22, 0.72)
    assert rates == pytest.approx((0.1584, 0.0527, 0.0156), abs=5e-4)  # A4 measured 15.8 / 5.2 / 1.3%
    assert list(rates) == sorted(rates, reverse=True)
    assert ar.two_type_rates(0.3, 0.5, n=1) == pytest.approx((0.15,))
    with pytest.raises(ValueError):
        ar.two_type_rates(1.0, 0.5)


def test_rates_are_validated_and_the_last_rate_repeats():
    p = costs.PaperPriors(allow_human=False)
    for bad in ((), (0.0,), (0.2, 1.0), (float("nan"),)):
        with pytest.raises(ValueError):
            ar.AttemptRateController("pomdp", p, repair_rates=bad)
    c = ar.AttemptRateController("pomdp", p, repair_rates=(0.3, 0.1))
    assert [c.repair_rate(k) for k in range(4)] == [0.3, 0.1, 0.1, 0.1]


def test_calls_keeps_states_with_different_repair_counts_apart():
    assert ar.Calls(3) == 3 and hash(ar.Calls(3)) == hash(3)
    assert ar.Calls(2, 1) != ar.Calls(2, 0) and ar.Calls(2, 1) != 2
    assert len({ar.Calls(2, 0), ar.Calls(2, 1), ar.Calls(2, 1)}) == 2
    assert ar.Calls(2, 1) > 0 and ar.Calls(2, 1) - 1 == 1


def test_count_since():
    c = ar.AttemptRateController("pomdp", costs.PaperPriors(allow_human=False), repair_rates=PRE)
    history = [{"action": a} for a in ("test", "debug", "test", "resample", "test", "debug", "test", "rollback")]
    assert c.count_since(history) == 1
    c.resample_resets = False
    assert c.count_since(history) == 3


@pytest.mark.parametrize("kind", ["one_step_voi", "pomdp"])
def test_stops_repairing_when_the_next_rate_is_below_break_even(kind):
    """Her costs: repairing known-wrong code and submitting it is worth it when 20 * p_k > 0.9
    (4.5%). p_2 = 5.2% is above that, p_3 = 1.3% is below."""
    p = costs.PaperPriors(initial_correct=0.3, repair_success=PRE[0], false_pass=0.16, allow_human=False)
    ours = ar.AttemptRateController(kind, p, repair_rates=PRE)
    flat = costs.GiveUpController(kind, p)
    for n, expected in ((0, "debug"), (1, "debug"), (2, "submit")):
        state = (failed(p), 5, True, n > 0, True, False, True, {"passed": False}, [{"action": "debug"}] * n)
        assert ours.choose(*state) == expected
        assert flat.choose(*state) == "debug"  # the constant first-repair rate keeps repairing


def test_post_release_rates_never_repair_and_give_up_in_the_fast_column():
    p = costs.PaperPriors(**{**FAST, "initial_correct": 0.3, "repair_success": POST[0], "false_pass": 0.16})
    c = ar.AttemptRateController("pomdp", p, repair_rates=POST, break_ties=True)
    assert c.choose(failed(p), 5, True, False, False, False, True, {"passed": False}, []) == "give_up"


def test_planner_uses_each_repairs_own_rate():
    """Two repairs from a known-wrong version, tests free and exact, nothing else available:
    value = max over stopping after one repair or making both, with p_1 then p_2."""
    p = costs.PaperPriors(initial_correct=0.3, false_pass=1e-9, test_cost=0.0, debug_cost=0.5,
                          allow_human=False, max_repairs=2, allow_give_up=True)
    c = ar.AttemptRateController("pomdp", p, repair_rates=(0.4, 0.1))
    wrong = (1.0, 0.0, 0.0, 0.0)
    got = c.action_value("debug", wrong, 5, True, False, True, False, True, 2)
    # After repair 1: correct w.p. 0.4 (submit, +10); else repair 2 is worth 0.1 * 10 - 0.5 = 0.5 > give up.
    assert got == pytest.approx(-0.5 + 0.4 * 10 + 0.6 * (-0.5 + 0.1 * 10), abs=1e-6)
    swapped = ar.AttemptRateController("pomdp", p, repair_rates=(0.1, 0.4))
    assert swapped.action_value("debug", wrong, 5, True, False, True, False, True, 2) == pytest.approx(
        -0.5 + 0.1 * 10 + 0.9 * (-0.5 + 0.4 * 10), abs=1e-6)


def test_resample_resets_the_attempt_number():
    p = costs.PaperPriors(initial_correct=0.3, false_pass=0.16, allow_human=False, max_repairs=5)
    history = [{"action": a} for a in ("test", "debug", "test", "debug", "test", "resample", "test")]
    state = (failed(p), 5, True, True, True, False, True, {"passed": False}, history)
    kw = {"repair_rates": PRE, "resample_success": 0.01}
    for policy in ("one_step_voi_resample", "pomdp_resample"):
        assert ar.make_controller(policy, p, **kw).choose(*state) == "debug"
        assert ar.make_controller(policy, p, resample_resets=False, **kw).choose(*state) == "submit"


def test_planner_resets_the_attempt_number_after_a_planned_resample():
    p = costs.PaperPriors(initial_correct=0.3, false_pass=1e-9, test_cost=0.0, debug_cost=0.5,
                          allow_human=False, max_repairs=3, allow_give_up=True)
    wrong = (1.0, 0.0, 0.0, 0.0)
    values = {}
    for resets in (True, False):
        c = ar.make_controller("pomdp_resample", p, (0.4, 1e-6), resample_success=1e-6, resample_cost=0.0,
                               resample_resets=resets)
        values[resets] = c.action_value("resample", wrong, 5, True, True, True, False, True, ar.Calls(2, 1))
    # The fresh draw is almost surely wrong; the repair after it uses p_1 = 0.4 with a reset, p_2 without.
    assert values[True] == pytest.approx(-0.5 + 0.4 * 10, abs=1e-3)
    assert values[False] == pytest.approx(0.0, abs=1e-3)


def run(tmp_path, name, rates, policy="fixed_retry", module=ar, **kw):
    p = costs.PaperPriors(initial_correct=0.3, repair_success=rates[0], false_pass=0.16, allow_human=False)
    extra = {"repair_rates": rates} if module is ar else {}
    return module.run_trajectory(PROBLEM, FakeAgent(), FakeSandbox(), policy, p, 7, 3, tmp_path / name,
                                 initial_generation={"code": "bad"}, **extra, **kw)


def test_runner_belief_uses_the_rate_of_each_repair(tmp_path):
    trace = run(tmp_path, "a", PRE)
    repairs = [e for e in trace["events"] if e["action"] == "debug"]
    assert len(repairs) == 3
    # true_pass is 1, so a public failure means wrong code; the belief after repair k is p_k.
    assert [e["belief_correct_after"] for e in repairs] == pytest.approx(list(PRE))
    assert trace["repair_rates"]["rates"] == list(PRE)
    saved = json.loads((tmp_path / "a/trajectory.json").read_text())
    assert saved["repair_rates"]["rates"] == list(PRE)


def test_runner_needs_rates_or_one_of_our_controllers(tmp_path):
    p = costs.PaperPriors(allow_human=False)
    with pytest.raises(ValueError):
        ar.run_trajectory(PROBLEM, FakeAgent(), FakeSandbox(), "pomdp", p, 7, 3, tmp_path / "a")
    with pytest.raises(TypeError):
        ar.run_trajectory(PROBLEM, FakeAgent(), FakeSandbox(), "pomdp", p, 7, 3, tmp_path / "b",
                          controller=costs.GiveUpController("pomdp", p))


def test_runner_belief_counts_repairs_since_the_last_resample(tmp_path):
    """restart_cutoff1: repair, resample, repair, ... With a reset every repair is a first repair."""
    p = costs.PaperPriors(initial_correct=0.3, false_pass=0.16, allow_human=False, max_repairs=3)
    for resets, expected in ((True, [PRE[0], PRE[0]]), (False, [PRE[0], PRE[2]])):
        trace = ar.run_trajectory(PROBLEM, FakeAgent(), FakeSandbox(), "restart_cutoff1", p, 7, 3,
                                  tmp_path / str(resets), repair_rates=PRE, resample_success=0.05,
                                  resample_resets=resets, initial_generation={"code": "bad"})
        assert [e["action"] for e in trace["events"] if e["action"] in ("debug", "resample")] == ["debug", "resample", "debug"]
        assert [e["belief_correct_after"] for e in trace["events"] if e["action"] == "debug"] == pytest.approx(expected)


@pytest.mark.parametrize("policy", ["fixed_retry", "one_step_voi", "pomdp", "pomdp_resample"])
def test_runner_with_constant_rates_equals_the_wrapped_runner(tmp_path, policy):
    ours = run(tmp_path, "ours", (0.4, 0.4, 0.4), policy)
    theirs = run(tmp_path, "theirs", (0.4,), policy, module=costs)
    ours.pop("repair_rates")
    assert ours == theirs


def test_falling_rates_stop_the_planner_earlier_in_the_runner(tmp_path):
    """With the constant first-repair rate the planner tests and repairs three times. With the
    falling rates it repairs once and submits without testing: after a failure the second repair
    would gain only 20 * 0.052 - 0.9 = 0.14, less than the test (0.4) that would reveal the failure."""
    flat = run(tmp_path, "flat", (PRE[0],) * 3, "pomdp")
    falling = run(tmp_path, "falling", PRE, "pomdp")
    count = lambda t: sum(e["action"] == "debug" for e in t["events"])
    assert count(flat) == 3 and count(falling) == 1
    assert [e["action"] for e in falling["events"]] == ["generate", "test", "debug", "submit"]


def test_paper_column_priors_work(tmp_path):
    p = costs.PaperPriors(**{**cost_priors("fast"), "initial_correct": 0.3, "repair_success": POST[0],
                             "false_pass": 0.16, "allow_human": False})
    trace = ar.run_trajectory(PROBLEM, FakeAgent(), FakeSandbox(), "pomdp", p, 7, 3, tmp_path / "f",
                              repair_rates=POST, initial_generation={"code": "bad"}, break_ties=True)
    assert trace["gave_up"] is True and not any(e["action"] == "debug" for e in trace["events"])


HINTED = {**PROBLEM, "human_hint": "Multiply by two.", "distractor_hint": "Add two."}


def test_constant_rates_decide_alike_with_hints_and_tie_breaking():
    for kind, break_ties, column in itertools.product(("fixed_escalation", "one_step_voi", "pomdp"), (False, True),
                                                      ({}, {k: v for k, v in FAST.items() if k != "allow_human"})):
        p = costs.PaperPriors(initial_correct=0.3, repair_success=0.2, human_cost=0.6, **column)
        ours = ar.AttemptRateController(kind, p, True, break_ties, repair_rates=(0.2, 0.2))
        theirs = costs.GiveUpController(kind, p, True, break_ties)
        for remaining, n, asked, passed in itertools.product(range(6), range(4), (False, True), (False, True)):
            belief = original.test_belief(original.initial_belief(p), passed, p)
            history = [{"action": "debug"}] * n + [{"action": "ask"}] * asked
            state = (belief, remaining, True, n > 0, False, asked, True, {"passed": passed}, history)
            assert ours.choose(*state) == theirs.choose(*state)


def test_random_episodes_with_constant_rates_equal_the_wrapped_runner(tmp_path):
    """Random rates, costs, agents (some repairs and fresh solutions are good) and policies."""
    rng = random.Random(238)
    policies = ("fixed_retry", "fixed_rollback", "fixed_escalation", "one_step_voi", "pomdp") + rs.RESAMPLE_POLICIES
    for i in range(120):
        rate = rng.uniform(0.02, 0.6)
        column = rng.choice(({}, cost_priors("fast"), cost_priors("slow")))
        p = costs.PaperPriors(initial_correct=rng.uniform(0.05, 0.9), repair_success=rate,
                              false_pass=rng.uniform(0.05, 0.5), preserve_correct=rng.uniform(0.6, 0.99),
                              human_cost=rng.uniform(0.1, 3) * (5 if column else 1), max_repairs=rng.randint(0, 3),
                              **column)
        codes = lambda n: [rng.choice(("good", "bad")) + f"_{i}_{rng.random()}" for _ in range(n)]
        fresh, repairs, first = codes(4), codes(4), rng.choice(("good0", "bad0"))
        problem, policy, budget = rng.choice((PROBLEM, HINTED)), rng.choice(policies), rng.randint(1, 8)
        kw = {"resample_success": rng.uniform(0.02, 0.6), "break_ties": rng.random() < 0.5,
              "initial_generation": {"code": first}}
        ours = ar.run_trajectory(problem, FakeAgent(fresh, repairs), FakeSandbox(), policy, p, budget, i,
                                 tmp_path / f"o{i}", repair_rates=(rate,) * rng.randint(1, 4), **kw)
        theirs = costs.run_trajectory(problem, FakeAgent(fresh, repairs), FakeSandbox(), policy, p, budget, i,
                                      tmp_path / f"t{i}", **kw)
        ours.pop("repair_rates")
        assert ours == theirs


def reference_value(p, rates, q, resets, belief, h, tested, changed, rolled_back, original_tested, left, since):
    """The planner written out again, independently of the wrapper: her model plus give-up and
    RESAMPLE, with the repair rate chosen by `since`. Returns the value of acting optimally."""
    stop = max(p.reward * (belief[1] + belief[3]) - p.verify_cost, 0.0 if p.allow_give_up else -float("inf"))
    if h == 0:
        return stop
    go = lambda *state: reference_value(p, rates, q, resets, *state)
    best = stop
    if not tested:
        passes = sum(belief[i] * (p.true_pass if i % 2 else p.false_pass) for i in range(4))
        total = -p.test_cost
        for passed, prob in ((True, passes), (False, 1 - passes)):
            if prob > 1e-12:
                w = (p.false_pass, p.true_pass) if passed else (1 - p.false_pass, 1 - p.true_pass)
                post = [x * w[i % 2] for i, x in enumerate(belief)]
                post = tuple(x / sum(post) for x in post)
                total += prob * go(post, h - 1, True, changed, rolled_back, original_tested or not changed, left, since)
        best = max(best, total)
    if tested and left > 0:
        r = rates[min(since, len(rates) - 1)]
        after = []
        for o in (0, 2):
            good = belief[o] * r + belief[o + 1] * p.preserve_correct
            after += [belief[o] + belief[o + 1] - good, good]
        best = max(best, -p.debug_cost + go(tuple(after), h - 1, False, True, rolled_back, original_tested, left - 1, since + 1))
    if changed and not rolled_back:
        back = (belief[0] + belief[1], 0.0, 0.0, belief[2] + belief[3])
        best = max(best, -p.rollback_cost + go(back, h - 1, original_tested, False, True, original_tested, left, since))
    if q is not None and left > 0:
        bad, good = belief[0] + belief[1], belief[2] + belief[3]
        fresh = (bad * (1 - q), bad * q, good * (1 - q), good * q)
        best = max(best, -p.debug_cost + go(fresh, h - 1, False, True, rolled_back, original_tested, left - 1,
                                             0 if resets else since + 1))
    return best


def test_planner_values_equal_an_independent_implementation():
    """Random settings where repairs are cheap enough to plan several. The counters at the end
    check that the cases can tell the rates and the reset flag apart."""
    rng = random.Random(7)
    cheap = {"test_cost": 0.05, "debug_cost": 0.3, "rollback_cost": 0.1}
    rates_matter = reset_matters = 0
    for i in range(150):
        column = rng.choice((cheap, {**cheap, "allow_give_up": True}, cost_priors("fast"), {}))
        p = costs.PaperPriors(initial_correct=rng.uniform(0.05, 0.6), false_pass=rng.uniform(0.05, 0.5),
                              true_pass=rng.choice((1.0, 0.9)), preserve_correct=rng.uniform(0.6, 0.99),
                              allow_human=False, max_repairs=3, **column)
        rates = tuple(rng.uniform(0.01, 0.6) for _ in range(rng.randint(1, 4)))
        q, resets = rng.choice((None, rng.uniform(0.02, 0.3))), rng.random() < 0.5
        c = ar.make_controller("pomdp" if q is None else "pomdp_resample", p, rates, resample_success=q,
                               resample_resets=resets)
        belief = original.initial_belief(p)
        if rng.random() < 0.7:  # the first version has been tested
            belief = original.test_belief(belief, rng.random() < 0.2, p)
            start = (True, False, False, True)
        else:
            start = (False, False, False, False)
        left, since, h = rng.randint(1, 3), rng.randint(0, 2), rng.randint(2, 5)
        got = c.search(belief, h, *start[:3], False, start[3], ar.Calls(left, since))
        want = reference_value(p, rates, q, resets, belief, h, *start, left, since)
        assert got == pytest.approx(want, abs=1e-9), (i, rates, q, resets, left, since, h)
        rates_matter += abs(want - reference_value(p, rates[:1], q, resets, belief, h, *start, left, since)) > 1e-6
        reset_matters += abs(want - reference_value(p, rates, q, not resets, belief, h, *start, left, since)) > 1e-6
    assert rates_matter >= 40 and reset_matters >= 5

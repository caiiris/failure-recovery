"""repro/analysis/regime_map.py: the exact enumeration must agree with sampling episodes through the
real runner (costs.run_trajectory), and with closed forms where they exist. No model calls."""
import itertools
import math
import random
import tempfile
from pathlib import Path

import pytest

from repro.adapters import costs
from repro.adapters import resample as rs
from repro.adapters.run import paper_utility
from repro.analysis import regime_map as rm

PROBLEM = {"task_id": "t", "split": "eval", "prompt": "", "visible_tests": ["x"]}
ASK_PROBLEM = {**PROBLEM, "human_hint": "an answer"}


class WorldAgent:
    """Samples the world's hidden state for every new version; the code string carries it."""

    def __init__(self, world, rng):
        self.world, self.rng, self.n = world, rng, 0

    def new(self, dist):
        self.n += 1
        state = self.rng.choices(list(dist), weights=list(dist.values()))[0]
        return f"{state}#{self.n}"

    def generate_solution(self, problem, seed=None):
        return {"code": self.new(self.world.draw(self.world.q))}

    def repair_solution(self, problem, code, feedback, seed=None):
        w, state = self.world, code.split("#")[0]
        table = {rm.G: {rm.G: w.s, rm.F: 1 - w.s}, rm.F: {rm.G: w.r, rm.F: 1 - w.r}, rm.U: {rm.U: 1.0}}
        if feedback.get("simulated_human_hint"):  # the agent has asked
            table.update({rm.F: {rm.G: w.a, rm.F: 1 - w.a}, rm.U: {rm.G: w.a, rm.U: 1 - w.a}})
        nxt = table[state]
        return {"code": self.new(nxt)}


class WorldSandbox:
    def __init__(self, world, rng):
        self.world, self.rng = world, rng

    def run(self, code, tests):
        good = code.startswith(rm.G)
        passed = good or self.rng.random() < self.world.f
        return {"passed": passed, "feedback": ""}


def sampled(policy, world, column, n, seed, c_human=None):
    rng = random.Random(seed)
    controller = rm.make_controller(policy, world, column, c_human)
    problem = PROBLEM if c_human is None else ASK_PROBLEM
    price = None if c_human is None else rm.ask_price(column, c_human)
    if policy in rm.BASELINES:
        pytest.skip("baselines are not runner controllers")
    total, sq = 0.0, 0.0
    saved = rs.save_json
    rs.save_json = lambda path, data: None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(n):
                agent = WorldAgent(world, rng)
                first = agent.new(world.draw(world.c0))
                trace = costs.run_trajectory(problem, agent, WorldSandbox(world, rng), policy, controller.priors,
                                             rm.BUDGET, i, Path(tmp) / str(i), initial_generation={"code": first},
                                             controller=controller)
                final = trace["versions"][trace["final_version"]]["code"]
                u = paper_utility(trace, final.startswith(rm.G), column, price)["utility"]
                total += u
                sq += u * u
    finally:
        rs.save_json = saved
    mean = total / n
    return mean, math.sqrt(max(sq / n - mean * mean, 0.0) / n)


@pytest.mark.parametrize("policy", [p for p in rm.POLICIES if p not in rm.BASELINES])
def test_exact_matches_sampling_through_the_real_runner(policy):
    world = rm.World(c0=0.35, f=0.25, pi=0.5, r=0.6, q=0.3, s=0.8)
    for column in ("tara", "fast"):
        exact = rm.evaluate(rm.make_controller(policy, world, column), world, column)["utility"]
        mean, se = sampled(policy, world, column, 15000, seed=sum(map(ord, policy + column)))
        assert abs(exact - mean) < 4 * se + 1e-6, (policy, column, exact, mean, se)


def test_probabilities_add_up_and_baselines_have_closed_forms():
    world = rm.World(c0=0.4, f=0.2, pi=0.3, r=0.5, q=0.2)
    for column in ("tara", "fast", "slow"):
        c = rm.COST_COLUMNS[column]
        submit = rm.evaluate(rm.make_controller("submit_untested", world, column), world, column)
        assert submit["utility"] == pytest.approx(c["reward"] * 0.4 - c["verify"])
        test = rm.evaluate(rm.make_controller("test_only", world, column), world, column)
        passes = 0.4 + 0.6 * 0.2
        if c["give_up"]:
            want = c["reward"] * 0.4 - c["verify"] * passes - c["test"]
        else:
            want = c["reward"] * 0.4 - c["verify"] - c["test"]
        assert test["utility"] == pytest.approx(want)
        for p in rm.POLICIES:
            r = rm.evaluate(rm.make_controller(p, world, column), world, column)
            assert 0 <= r["gave_up"] <= 1 + 1e-9 and 0 <= r["correct"] <= 1 + 1e-9


def test_pooled_and_per_round_rates():
    w = rm.World(c0=0.3, f=0.0, pi=0.2, r=0.7, q=0.3)
    p = w.by_round()
    assert p[0] == pytest.approx(0.14)
    reach2, reach3 = 1 - p[0], (1 - p[0]) * (1 - p[1])
    assert w.pooled() == pytest.approx((p[0] + reach2 * p[1] + reach3 * p[2]) / (1 + reach2 + reach3))
    flat = rm.World(c0=0.3, f=0.1, pi=1.0, r=0.3, q=0.3)
    assert flat.by_round() == (0.3, 0.3, 0.3) and flat.pooled() == pytest.approx(0.3)


def test_constant_rate_world_attempt_planner_equals_pooled_planner():
    for c0, r, column in itertools.product((0.2, 0.5), (0.1, 0.4), ("tara", "fast", "slow")):
        w = rm.World(c0=c0, f=0.2, pi=1.0, r=r, q=c0)
        out = rm.evaluate_world(w, column, ("submit_untested", "test_only", "pomdp", "pomdp_by_attempt"))
        assert out["policies"]["pomdp"]["utility"] == pytest.approx(out["policies"]["pomdp_by_attempt"]["utility"])


def test_well_specified_planner_never_loses_to_a_baseline_by_much_in_a_constant_rate_world():
    """With pi = 1 the planner's model is the world; depth 5 over budget 7 can still lose a little."""
    for c0, r, f, column in itertools.product((0.1, 0.4, 0.7), (0.1, 0.5), (0.05, 0.3), ("tara", "fast", "slow")):
        w = rm.World(c0=c0, f=f, pi=1.0, r=r, q=c0)
        out = rm.evaluate_world(w, column, ("submit_untested", "test_only", "pomdp"))
        assert out["policies"]["pomdp"]["gap_to_best_baseline"] > -1e-6 * 100


def test_summary_and_report_on_a_small_grid():
    grid = {"c0": (0.3,), "f": (0.2,), "pi": (0.25, 1.0), "r": (0.5,), "q_over_c0": (1.0,)}
    results = [rm.evaluate_world(w, c) for w, c in rm.cells(grid, ("fast",))]
    s = rm.summarize(results)
    assert s["fast"]["worlds"] == 2 and "pomdp_by_attempt" in s["fast"]["policies"]
    assert "== column fast" in rm.text_report(s)


def test_ties_count_as_best_for_every_tied_policy():
    out = rm.evaluate_world(rm.World(c0=0.1, f=0.2, pi=0.1, r=0.1, q=0.025), "slow")
    top = max(v["utility"] for v in out["policies"].values())
    tied = {p for p, v in out["policies"].items() if abs(v["utility"] - top) < 1e-9}
    assert len(tied) > 1 and set(out["best_policies"]) == tied


def test_p1_thresholds():
    rows = [{"world": {"c0": 0.3, "f": 0.2, "q": 0.3, "pi": pi, "r": r},
             "policies": {"pomdp_by_attempt": {"gap_to_best_baseline": g}}}
            for pi, r, g in ((0.5, 0.2, 0.0), (0.5, 0.5, 1.0), (1.0, 0.5, 2.0))]
    t = rm.p1_thresholds(rows)
    assert t == [{"c0": 0.3, "f": 0.2, "q_over_c0": 1.0, "min_p1_win": 0.25, "max_p1_no_win": 0.1}]


# ---------------------------------------------------------------- ask

ASK_WORLD = rm.World(c0=0.35, f=0.25, pi=0.5, r=0.3, q=0.3, s=0.8, a=0.55)


@pytest.mark.parametrize("policy", rm.ASK_FIXED + rm.ASK_PLANNERS)
def test_exact_matches_sampling_through_the_real_runner_with_ask(policy):
    for column, c_human in (("tara", 6.5), ("fast", 2.5)):
        exact = rm.evaluate(rm.make_controller(policy, ASK_WORLD, column, c_human), ASK_WORLD, column, c_human=c_human)
        assert exact["asks"] > 0.1, "the test must exercise the ask branch"
        mean, se = sampled(policy, ASK_WORLD, column, 15000, seed=sum(map(ord, policy + column)), c_human=c_human)
        assert abs(exact["utility"] - mean) < 4 * se + 1e-6, (policy, column, exact["utility"], mean, se)


def test_always_ask_asks_after_every_visible_failure_and_only_then():
    w = ASK_WORLD
    for column in ("tara", "fast", "slow"):
        out = rm.evaluate(rm.make_controller("always_ask", w, column, 6.5), w, column, c_human=6.5)
        assert out["asks"] == pytest.approx((1 - w.c0) * (1 - w.f))


def test_planner_with_an_unaffordable_ask_equals_the_planner_without_ask():
    for column in ("tara", "fast", "slow"):
        for base in ("one_step_voi", "pomdp", "pomdp_by_attempt"):
            with_ask = rm.evaluate(rm.make_controller(base + "_ask", ASK_WORLD, column, 1e4), ASK_WORLD, column, c_human=1e4)
            without = rm.evaluate(rm.make_controller(base, ASK_WORLD, column), ASK_WORLD, column)
            assert with_ask["asks"] == 0 and with_ask["utility"] == pytest.approx(without["utility"])
            assert without["asks"] == 0


def test_ask_policies_need_a_human_cost_and_a_world_with_someone_to_ask():
    with pytest.raises(ValueError):
        rm.make_controller("pomdp_ask", ASK_WORLD, "tara")
    with pytest.raises(ValueError):
        rm.make_controller("pomdp_ask", rm.World(c0=0.3, f=0.2, pi=1.0, r=0.2, q=0.1), "tara", 5.0)


def test_with_one_repair_the_threshold_is_the_closed_form(monkeypatch):
    """After a visible failure with one repair left: ask iff R (a - p_1) > C_human + C_gen."""
    monkeypatch.setattr(rm, "MAX_REPAIRS", 1)
    w = rm.World(c0=0.5, f=0.2, pi=1.0, r=0.2, q=0.1, a=0.4)
    want = 100 * (0.4 - 0.2) - 4.5
    assert rm.one_repair_threshold(w, "tara") == pytest.approx(want)
    for policy in ("one_step_voi_ask", "pomdp_ask"):
        assert rm.ask_threshold(w, "tara", policy) == pytest.approx(want, abs=0.06)
    assert rm.ask_threshold(rm.World(c0=0.5, f=0.2, pi=1.0, r=0.2, q=0.1, a=0.22), "tara", "pomdp_ask") == 0.0


def test_ask_summary_and_gap_to_the_best_fixed_rule():
    grid = {"c0": (0.3,), "f": (0.2,), "pi": (1.0,), "p1": (0.1,), "gain": (0.4,), "c_human": (0.0, 50.0)}
    results = [rm.evaluate_ask_world(*cell) for cell in rm.ask_cells(grid, ("tara",))]
    for r in results:
        rules = {p: r["policies"][p]["utility"] for p in rm.FIXED_RULES}
        assert r["best_fixed_rule"] == max(rules, key=rules.get)
        assert max(r["policies"][p]["gap_to_best_fixed_rule"] for p in rm.FIXED_RULES) == pytest.approx(0.0)
    cheap, dear = results
    assert cheap["policies"]["pomdp_ask"]["asks"] > 0 and dear["policies"]["pomdp_ask"]["asks"] == 0
    s = rm.summarize_ask(results)
    assert s["tara"]["worlds"] == 2 and s["tara"]["policies"]["pomdp_ask"]["share_asks"] == 0.5
    assert "== ask map, column tara" in rm.ask_text_report(s)

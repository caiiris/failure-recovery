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
        nxt = {rm.G: {rm.G: w.s, rm.F: 1 - w.s}, rm.F: {rm.G: w.r, rm.F: 1 - w.r}, rm.U: {rm.U: 1.0}}[state]
        return {"code": self.new(nxt)}


class WorldSandbox:
    def __init__(self, world, rng):
        self.world, self.rng = world, rng

    def run(self, code, tests):
        good = code.startswith(rm.G)
        passed = good or self.rng.random() < self.world.f
        return {"passed": passed, "feedback": ""}


def sampled(policy, world, column, n, seed):
    rng = random.Random(seed)
    controller = rm.make_controller(policy, world, column)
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
                trace = costs.run_trajectory(PROBLEM, agent, WorldSandbox(world, rng), policy, controller.priors,
                                             rm.BUDGET, i, Path(tmp) / str(i), initial_generation={"code": first},
                                             controller=controller)
                final = trace["versions"][trace["final_version"]]["code"]
                u = paper_utility(trace, final.startswith(rm.G), column)["utility"]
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

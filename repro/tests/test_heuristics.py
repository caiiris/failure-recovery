import itertools
import sys
from pathlib import Path

import pytest

from repro.baselines.heuristics import POLICIES, REGIMES, Costs

# The paper repo is imported only to compare against it.
PAPER = (Path(__file__).resolve().parents[2]
         / "external/bayesian_control_for_coding_agents/experiments/orchestration_hypothesis_testing")
sys.path.insert(0, str(PAPER))
if not PAPER.exists():
    pytest.skip("paper repo not cloned into external/ (see repro/README.md)", allow_module_level=True)

SLOW = REGIMES["slow_oracle"]


def cand(Y, syn, test):
    return {"Y": Y, "L0_syntax": syn, "L2_public_tests": test}


# Candidate 0 fails public tests but is syntactically fine and wrong;
# candidate 1 passes everything and is correct; candidate 2 is wrong.
POOL_A = [cand(0, True, False), cand(1, True, True), cand(0, True, False)]


@pytest.mark.parametrize("policy, expected", [
    ("always_verify", -90),                   # verify c0
    ("always_verify_retry", -90 - 10 - 90 + 100),
    ("best_of_3", -2 * 10 - 3 * 90 + 100),
    ("best_of_3_repo", -2 * 10 - 90),         # verifies c2 only
    ("gate_syn", -1 - 90),                    # c0 passes syntax, verified, wrong
    ("gate_test", -2 - 10 - 2 - 90 + 100),
    ("gate_test_repo", -1 - 10 - 1 - 90 + 100),
    ("fixed_pipeline", -3 - 10 - 3 - 90 + 100),
])
def test_hand_computed_slow_oracle(policy, expected):
    assert POLICIES[policy](POOL_A, SLOW).utility == expected


def test_gate_gives_up_after_pool_exhausted():
    pool = [cand(0, True, False)] * 3
    out = POLICIES["gate_test"](pool, SLOW)
    assert out.utility == -(2 + 12 + 12)
    assert out.actions[-1] == "give_up"


ALL_POOLS = [list(p) for p in itertools.product(
    [cand(y, s, t) for y in (0, 1) for s in (False, True) for t in (False, True)], repeat=3)]


@pytest.mark.parametrize("regime", list(REGIMES))
@pytest.mark.parametrize("ours, theirs", [
    ("always_verify", "policy_always_verify"),
    ("best_of_3_repo", "best_of_3"),
    ("gate_syn", "policy_threshold_L0"),
    ("gate_test_repo", "policy_threshold_L2"),
])
def test_matches_paper_repo(regime, ours, theirs):
    from analysis import controller, lcb_compare
    c: Costs = REGIMES[regime]
    cm = controller.CostModel(c_gen=c.c_gen, c_L0=c.c_syn, c_L2=c.c_test, c_L3=0.0,
                              c_ver=c.c_ver, reward=c.reward)
    fn = {
        "policy_always_verify": controller.policy_always_verify,
        "best_of_3": controller.policy_best_of_N(3),
        "policy_threshold_L0": controller.policy_threshold_L0,
        "policy_threshold_L2": lcb_compare.policy_threshold_L2,
    }[theirs]
    for pool in ALL_POOLS:
        expected = controller.simulate_policy(pool, fn, cm)["utility"]
        assert POLICIES[ours](pool, c).utility == pytest.approx(expected), pool


def test_calibration_ci_contains_estimate_and_resamples_problems():
    from repro.baselines.heuristics import calibration_ci, calibration_stats
    pools = {str(i): [cand(int(i % 3 == 0), True, i % 2 == 0)] * 3 for i in range(30)}
    est, ci = calibration_stats(pools), calibration_ci(pools, n_boot=300)
    assert ci == calibration_ci(pools, n_boot=300)
    assert ci["prior"][0] <= est["prior"] <= ci["prior"][1]
    g = ci["L2_public_tests"]["gamma"]
    assert g[0] <= est["L2_public_tests"]["gamma"] <= g[1] and g[0] < g[1]
    same = {str(i): [cand(1, True, True)] * 3 for i in range(10)}
    assert calibration_ci(same, n_boot=50)["prior"][0] == calibration_ci(same, n_boot=50)["prior"][1]

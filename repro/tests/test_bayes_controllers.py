import sys
from pathlib import Path

import pytest

from repro.analysis.bayes_controllers import DP, Greedy, bayes_update, likes_from_stats, replay
from repro.baselines.heuristics import REGIMES, Costs, calibration_stats, load_pools, paper_split

# the paper repo is only imported to compare against it
PAPER = (Path(__file__).resolve().parents[2]
         / "external/bayesian_control_for_coding_agents/experiments/orchestration_hypothesis_testing")
F1 = Path(__file__).resolve().parents[1] / "experiments/2026-12-02_F1_lcb_medium_32b_modal/qwen25_32b/critic_results.jsonl"

LIKES = {"L0_syntax": {"p1": 0.99, "p0": 0.99}, "L2_public_tests": {"p1": 0.9, "p0": 0.2}}


def test_bayes_update_by_hand():
    # b=0.5, p1=0.9, p0=0.2. pass: 0.45 / (0.45 + 0.1) = 0.8181...
    b = bayes_update(0.5, LIKES["L2_public_tests"], True)
    assert abs(b - 0.45 / 0.55) < 1e-9
    # fail: 0.05 / (0.05 + 0.4) = 0.1111...
    b = bayes_update(0.5, LIKES["L2_public_tests"], False)
    assert abs(b - 0.05 / 0.45) < 1e-9


def test_greedy_verifies_when_sure():
    costs = Costs(c_gen=10, c_syn=1, c_test=1, c_ver=5)
    g = Greedy(0.5, LIKES, costs)
    # b=0.99: verify = 99 - 5 = 94, nothing else comes close
    assert g.select_action(0.99, 0) == "verify"


def test_greedy_gives_up_when_hopeless():
    costs = Costs(c_gen=10, c_syn=1, c_test=1, c_ver=90)
    g = Greedy(0.1, LIKES, costs)
    # b=0.01: verify = 1 - 90 < 0, generate = -10 + 10 - 90 < 0, so give up
    assert g.select_action(0.01, 0) == "give_up"


def test_dp_last_step_never_generates():
    costs = Costs(c_gen=10, c_syn=1, c_test=1, c_ver=5)
    dp = DP(0.5, LIKES, costs, p_fix=0.5, p_break=0.5, horizon=3)
    for a in dp.policy[2]:
        assert a != "generate"


def test_iid_kernel_generate_goes_to_prior():
    costs = Costs(c_gen=10, c_syn=1, c_test=1, c_ver=5)
    dp = DP(0.3, LIKES, costs, p_fix=0.3, p_break=0.7, horizon=3)
    for b in [0.0, 0.2, 0.9, 1.0]:
        assert abs(dp.next_belief_after_generate(b) - 0.3) < 1e-9


@pytest.mark.skipif(not (PAPER.exists() and F1.exists()), reason="needs the paper repo in external/ and the F1 records")
@pytest.mark.parametrize("regime", ["fast_oracle", "slow_oracle"])
def test_matches_paper_code_on_f1(regime):
    sys.path.insert(0, str(PAPER))
    from analysis import controller, lcb_compare

    costs = REGIMES[regime]
    pools = load_pools(F1, "hidden")
    train_ids, test_ids = paper_split(list(pools))
    train = {i: pools[i] for i in train_ids}
    stats = calibration_stats(train)
    prior = stats["prior"]

    # tables in the paper's format
    like_tables = {"prior_Y1": prior, "critic_likelihoods": {
        "L0_syntax": {"P_pass_given_Y1": stats["L0_syntax"]["P_pass_Y1"], "P_pass_given_Y0": stats["L0_syntax"]["P_pass_Y0"]},
        "L2_public_tests": {"P_pass_given_Y1": stats["L2_public_tests"]["P_pass_Y1"], "P_pass_given_Y0": stats["L2_public_tests"]["P_pass_Y0"]},
    }}
    kernel = {"kernel_all": {"P_fix_given_broken": prior, "P_break_given_correct": 1 - prior}}
    cm = controller.CostModel(c_gen=costs.c_gen, c_L0=costs.c_syn, c_L2=costs.c_test, c_L3=5.0,
                              c_ver=costs.c_ver, reward=costs.reward)

    theirs_dp = controller.make_bayesian_policy(controller.BayesianController(prior, like_tables, kernel, cm, horizon=3))
    theirs_greedy = lcb_compare.make_greedy_policy(lcb_compare.GreedyController(prior, like_tables, cm))

    likes = likes_from_stats(stats)
    mine_dp = DP(prior, likes, costs, p_fix=prior, p_break=1 - prior, horizon=3)
    mine_greedy = Greedy(prior, likes, costs)

    n_checked = 0
    for i in test_ids:
        cands = pools[i]
        # the paper's sim makes a fresh state dict per problem so reusing the policy fn is ok
        t_dp = controller.simulate_policy(cands, theirs_dp, cm)
        t_gr = controller.simulate_policy(cands, theirs_greedy, cm)
        m_dp = replay(cands, mine_dp, costs)
        m_gr = replay(cands, mine_greedy, costs)
        assert abs(t_dp["utility"] - m_dp.utility) < 1e-9, (i, t_dp["actions"], m_dp.actions)
        assert abs(t_gr["utility"] - m_gr.utility) < 1e-9, (i, t_gr["actions"], m_gr.actions)
        n_checked += 1
    print("checked", n_checked, "problems")

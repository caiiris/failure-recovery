"""repro.analysis.e1_baseline_checks: the gate, the headroom rows, Eq. 1, and the summary on a toy set."""
from repro.analysis import e1_baseline_checks as bc


def row(policy, task, actions, tests, submitted, correct, cost, g=25.0, fold=0, initial=False):
    terminal = (50.0 if correct else -50.0) if submitted else -g
    return {"policy": policy, "task_id": task, "problem_id": task, "repeat": 0, "fold": fold,
            "give_up_penalty": g, "human_cost": 1.3, "actions": actions, "tests_passed": tests,
            "submitted": submitted, "correct": correct, "action_cost": cost, "utility": terminal - cost,
            "initial_correct": initial, "n_test": 0, "n_debug": 0, "n_resample": 0, "n_rollback": 0, "n_ask": 0}


def test_gate_turns_an_unverified_submit_into_give_up_and_keeps_the_rest():
    unverified = row("always_ask", "t", ["test", "ask", "debug", "submit"], [False], True, False, 17.5)
    g = bc.gate(unverified)
    assert g["policy"] == "always_ask_gated" and not g["submitted"]
    assert g["utility"] == -25.0 - 17.5 and g["actions"][-1] == "give_up"
    assert unverified["submitted"] and unverified["utility"] == -67.5          # input untouched
    ok = row("always_ask", "t", ["test", "ask", "debug", "test", "submit"], [False, True], True, True, 19.5)
    assert bc.verified(ok) and bc.gate(ok)["utility"] == ok["utility"]
    failed_then_submit = row("always_ask", "t", ["test", "debug", "test", "submit"], [False, False], True, True, 8.5)
    assert not bc.verified(failed_then_submit)
    assert bc.gate(failed_then_submit)["utility"] == -25.0 - 8.5               # gives up even though it was correct
    quit_ = row("always_ask", "t", ["test", "give_up"], [False], False, False, 2.0)
    assert bc.gate(quit_)["utility"] == quit_["utility"]


def test_headroom_rows():
    a = row("pomdp", "t", ["test", "give_up"], [False], False, False, 2.0, initial=False)
    b = row("fixed_retry", "t", ["test", "debug", "test", "submit"], [False, True], True, True, 8.5)
    best = bc.hindsight_rows({"pomdp": [a], "fixed_retry": [b]})
    assert len(best) == 1 and best[0]["utility"] == 41.5 and best[0]["policy"] == "hindsight"
    assert bc.clairvoyant_rows([a])[0]["utility"] == -25.0
    assert bc.clairvoyant_rows([{**a, "initial_correct": True}])[0]["utility"] == 50.0


def test_eq1_prediction_matches_the_closed_form():
    # pi = 0.5, r = 0.4: p1 = 0.2, p2 = 0.5*0.4*0.6/(0.5+0.5*0.6) = 0.15, p3 = 0.5*0.4*0.36/(0.5+0.5*0.36)
    out = bc.eq1_p3(0.2, 0.15)
    assert abs(out["pi"] - 0.5) < 1e-9 and abs(out["r"] - 0.4) < 1e-9
    assert abs(out["p3_predicted"] - 0.072 / 0.68) < 1e-9


def test_setting_on_a_toy_set_where_gating_removes_the_margin():
    rows = []
    for i, fold in enumerate([0, 0, 1, 1]):
        t = f"p{i}"
        rows += [row("pomdp", t, ["test", "give_up"], [False], False, False, 2.0, fold=fold),
                 row("test_only", t, ["test", "give_up"], [False], False, False, 2.0, fold=fold),
                 row("always_ask", t, ["test", "ask", "debug", "submit"], [False], True, False, 17.5, fold=fold)]
    out = bc.run(rows)["settings"]["25"]
    assert out["unverified_submit_share"]["always_ask"] == 1.0 and out["unverified_submit_share"]["pomdp"] == 0.0
    assert out["utility"]["always_ask"]["mean"] == -67.5 and out["utility"]["always_ask_gated"]["mean"] == -42.5
    assert out["pomdp_minus_rule"]["always_ask"]["mean"] == 40.5
    assert out["pomdp_minus_rule"]["always_ask_gated"]["mean"] == 15.5
    assert out["crossfit_best_rule"]["chosen_by_fold"] == {"0": "test_only", "1": "test_only"}
    assert out["crossfit_best_rule"]["pomdp - it"]["mean"] == 0.0
    assert out["headroom"]["hindsight - pomdp"]["mean"] == 0.0

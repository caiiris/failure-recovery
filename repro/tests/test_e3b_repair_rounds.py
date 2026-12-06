import numpy as np

from repro.analysis import e3b_repair_rounds as e3b


def version(kind, parent, correct, visible):
    return {"kind": kind, "parent": parent, "correct": correct, "visible_passed": visible}


def row(task, rep, policy, actions, versions, problem=None):
    return {"task_id": task, "problem_id": problem or task, "repeat": rep, "policy": policy, "stratum": "all",
            "kind": "rules", "give_up_penalty": 0.0, "actions": actions, "versions": versions,
            "initial_correct": versions[0]["correct"]}


WRONG = version("generate", None, False, False)


def test_a_repair_not_followed_by_a_test_returned_no_new_code():
    r = row("t", 0, "fixed_retry", ["test", "debug", "test", "debug", "debug", "give_up"],
            [WRONG, version("repair", 0, False, False), version("repair", 1, False, False),
             version("repair", 2, False, False)])
    events = e3b.calls(r, "debug")
    assert [e["round"] for e in events] == [1, 2, 3]
    assert [e["no_new"] for e in events] == [False, True, True]
    assert [e["repeat_input"] for e in events] == [False, False, True]


def test_an_untested_repair_at_the_end_is_new_code():
    r = row("t", 0, "always_ask", ["test", "ask", "debug", "test", "debug", "test", "debug", "submit"],
            [WRONG, version("repair", 0, False, False), version("repair", 1, False, False),
             version("repair", 2, True, True)])
    events = e3b.calls(r, "debug")
    assert [e["no_new"] for e in events] == [False, False, False]
    assert events[-1]["out_correct"] is True


def test_ask_chain_uses_only_episodes_that_asked():
    asked = row("a", 0, "always_ask", ["test", "ask", "debug", "test", "submit"],
                [WRONG, version("repair", 0, True, True)])
    no_user = row("b", 0, "always_ask", ["test", "debug", "test", "submit"], [WRONG, version("repair", 0, True, True)])
    found = e3b.collect([asked, no_user])
    assert [e["task"] for e in found["ask"]] == ["a"]


def test_matched_baseline_is_round_one_on_the_same_task_in_other_repeats():
    rows = []
    for rep, first_fix in ((0, False), (1, True), (2, True)):
        versions = [WRONG, version("repair", 0, first_fix, first_fix)]
        actions = ["test", "debug", "test"]
        if not first_fix:
            versions.append(version("repair", 1, False, False))
            actions += ["debug", "test"]
        rows.append(row("t", rep, "fixed_retry", actions + ["give_up" if not first_fix else "submit"], versions))
    events = e3b.collect(rows)["plain"]
    m = e3b.matched(events, "plain", 2, {}, np.random.default_rng(0))
    assert m["round_k"]["rate"] == 0.0 and m["baseline"]["rate"] == 1.0
    assert m["difference"]["rate"] == -1.0 and m["n_dropped"] == 0

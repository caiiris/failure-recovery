from repro.ask import hec_rounds as hr


class FakeAgent:
    """Repair returns parent + "+" (or "+ok" when the hint is the whole description), so the
    tree, the parent each repair saw, its hint and seed can all be read back."""

    def __init__(self):
        self.calls = []

    def repair_solution(self, task, code, feedback, seed=None):
        hint = feedback["simulated_human_hint"]
        self.calls.append({"code": code, "hint": hint, "seed": seed, "feedback": feedback["visible_test_result"]})
        return {"code": code + ("+ok" if hint == "DESC" else "+"), "raw_response": "", "usage": {}}


def fake_grade(task, code, hidden, sandbox):
    ok = code.endswith("ok")
    return {"correct": ok, "visible_passed": ok, "visible_result": {"passed": ok, "feedback": f"fb:{code}"}}


def fake_hint(task, code, feedback, agent, user, seed):
    return f"Q about {code}", {"ask_call": {"seed": seed}, "feedback_seen": feedback}


def row(seed=1000):
    return {"seed": seed, "task_id": "T", "first": {"code": "F", "correct": False, "visible_passed": False},
            "repairs": {"none": {"code": "N1", "correct": False, "visible_passed": False},
                        "ask_q": {"code": "Q1", "correct": False, "visible_passed": False,
                                  "ask_call": {"raw_response": " what? "}, "user": {"answers": "this"}},
                        "ask": {"code": "C1ok", "correct": True, "visible_passed": True},
                        "fresh": {"code": "R", "correct": False, "visible_passed": False}}}


def run(monkeypatch, r=None):
    monkeypatch.setattr(hr, "grade", fake_grade)
    monkeypatch.setattr(hr, "realistic_hint", fake_hint)
    agent = FakeAgent()
    out = hr.run_tree(r or row(), {"human_hint": "DESC"}, "", agent, None, None)
    return out, agent


def test_tree_nodes_and_stopping(monkeypatch):
    out, _ = run(monkeypatch)
    nodes = out["nodes"]
    # C1 passed its visible tests in Q9, so the ceiling-first branch stops there.
    assert "C2" not in nodes and "C3" not in nodes
    assert set(nodes) == {"N2", "N3", "Q2", "Q3", "NQ2", "NQ3", "NC2", "NNQ3", "NNC3"}
    # NC2 got the whole description and passed, so NC3 is not run.
    assert nodes["NC2"]["visible_passed"] and nodes["NNC3"]["visible_passed"]
    assert all(out["q9_regrade"][n]["matches_q9"] for n in ("N1", "Q1", "C1"))


def test_each_repair_sees_its_parent_hint_and_depth_seed(monkeypatch):
    out, agent = run(monkeypatch)
    by_code = {c["code"]: c for c in agent.calls}
    nodes = out["nodes"]
    assert nodes["N2"]["code"] == "N1+" and nodes["N3"]["code"] == "N1++"
    assert by_code["N1"]["feedback"]["feedback"] == "fb:N1"
    q1_hint = hr.q9_hint(row())
    assert q1_hint.startswith("You asked:\nwhat?") and "this" in q1_hint
    q2_call = next(c for c in agent.calls if c["code"] == "Q1")
    assert q2_call["hint"] == q1_hint and q2_call["seed"] == 1000 + hr.REPAIR_SEED + 2
    q3_call = next(c for c in agent.calls if c["code"] == "Q1+")
    assert q3_call["hint"] == q1_hint and q3_call["seed"] == 1000 + hr.REPAIR_SEED + 3
    # Asking after one failure: the question is about N1's code and feedback; the hint is kept for NQ3.
    assert nodes["NQ2"]["asked_about"] == "N1" and nodes["NQ2"]["ask_call"]["seed"] == 1000 + 40
    assert nodes["NQ2"]["feedback_seen"] == "fb:N1"
    nq3 = [c for c in agent.calls if c["hint"] == "Q about N1"]
    assert len(nq3) == 2 and {c["code"] for c in nq3} == {"N1", "N1+"}
    assert nodes["NNQ3"]["asked_about"] == "N2" and nodes["NNQ3"]["parent"] == "N2"
    assert all(c["seed"] == 1000 + hr.REPAIR_SEED + 2 for c in agent.calls if c["code"] in ("N1", "Q1"))


def test_branch_stops_when_first_repair_passes(monkeypatch):
    r = row()
    r["repairs"]["none"] = {"code": "N1ok", "correct": True, "visible_passed": True}
    out, _ = run(monkeypatch, r)
    assert not any(n.startswith("N") for n in out["nodes"])
    assert set(out["nodes"]) == {"Q2", "Q3"}


def test_summary_paths_hold_a_visible_pass():
    import pytest
    from repro.analysis.hec_rounds_summary import path_outcomes
    v = lambda c, p: {"correct": c, "visible_passed": p}
    nodes = {"N1": v(False, False), "N2": v(True, True), "NQ2": v(False, True)}
    assert path_outcomes(nodes, ("N1", "N2", "N3")) == [0.0, 1.0, 1.0]
    assert path_outcomes(nodes, ("N1", "NQ2", "NQ3")) == [0.0, 0.0, 0.0]
    with pytest.raises(KeyError):
        path_outcomes({"N1": v(False, False)}, ("N1", "N2", "N3"))

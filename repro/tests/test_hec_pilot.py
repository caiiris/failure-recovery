"""Q8 summary (repro/ask/hec_pilot.py) on synthetic rows: strata, placebo contrast, verdict."""
from repro.ask import hec_pilot as hp


def row(pid, cat, sample, first, none=None, ask=None, fresh=None):
    repairs = {} if none is None else {c: {"correct": v, "same_code": False}
                                       for c, v in (("none", none), ("ask", ask), ("fresh", fresh))}
    return {"task_id": f"{pid}#{cat}", "problem_id": pid, "category": cat, "sample": sample,
            "first": {"correct": first}, "repairs": repairs, "status": "ok"}


def rows():
    out = []
    for i in range(10):
        pid = f"HumanEval/{i}"
        within = i < 6
        for s in range(2):
            out.append(row(pid, "original", s, within) if within else row(pid, "original", s, False, False, False, False))
            # damaged: always fails first; asking fixes it only on problems within reach
            out.append(row(pid, "1p", s, False, False, within, False))
    return out


def test_reach_strata_and_ask_effect_beyond_placebo():
    s = hp.summarize(rows(), boot=200)
    assert s["problems_within_reach"] == 6 and s["problems_beyond_reach"] == 4
    cells = s["repair_success_on_failed_attempts"]
    assert cells["damaged/within"]["ask_pct"]["est"] == 100 and cells["damaged/beyond"]["ask_pct"]["est"] == 0
    assert cells["damaged/all"]["ask_minus_none"]["est"] == 60
    assert cells["original/all"]["ask_minus_none"]["est"] == 0  # placebo cell: only beyond-reach problems fail
    assert s["ask_effect_beyond_placebo"]["ask"]["all"]["est"] == 60
    assert s["decision"]["ask"]["verdict"] == "above bar" and "ask_q" not in s["decision"]
    assert s["first_attempt_correct_pct"]["original"]["est"] == 60


def test_load_rows_keeps_last_ok_row(tmp_path):
    import json
    p = tmp_path / "t.jsonl"
    p.write_text(json.dumps({"task_id": "a#1p", "sample": 0, "status": "error"}) + "\n"
                 + json.dumps(row("a", "1p", 0, True)) + "\n")
    assert len(hp.load_rows(p)) == 1


class FakeAgent:
    def __init__(self, reply):
        self.reply, self.sent = reply, []

    def complete(self, messages, seed=None, max_tokens=None):
        self.sent.append(messages[0]["content"])
        return {"raw_response": self.reply}


def test_realistic_user_sees_original_and_answers_only_the_questions():
    from repro.adapters.humanevalcomm_tasks import HINT, RENAMED, original_description
    original = "def double(x):\n    \"\"\"Double x.\"\"\""
    task = {"prompt": "def candidate(x):\n    \"\"\"Change x.\"\"\"",
            "human_hint": HINT.format(original=original) + RENAMED.format(name="candidate")}
    assert original_description(task["human_hint"]) == original
    agent = FakeAgent("What should x become?")
    user = FakeAgent("QUALITY=3 ANSWERS=```Return twice x.```")
    hint, extra = hp.realistic_hint(task, "def candidate(x):\n    return x", "failed", agent, user, seed=1)
    assert "Change x." in agent.sent[0] and "Double x." not in agent.sent[0]
    assert "Double x." in user.sent[0] and "What should x become?" in user.sent[0]
    assert "What should x become?" in hint and "Return twice x." in hint and "Double x." not in hint
    assert extra["user"]["parse_ok"] and extra["answer_chars"] == len("Return twice x.")


def test_summary_reports_ask_q_when_present():
    rs = rows()
    for r in rs:
        if r["repairs"]:
            r["repairs"]["ask_q"] = {"correct": r["repairs"]["none"]["correct"], "same_code": False,
                                     "user": {"parse_ok": True, "answer_has_code": False}, "answer_chars": 10}
    s = hp.summarize(rs, boot=50)
    assert s["conditions"] == ["none", "ask", "fresh", "ask_q"]
    assert s["decision"]["ask_q"]["verdict"] == "below bar"
    assert s["tara_parameters_train"]["helpful_repair_from"] == "ask_q"

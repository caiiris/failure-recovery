"""Hint pilot (repro/ask/hint_pilot.py) without model calls: parsing, hint-test choice,
the clarify flow, held-out grading and the summary."""
import json

from repro.ask import hint_pilot as hp

STARTER = "class Solution:\n    def double(self, x: int) -> int:\n        "
CASE = {
    "starter_code": STARTER,
    "public": [{"input": "1", "output": "2", "testtype": "functional"}],
    "private": [{"input": "3", "output": "6", "testtype": "functional"},
                {"input": "1000000", "output": "2000000", "testtype": "functional"},
                {"input": "-4", "output": "-8", "testtype": "functional"}],
}
GOOD = "class Solution:\n    def double(self, x: int) -> int:\n        return 2 * x\n"
# right on the hint test (shortest failing input "3") only
HINT_ONLY = "class Solution:\n    def double(self, x: int) -> int:\n        return 6 if x == 3 else x\n"
ITEM = {"key": "q1_p0", "instance_id": "q1", "patch_id": 0, "code": "class Solution: pass\n",
        "feedback": "Passed 0/1 public tests.", "hint_test_index": 0, "hint_test_outcome": "got: 3"}


class FakeAgent:
    def __init__(self, ask_reply="1. What should negative inputs return?", repair_code=GOOD, replies=None):
        self.replies = list(replies) if replies else None
        self.ask_reply, self.repair_code, self.calls = ask_reply, repair_code, []

    def complete(self, messages, seed=None, max_tokens=None):
        self.calls.append(("complete", messages))
        reply = self.replies.pop(0) if self.replies else self.ask_reply
        return {"raw_response": reply, "code": hp.extract_code(reply), "usage": {}, "finish_reason": "stop"}

    def repair_solution(self, problem, code, visible_feedback, seed=None):
        self.calls.append(("repair", visible_feedback["simulated_human_hint"]))
        return {"code": self.repair_code, "raw_response": self.repair_code, "usage": {}, "finish_reason": "stop"}


class FakeUser:
    def __init__(self, reply="QUALITY=3 ANSWERS=```Negative inputs are doubled too.```"):
        self.reply, self.prompts = reply, []

    def complete(self, messages, seed=None, max_tokens=None):
        self.prompts.append(messages[0]["content"])
        return {"raw_response": self.reply, "usage": {}, "finish_reason": "stop"}


def run(condition, agent=None, user=None):
    agent, user = agent or FakeAgent(), user or FakeUser()
    row = hp.run_one(ITEM, condition, 0, agent, user, {"prompt": "Double x."}, CASE, 42, 100)
    return row, agent, user


def test_parse_user_uses_humanevalcomm_regexes():
    p = hp.parse_user("QUALITY=2 and ANSWERS=```It returns -8 for -4.```")
    assert p == {"quality": 2, "answers": "It returns -8 for -4.", "parse_ok": True, "answer_has_code": False}
    assert hp.parse_user("QUALITY=3 ANSWERS=```use class Solution: ...```")["answer_has_code"]
    missing = hp.parse_user("QUALITY: 3, ANSWERS: no fences")
    assert missing["answers"] == "" and missing["quality"] is None and not missing["parse_ok"]


def test_pick_hint_test_is_shortest_failing_input():
    hidden = [{"input": "12345"}, {"input": "1"}, {"input": "22"}]
    assert hp.pick_hint_test(hidden, [False, True, False]) == 2
    assert hp.pick_hint_test(hidden, [True, True, True]) is None


def test_none_has_no_hint_and_grades_without_hint_test():
    row, agent, _ = run("none")
    assert agent.calls == [("repair", "")]
    assert row["success"] and row["hint_test_ok"] and row["public_ok"] == [True]


def test_hint_test_excluded_from_success():
    row, _, _ = run("test_hint", agent=FakeAgent(repair_code=HINT_ONLY))
    assert row["hint_test_ok"] and not row["success"]
    assert "input:\n3\nexpected: 6\ngot: 3" in row["hint"]


def test_clarify_dialogue_reaches_repair():
    row, agent, user = run("clarify")
    assert row["asked"] and row["communicated"] and row["user"]["quality"] == 3
    assert "Negative inputs are doubled too." in agent.calls[-1][1]
    assert "What should negative inputs return?" in user.prompts[0]
    assert "input:\n3\nexpected output: 6" in user.prompts[0]  # the user's "original description"
    assert user.prompts[0].startswith("The original description of a coding problem is modified")


def test_clarify_code_first_skips_user():
    row, agent, user = run("clarify", agent=FakeAgent(ask_reply="```python\nx = 1\n```"))
    assert not row["asked"] and user.prompts == [] and agent.calls[-1] == ("repair", "")


def test_clarify_hec_code_first_is_the_repair():
    agent = FakeAgent(replies=[f"```python\n{GOOD}```"])
    row, agent, user = run("clarify_hec", agent=agent)
    assert not row["asked"] and user.prompts == [] and len(agent.calls) == 1 and row["success"]
    assert agent.calls[0][1][0]["content"].startswith(hp.PROMPT_PHASE1.split("{")[0])


def test_clarify_hec_questions_continue_the_chat():
    agent = FakeAgent(replies=["1. What about negatives?", f"Here:\n```python\n{GOOD}```"])
    row, agent, user = run("clarify_hec", agent=agent)
    assert row["asked"] and row["success"] and len(user.prompts) == 1
    second = agent.calls[1][1]
    assert [m["role"] for m in second] == ["user", "assistant", "user"]
    assert second[1]["content"] == "1. What about negatives?"
    assert second[2]["content"] == "Negative inputs are doubled too." + hp.PROMPT_2ND_ROUND


def test_clarify_hec_falls_back_to_first_response_code():
    agent = FakeAgent(replies=[f"Fix:\n```python\n{GOOD}```\nIs that right?", "no code here"])
    row, _, _ = run("clarify_hec", agent=agent)
    assert row["asked"] and not row["communicated"] and row["success"]


def test_deeper_adds_guidance_to_the_repair_prompt():
    agent = FakeAgent(replies=[f"```python\n{GOOD}```"])
    row, agent, _ = run("deeper", agent=agent)
    prompt = agent.calls[0][1][0]["content"]
    assert hp.DEEPER + "Fix the code." in prompt and "Hint from the user" not in prompt and row["success"]
    agent = FakeAgent(replies=[f"```python\n{GOOD}```"])
    row, agent, _ = run("test_hint_deeper", agent=agent)
    prompt = agent.calls[0][1][0]["content"]
    assert hp.DEEPER in prompt and "expected: 6" in prompt


def test_deeper_shares_the_repair_seed():
    seeds = {}
    for c in ("none", "deeper"):
        agent = FakeAgent(replies=[f"```python\n{GOOD}```"])
        agent.complete = lambda messages, seed=None, max_tokens=None, c=c: (
            seeds.__setitem__(c, seed) or {"raw_response": GOOD, "code": GOOD, "usage": {}, "finish_reason": "stop"})
        agent.repair_solution = lambda problem, code, fb, seed=None, c=c: (
            seeds.__setitem__(c, seed) or {"raw_response": GOOD, "code": GOOD, "usage": {}, "finish_reason": "stop"})
        run(c, agent=agent)
    assert seeds["none"] == seeds["deeper"]


def test_clarify_hec_user_mentions_the_user():
    agent = FakeAgent(replies=[f"```python\n{GOOD}```"])
    _, agent, _ = run("clarify_hec_user", agent=agent)
    assert agent.calls[0][1][0]["content"].endswith(hp.USER_AVAILABLE)


def test_okanagan_no_questions_is_plain_repair():
    row, agent, user = run("okanagan", agent=FakeAgent(ask_reply="no_questions"))
    assert not row["asked"] and user.prompts == [] and agent.calls[-1] == ("repair", "")
    assert agent.calls[0][1][0]["content"].startswith("Given the programming problem, ask clarifying questions")


def test_okanagan_questions_reach_the_repair():
    row, agent, user = run("okanagan")
    assert row["asked"] and row["communicated"] and len(user.prompts) == 1
    assert "Negative inputs are doubled too." in agent.calls[-1][1]


WRONG = "class Solution:\n    def double(self, x: int) -> int:\n        return x\n"


def test_final_code_takes_the_last_class_block():
    reply = f"Snippet:\n```python\nreturn x\n```\nFixed:\n```python\n{GOOD}```"
    assert hp.final_code(reply) == GOOD.strip()
    assert hp.final_code("no code") == "no code"


def test_reason_is_one_round_with_reasoning_prompt():
    agent = FakeAgent(replies=[f"The code returns x.\n```python\n{GOOD}```"])
    row, agent, _ = run("reason", agent=agent)
    prompt = agent.calls[0][1][0]["content"]
    assert prompt.endswith(hp.REASON) and "Output ONLY" not in prompt and "## Your previous code" in prompt
    assert row["success"] and len(row["rounds"]) == 1 and len(agent.calls) == 1


def test_multi_none_is_memoryless_and_stops_on_public_pass():
    agent = FakeAgent()
    codes = iter([WRONG, GOOD, WRONG])
    seen = []
    agent.repair_solution = lambda problem, code, fb, seed=None: (
        seen.append((code, fb["visible_test_result"]["feedback"], seed))
        or {"code": next(codes), "raw_response": "", "usage": {}, "finish_reason": "stop"})
    row, _, _ = run("multi_none", agent=agent)
    assert len(row["rounds"]) == 2 and row["success"] and row["rounds"][0]["unchanged"] is False
    assert seen[1][0] == WRONG and "Passed 0/1 public tests" in seen[1][1]  # latest code, new feedback
    assert seen[1][2] == seen[0][2] + 10


def test_multi_reason_history_continues_the_chat():
    agent = FakeAgent(replies=[f"Hmm.\n```python\n{WRONG}```", f"Now:\n```python\n{WRONG}```",
                               f"Rethink:\n```python\n{GOOD}```"])
    row, agent, _ = run("multi_reason_history", agent=agent)
    assert len(row["rounds"]) == 3 and row["success"] and row["rounds"][2]["success"]
    assert [r["unchanged"] for r in row["rounds"]] == [False, True, False]
    third = agent.calls[2][1]
    assert [m["role"] for m in third] == ["user", "assistant", "user", "assistant", "user"]
    assert third[2]["content"].startswith("Your new code still fails") and third[2]["content"].endswith(hp.REASON)


def test_debug_round_one_shares_the_none_seed():
    seeds = {}
    for c in ("none", "reason", "multi_none"):
        agent = FakeAgent()
        agent.complete = lambda messages, seed=None, max_tokens=None, c=c: (
            seeds.setdefault(c, seed) and None or {"raw_response": f"```python\n{GOOD}```", "usage": {},
                                                   "finish_reason": "stop"})
        agent.repair_solution = lambda problem, code, fb, seed=None, c=c: (
            seeds.setdefault(c, seed) and None or {"raw_response": GOOD, "code": GOOD, "usage": {},
                                                   "finish_reason": "stop"})
        run(c, agent=agent)
    assert seeds["none"] == seeds["reason"] == seeds["multi_none"]


def test_summarize_pairs_conditions():
    rows = []
    for q, (none_ok, hint_ok) in {"a": (0, 1), "b": (0, 1), "c": (1, 1)}.items():
        for cond, ok in (("none", none_ok), ("test_hint", hint_ok)):
            rows.append({"key": f"{q}_p0", "instance_id": q, "condition": cond, "sample": 0, "success": bool(ok),
                         "success_hidden_only": bool(ok), "hint_test_ok": bool(ok),
                         "repair_call": {"finish_reason": "stop"}})
    s = hp.summarize(rows, boot=200)
    assert s["conditions"]["none"]["repair_success"] == round(1 / 3, 3)
    assert s["conditions"]["test_hint"]["repair_success"] == 1.0
    assert s["conditions"]["test_hint"]["delta_vs_none"] == round(2 / 3, 3)
    json.dumps(s)


def test_load_problems_released_until_is_inclusive(monkeypatch):
    dated = [{"question_id": q, "contest_date": d} for q, d in
             [("a", "2024-11-02T00:00:00"), ("b", "2024-11-12T00:00:00"), ("c", "2024-11-16T00:00:00")]]
    monkeypatch.setattr(hp, "select_problems", lambda difficulty, after: dated)
    monkeypatch.setattr(hp, "LCBTests", lambda problems: problems)
    by_id, _ = hp.load_problems(None, "2024-11-12")
    assert sorted(by_id) == ["a", "b"]

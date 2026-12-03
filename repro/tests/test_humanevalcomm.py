"""HumanEvalComm port (repro/ask/humanevalcomm.py): copied strings and functions match the
clone at external/human-eval-comm (skipped without it), the test runner's quirks, and the
three-round flow without model calls."""
import ast
import json
import random
import re

import pytest

from repro.ask import humanevalcomm as hec

needs_clone = pytest.mark.skipif(not (hec.HEC_DIR / "generate_response.py").exists(),
                                 reason="external/human-eval-comm not cloned")


def their_module(name: str, functions: tuple[str, ...]) -> dict:
    src = (hec.HEC_DIR / name).read_text()
    nodes = [n for n in ast.parse(src).body
             if (isinstance(n, ast.FunctionDef) and n.name in functions)
             or (isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant))]
    ns = {"re": re}
    exec(compile(ast.Module(nodes, []), name, "exec"), ns)
    return ns


@needs_clone
def test_prompts_match_their_code():
    import yaml
    config = yaml.safe_load((hec.HEC_DIR / "config.yaml").read_text())
    assert hec.PROMPT_PHASE1 == config["phase1_prompts"]["prompt1"]
    assert hec.PROMPT_EVALUATE == config["phase2_prompts"]["prompt1"]
    theirs = their_module("generate_response.py", ())
    assert hec.ORIGINAL_PROMPT_START_0 == theirs["ORIGINAL_PROMPT_START_0"]
    assert hec.PROMPT_2ND_ROUND == theirs["PROMPT_2ND_ROUND"]
    from repro.ask.hint_pilot import OK_PROMPT_CLARIFY_Q
    assert OK_PROMPT_CLARIFY_Q == theirs["OK_PROMPT_CLARIFY_Q"]


@needs_clone
def test_regex_functions_match_their_code():
    gen = their_module("generate_response.py", ("response_2_code", "response_2_code_if_no_text"))
    ana = their_module("intermedia_analyze.py", ("response_2_code",))
    samples = ["```python\nx = 1\n```", "  ```\ny = 2\n```  ", "Questions?\n1. a\n2. b",
               "Here:\n```python\nz = 3\n```\nDone", "```python\na = 1\n```\ntext after\n```python\nb = 2\n```",
               "```python\nunclosed", ""]
    for s in samples:
        assert hec.response_2_code(s) == gen["response_2_code"](s) == ana["response_2_code"](s)
        assert hec.response_2_code_if_no_text(s) == gen["response_2_code_if_no_text"](s)


@needs_clone
def test_split_and_remove_chunk_matches_theirs():
    import random as global_random
    ns = their_module("generate_response.py", ("split_and_remove_chunk", "calculate_percentage_integer"))
    ns["random"] = global_random
    text = " ".join(f"w{i}" for i in range(57))
    for pct in (30, 50, 90):
        global_random.seed(7)
        theirs = ns["split_and_remove_chunk"](text, pct)
        global_random.seed(7)
        assert hec.split_and_remove_chunk(text, pct, global_random) == theirs


def test_routing_and_extraction():
    assert hec.response_2_code_if_no_text("```python\nx = 1\n```") == "x = 1"
    assert hec.response_2_code_if_no_text("Sure:\n```python\nx = 1\n```") == ""
    assert hec.response_2_code("Sure:\n```python\nx = 1\n```") == "x = 1"


def test_parse_evaluator_missing_fields_are_empty():
    assert hec.parse_evaluator("QUALITY=3\nANSWERS=```It sorts ascending.```") == ("It sorts ascending.", "3")
    assert hec.parse_evaluator("QUALITY 2 ANSWERS: none") == ("", "2")
    assert hec.parse_evaluator("nothing") == ("", "")


def test_remove_chunk_size_and_determinism():
    text = " ".join(f"w{i}" for i in range(40))
    a = hec.split_and_remove_chunk(text, 50, random.Random("q:50"))
    assert a == hec.split_and_remove_chunk(text, 50, random.Random("q:50"))
    assert len(a.split()) == 20
    assert hec.split_and_remove_chunk("one", 30, random.Random(0)) == "one"


def test_runner_quirks():
    tests = [{"input": "2", "output": "4", "relation": "=="},
             {"input": "3", "output": "9", "relation": "=="},
             {"input": "", "output": "", "relation": "candidate(5) == 25"},
             {"input": "1", "output": "", "relation": "print($input$ == 1)"}]
    code = "def candidate(x):\n    print('noise')\n    return x * x\n"
    passed, status = hec.solution_evaluation_HumanEval(code, tests, "square")
    assert passed == [0, 1, 2] and status == ["4", "9", "True"]  # $input$ relation never runs
    passed, status = hec.solution_evaluation_HumanEval("def square(x):\n    while True: pass\n", tests[:1], "square", 1)
    assert passed == [] and status == ["Timeout"]
    assert hec.test_pass_rate(0, 0) == 0.0


class FakeChat:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, messages, seed=None):
        self.calls.append(messages)
        return {"text": self.replies.pop(0), "finish_reason": "stop", "usage": None}


class FakeGraders:
    def grade(self, item, code):
        ok = "return 2 * x" in code
        return {"passed": int(ok), "run": 1, "total": 1, "test_pass_rate": float(ok), "grader": "fake"}


ITEM = {"id": "humanevalcomm:HumanEval/0:prompt1a", "benchmark": "humanevalcomm", "problem": "HumanEval/0",
        "category": "prompt1a", "original_mode": False, "description": "def candidate(x): ...",
        "original": "def double(x): return twice x"}
GOOD = "```python\ndef double(x):\n    return 2 * x\n```"


def test_code_first_response_skips_evaluator():
    coder, ev = FakeChat([GOOD]), FakeChat([])
    row = hec.run_item(ITEM, coder, ev, FakeGraders())
    assert row["pass"] and not row["routed_to_evaluator"] and not row["communicated"] and ev.calls == []
    assert row["question_quality"] == "0"
    assert coder.calls[0][0]["content"] == hec.PROMPT_PHASE1.format(problem=ITEM["description"])


def test_questions_get_answers_and_second_round():
    coder = FakeChat(["Should it double or triple?", "Sure.\n" + GOOD])
    ev = FakeChat(["QUALITY=3 ANSWERS=```Double it.```"])
    row = hec.run_item(ITEM, coder, ev, FakeGraders())
    assert row["routed_to_evaluator"] and row["communicated"] and row["pass"]
    assert row["question_quality"] == "3" and row["answer"] == "Double it."
    prompt = ev.calls[0][0]["content"]
    assert "### Modified Problem Description: def candidate(x): ..." in prompt
    assert "### Original Description: def double(x): return twice x" in prompt
    assert [m["role"] for m in coder.calls[1]] == ["user", "assistant", "user"]
    assert coder.calls[1][2]["content"] == "Double it." + hec.PROMPT_2ND_ROUND


def test_text_then_code_routes_but_is_not_communication():
    coder = FakeChat(["Here is my code:\n" + GOOD, "no code"])
    ev = FakeChat(["QUALITY=1 ANSWERS=``` ```"])
    row = hec.run_item(ITEM, coder, ev, FakeGraders())
    assert row["routed_to_evaluator"] and not row["communicated"]
    assert row["code_round"] == "" and row["pass"]  # graded on the first response's code block


def test_original_prompt_includes_description():
    item = dict(ITEM, original_mode=True, category="prompt")
    coder = FakeChat([GOOD])
    hec.run_item(item, coder, FakeChat([]), FakeGraders())
    assert coder.calls[0][0]["content"] == hec.ORIGINAL_PROMPT_START_0 + ITEM["description"]


def test_summarize_metrics():
    rows = []
    for i, (b, comm, qq, ok) in enumerate([("humaneval", False, "0", True), ("humaneval", False, "0", False),
                                            ("humanevalcomm", True, "3", True), ("humanevalcomm", False, "0", False)]):
        rows.append({"benchmark": b, "problem": f"p{i % 2}", "category": "prompt" if b == "humaneval" else "prompt1a",
                     "communicated": comm, "routed_to_evaluator": comm, "question_quality": qq,
                     "answer": "a" if comm else "", "pass": ok, "test_pass_rate": float(ok),
                     "first_call": {"finish_reason": "stop"}})
    s = hec.summarize(rows, boot=50)
    comm = s["benchmarks"]["humanevalcomm"]["prompt1a"]
    assert comm["communication_rate"] == 0.5 and comm["good_question_rate"] == 0.5 and comm["pass_at_1"] == 0.5
    assert "pass_at_1_ttest_vs_original" in comm
    json.dumps(s)

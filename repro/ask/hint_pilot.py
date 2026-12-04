"""Hint pilot (Q runs): does a hint from a simulated user raise repair success?

Spec and design reasons: the Q1 run folder's results.md. Three stages:

  pool       failed first attempts from a baseline generation run (F1: Qwen2.5-Coder-32B,
             LCB-medium), restricted to post-release problems, failing public tests and at
             least one of the 12 hidden tests. For each, picks the hint test (the failing
             hidden test with the shortest input) and records the public-test feedback.
  run        repairs each pooled attempt under each condition, then grades:
               none       the adapter's repair prompt (repro/adapters/agent.py), unchanged
               test_hint  same prompt, hint slot = the hint test (input, expected, got)
               clarify    our ASK action: the controller has decided to ask, so the model
                          must write clarifying questions; the simulated user answers; the
                          repair prompt's hint slot gets the questions and answers.
               clarify_hec  HumanEvalComm's protocol (repro/ask/humanevalcomm.py) at the
                          repair step: their round-1 prompt ("either generate code or ask
                          clarifying questions") with the repair context as the problem; a
                          response that starts with a code block is the repair; otherwise the
                          simulated user answers and the model continues the chat with their
                          second-round prompt.
  Follow-ups (Q4): is it the wording?
               deeper            `none` with DEEPER before "Fix the code." (the failing test may
                                 be a symptom; hidden tests exist; rethink the approach)
               test_hint_deeper  `test_hint` with DEEPER
               clarify_hec_user  `clarify_hec` with USER_AVAILABLE appended to the repair context
               okanagan          Okanagan's separate question step (OK_PROMPT_CLARIFY_Q, NO_QUESTIONS
                                 allowed) on the repair context; questions go to the user and
                                 into the repair's hint slot, as in `clarify`
  Follow-ups (Q5): does debugging improve with reasoning and memory?
               reason                `none` with REASON instead of the code-only instruction: explain
                                     why the code fails, then give the code (last code block)
               multi_none            up to MULTI_ROUNDS repairs with the adapter's prompt, each a fresh
                                     single message with only the latest code and its public-test
                                     feedback (Tara's collection loop); stops when public tests pass
               multi_reason_history  the same rounds as one chat: REASON in round 1, then FOLLOW_UP with
                                     the new feedback, so the model sees its reasoning and earlier code
             Round 1 uses the same seed as `none`, so every condition pairs with Q2's rows.
             The simulated user is HumanEvalComm's evaluator (prompt, temperature 1.0,
             parsing), with the problem as the "modified description" and the problem plus
             the hint test as the "original description". Responses are routed to the
             user with their rule (does not start with a code block).
  summarize  repair success per condition, paired differences with a bootstrap over
             problems, communication rate, question quality, leakage checks.

Grading: the shared grader (repro/lcb/grader.py) with the LCB import header, as in F1.
Success = passes all public tests and every hidden test except the hint test, which is
excluded for every condition so all conditions are graded on the same tests.

  .venv/bin/python -m repro.ask.hint_pilot pool --gen-dir <F1>/qwen25_32b --out <run>/eval/pool.jsonl
  .venv/bin/python -m repro.ask.hint_pilot run --pool <run>/eval/pool.jsonl --out <run>/eval/trajectories.jsonl \\
      --model qwen2.5-coder:7b-instruct --base-url http://localhost:11434/v1 --limit 4
  .venv/bin/python -m repro.ask.hint_pilot summarize <run>/eval/trajectories.jsonl --out <run>/eval/summary.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

from repro.adapters.lcb_tasks import QWEN25_CODER_32B_RELEASE, LCBTests, select_problems
from repro.adapters.sandboxes import LCBHarnessSandbox, clip, failure_feedback
from repro.ask.humanevalcomm import (EVALUATOR_TEMPERATURE, PROMPT_2ND_ROUND, PROMPT_EVALUATE, PROMPT_PHASE1,
                                     parse_evaluator, response_2_code, response_2_code_if_no_text)
from repro.lcb.generate import LCB_PRELUDE
from repro.lcb.grader import GRADER, run_solution_functional
from repro.paper_code.lcb_harness import build_prompt, extract_code

DEFAULT_CONDITIONS = ("none", "test_hint", "clarify", "clarify_hec")
WORDING_CONDITIONS = ("deeper", "test_hint_deeper", "clarify_hec_user", "okanagan")
DEBUG_CONDITIONS = ("reason", "multi_none", "multi_reason_history")
CONDITIONS = DEFAULT_CONDITIONS + WORDING_CONDITIONS + DEBUG_CONDITIONS
DIALOGUE_CONDITIONS = ("clarify", "clarify_hec", "clarify_hec_user", "okanagan")
BASELINES = {"test_hint_deeper": "test_hint", "multi_reason_history": "multi_none"}
MULTI_ROUNDS = 3
PILOT_VERSION = "hint_pilot_v2"

TEST_HINT = """\
Your code is also wrong on this input, which is not one of the examples:
input:
{input}
expected: {expected}
{outcome}"""

ASK_CONTEXT = """\
Your previous attempt at this programming problem failed the public example tests.

## Problem
{problem}

## Your previous code
```python
{code}
```

## Test feedback
{feedback}

"""
# clarify: the controller has decided to ask, so the model must ask (our ASK action).
ASK_PROMPT = ASK_CONTEXT + """\
The user, who knows exactly how the solution must behave, is available to answer \
questions. Before you fix the code, ask the user clarifying questions that would help \
you solve the problem correctly and pass the tests: about requirements in the problem \
that are incomplete, inconsistent or ambiguous, or about why your code fails. Return \
the clarifying questions only, without code."""
DEEPER = """\
The failing test may be only a symptom: your code is also checked on hidden tests that \
you cannot see, so a fix that only handles this input is not enough. Check whether your \
approach is correct for the whole problem; if it is not, write a new solution with a \
correct approach.
"""

REASON = """\
Before writing code, explain step by step what your code does on the failing test and \
why the result is wrong. Then give the complete corrected `class Solution:` definition, \
with the method exactly as declared in the starter code, in a single ```python``` code \
block at the end of your answer."""

FOLLOW_UP = """\
Your new code still fails the public example tests.

## Test feedback
{feedback}

"""

USER_AVAILABLE = """

A user who knows exactly how the solution must behave, including on tests you cannot \
see, is available to answer clarifying questions."""

# HumanEvalComm generate_response.OK_PROMPT_CLARIFY_Q (Okanagan's question step), verbatim.
OK_PROMPT_CLARIFY_Q = ("Given the programming problem, ask clarifying questions if the requirements in the given "
                       "problem description are incomplete, inconsistent or ambiguous for solving the problem "
                       "correctly and passing the tests. \n If no need to ask clarifying questions, return strictly "
                       "'NO_QUESTIONS' only. Otherwise, return the clarifying questions. \n\n ### Problem: \n {problem}")

# The user's "original description": the problem plus the hint test, which the coder lacks.
USER_ORIGINAL = """\
{problem}

Additional example:
input:
{input}
expected output: {expected}"""

CLARIFY_HINT = """\
You asked:
{questions}

The user answered:
{answers}"""


# ---------------------------------------------------------------- pool

def load_problems(released_after: str | None = QWEN25_CODER_32B_RELEASE,
                  released_until: str | None = None, difficulty: str = "medium") -> tuple[dict, LCBTests]:
    problems = select_problems(difficulty, released_after)
    if released_until:
        problems = [p for p in problems if p["contest_date"][:10] <= released_until]
    return {str(p["question_id"]): p for p in problems}, LCBTests(problems)


def grade(code: str, tests: list[dict], starter: str) -> list[bool]:
    run_code = (LCB_PRELUDE + code) if code else code
    return [run_solution_functional(run_code, t.get("input", ""), t.get("output", ""), starter) for t in tests]


def pick_hint_test(hidden: list[dict], hidden_ok: list[bool]) -> int | None:
    """Failing hidden test with the shortest input (a user would give a small example)."""
    failing = [i for i, ok in enumerate(hidden_ok) if not ok]
    return min(failing, key=lambda i: (len(hidden[i].get("input", "")), i)) if failing else None


def build_pool(gen_dir: Path, released_after: str | None = QWEN25_CODER_32B_RELEASE,
               workers: int = 6, released_until: str | None = None, difficulty: str = "medium") -> list[dict]:
    by_id, tests = load_problems(released_after, released_until, difficulty)
    records = [json.loads(l) for l in (gen_dir / "critic_results.jsonl").read_text().splitlines() if l.strip()]
    if any(r.get("grader") != GRADER for r in records):
        raise SystemExit(f"{gen_dir}: records not graded with {GRADER}; regrade first (AGENTS.md)")
    candidates = [r for r in records if r["instance_id"] in by_id
                  and not r["L2_public_tests"] and r["y_pass_rate"] < 1]

    def one(r: dict) -> dict | None:
        qid = r["instance_id"]
        case = tests.problems[qid]
        text = (gen_dir / "raw_responses" / f"{qid}_p{r['patch_id']}.txt").read_text()
        code = extract_code(text)
        public_ok = grade(code, case["public"], case["starter_code"])
        hidden_ok = grade(code, case["private"], case["starter_code"])
        if all(public_ok) or all(hidden_ok) or len(case["private"]) < 2:
            return None  # disagrees with the record, or no held-out tests left after the hint
        first = public_ok.index(False)
        run_code = LCB_PRELUDE + code
        feedback = failure_feedback(sum(public_ok), len(public_ok), case["public"][first],
                                    LCBHarnessSandbox.diagnose(run_code, case["public"][first], case["starter_code"]))
        h = pick_hint_test(case["private"], hidden_ok)
        return {
            "key": f"{qid}_p{r['patch_id']}", "instance_id": qid, "patch_id": r["patch_id"],
            "contest_date": by_id[qid]["contest_date"][:10], "code": code, "feedback": feedback,
            "public_passed": sum(public_ok), "public_total": len(public_ok),
            "hidden_passed": sum(hidden_ok), "hidden_total": len(hidden_ok),
            "hint_test_index": h,
            "hint_test_outcome": LCBHarnessSandbox.diagnose(run_code, case["private"][h], case["starter_code"]),
            "source_generator": r["generator"], "grader": GRADER,
        }

    with ThreadPoolExecutor(workers) as pool:
        rows = [row for row in pool.map(one, candidates) if row]
    return sorted(rows, key=lambda row: (row["instance_id"], row["patch_id"]))


# ---------------------------------------------------------------- run

def request_seed(base_seed: int, key: str, sample: int) -> int:
    return (base_seed * 1_000_003 + zlib.crc32(f"{key}:{sample}".encode())) % 2**31


def parse_user(text: str) -> dict:
    """HumanEvalComm's evaluator parsing: a missing field is the empty string."""
    answer, quality = parse_evaluator(text)
    return {"quality": int(quality) if quality else None, "answers": answer, "parse_ok": bool(answer and quality),
            "answer_has_code": bool(re.search(r"class Solution|def \w+\(|\breturn\b", answer))}


def ask_user(user, questions: str, problem: dict, item: dict, case: dict, seed: int) -> tuple[dict, dict]:
    t = hint_fields(item, case)
    reply = user.complete([{"role": "user", "content": PROMPT_EVALUATE.format(
        missing_information=USER_ORIGINAL.format(problem=problem["prompt"], input=t["input"], expected=t["expected"]),
        clarifying_questions=questions, problem=problem["prompt"])}], seed=seed)
    return call_record(reply), parse_user(reply["raw_response"])


def hint_fields(item: dict, case: dict) -> dict:
    t = case["private"][item["hint_test_index"]]
    return {"input": clip(t["input"]), "expected": clip(t["output"]), "outcome": item["hint_test_outcome"]}


def call_record(call: dict) -> dict:
    keep = ("raw_response", "usage", "finish_reason", "latency_seconds", "model", "response_id", "decoding")
    return {k: call.get(k) for k in keep}


def repair_deeper(agent, problem: dict, code: str, feedback: dict, seed: int) -> dict:
    """LCBAgent.repair_solution's prompt with DEEPER before the final instruction."""
    from repro.adapters.agent import REPAIR_PROMPT
    hint = feedback["simulated_human_hint"]
    prompt = REPAIR_PROMPT.format(problem=problem["prompt"], code=code,
                                  feedback=feedback["visible_test_result"]["feedback"],
                                  hint=f"\n## Hint from the user\n{hint}\n" if hint else "")
    assert prompt.count("Fix the code.") == 1
    return agent.complete([{"role": "user", "content": prompt.replace("Fix the code.", DEEPER + "Fix the code.")}],
                          seed=seed)


def final_code(response: str) -> str:
    """Last code block with the class (a reasoning answer may quote snippets before it)."""
    blocks = re.findall(r"```(?:python)?\s*\n([\s\S]+?)```", response or "")
    with_class = [b for b in blocks if "class Solution" in b]
    return (with_class or blocks or [response or ""])[-1].strip()


def public_feedback(code: str, case: dict) -> tuple[list[bool], str | None]:
    """Public-test results and the feedback the adapter would show (None when all pass)."""
    public_ok = grade(code, case["public"], case["starter_code"])
    if all(public_ok):
        return public_ok, None
    first = public_ok.index(False)
    outcome = LCBHarnessSandbox.diagnose(LCB_PRELUDE + code, case["public"][first], case["starter_code"])
    return public_ok, failure_feedback(sum(public_ok), len(public_ok), case["public"][first], outcome)


def reason_prompt(problem: dict, code: str, feedback: str) -> str:
    from repro.adapters.agent import REPAIR_PROMPT
    prompt = REPAIR_PROMPT.format(problem=problem["prompt"], code=code, feedback=feedback, hint="")
    return prompt[:prompt.index("Fix the code.")] + REASON


def run_rounds(out: dict, agent, problem: dict, item: dict, case: dict, seed: int, reason: bool,
               history: bool, rounds: int) -> str:
    """Repair until the public tests pass or `rounds` repairs are used; returns the final code."""
    code, feedback, messages, log = item["code"], item["feedback"], [], []
    h = item["hint_test_index"]
    for k in range(rounds):
        s = seed + 10 * k  # round 1 shares `none`'s seed
        if reason:
            turn = FOLLOW_UP.format(feedback=feedback) + REASON if history and messages else \
                reason_prompt(problem, code, feedback)
            sent = (messages if history else []) + [{"role": "user", "content": turn}]
            try:
                call = agent.complete(sent, seed=s)
            except Exception as error:
                if k and history and re.search(r"context length|maximum context", str(error), re.IGNORECASE):
                    out["stopped"] = "context_length"
                    break
                raise
            new = final_code(call["raw_response"])
            messages = sent + [{"role": "assistant", "content": call["raw_response"]}]
        else:
            call = agent.repair_solution(problem, code, {"visible_test_result": {"feedback": feedback},
                                                         "simulated_human_hint": ""}, seed=s)
            new = call["code"]
        public_ok, feedback = public_feedback(new, case)
        hidden_ok = grade(new, case["private"], case["starter_code"])
        log.append({"repair_call": call_record(call), "code": new, "public_ok": public_ok,
                    "unchanged": new.strip() == code.strip(),
                    "success": all(public_ok) and all(ok for i, ok in enumerate(hidden_ok) if i != h)})
        code = new
        if feedback is None:
            break
    out["rounds"] = log
    out["repair_call"] = log[-1]["repair_call"] if log else None
    out["hint"] = ""
    return code


def run_hec(out: dict, agent, user, problem: dict, item: dict, case: dict, seed: int, context: dict,
            extra: str = "") -> str:
    """repro/ask/humanevalcomm.run_item with the repair context as the problem description."""
    messages = [{"role": "user", "content": PROMPT_PHASE1.format(problem=ASK_CONTEXT.format(**context).strip() + extra)}]
    first = agent.complete(messages, seed=seed + 1)  # both rounds may write code: the repair budget
    out["ask_call"] = call_record(first)
    response = first["raw_response"]
    out["communicated"] = response_2_code(response) == ""
    code = response_2_code_if_no_text(response)
    out["asked"] = code == ""
    if out["asked"]:
        out["user_call"], out["user"] = ask_user(user, response, problem, item, case, seed + 2)
        second = agent.complete(messages + [{"role": "assistant", "content": response},
                                            {"role": "user", "content": out["user"]["answers"] + PROMPT_2ND_ROUND}],
                                seed=seed)
        out["repair_call"] = call_record(second)
        code = response_2_code(second["raw_response"])
    else:
        out["repair_call"] = out["ask_call"]
    out["hint"] = ""
    return code if code else response_2_code(response)


def run_one(item: dict, condition: str, sample: int, agent, user, problem: dict, case: dict,
            base_seed: int, ask_max_tokens: int) -> dict:
    seed = request_seed(base_seed, item["key"], sample)
    out = {"key": item["key"], "instance_id": item["instance_id"], "patch_id": item["patch_id"],
           "condition": condition, "sample": sample, "seed": seed, "pilot": PILOT_VERSION}
    context = dict(problem=problem["prompt"], code=item["code"], feedback=item["feedback"])
    if condition in DEBUG_CONDITIONS:
        code = run_rounds(out, agent, problem, item, case, seed, reason=condition != "multi_none",
                          history=condition == "multi_reason_history",
                          rounds=1 if condition == "reason" else MULTI_ROUNDS)
    elif condition in ("clarify_hec", "clarify_hec_user"):
        code = run_hec(out, agent, user, problem, item, case, seed, context,
                       USER_AVAILABLE if condition == "clarify_hec_user" else "")
    else:
        hint = ""
        if condition in ("test_hint", "test_hint_deeper"):
            hint = TEST_HINT.format(**hint_fields(item, case))
        elif condition == "okanagan":
            ask = agent.complete([{"role": "user", "content": OK_PROMPT_CLARIFY_Q.format(
                problem=ASK_CONTEXT.format(**context).strip())}], seed=seed + 1, max_tokens=ask_max_tokens)
            out["ask_call"] = call_record(ask)
            text = ask["raw_response"]
            out["asked"] = not re.search("no_questions", text, re.IGNORECASE)  # Okanagan's test
            out["communicated"] = out["asked"] and response_2_code(text) == ""
            if out["asked"]:
                out["user_call"], out["user"] = ask_user(user, text.strip(), problem, item, case, seed + 2)
                hint = CLARIFY_HINT.format(questions=text.strip(), answers=out["user"]["answers"])
        elif condition == "clarify":
            ask = agent.complete([{"role": "user", "content": ASK_PROMPT.format(**context)}],
                                 seed=seed + 1, max_tokens=ask_max_tokens)
            out["ask_call"] = call_record(ask)
            text = ask["raw_response"]
            out["communicated"] = response_2_code(text) == ""
            out["asked"] = response_2_code_if_no_text(text) == ""
            if out["asked"]:
                out["user_call"], out["user"] = ask_user(user, text.strip(), problem, item, case, seed + 2)
                hint = CLARIFY_HINT.format(questions=text.strip(), answers=out["user"]["answers"])
        out["hint"] = hint
        feedback = {"visible_test_result": {"feedback": item["feedback"]}, "simulated_human_hint": hint}
        if condition.endswith("deeper"):
            repair = repair_deeper(agent, problem, item["code"], feedback, seed)
        else:
            repair = agent.repair_solution(problem, item["code"], feedback, seed=seed)
        out["repair_call"] = call_record(repair)
        code = repair["code"]
    public_ok = grade(code, case["public"], case["starter_code"])
    hidden_ok = grade(code, case["private"], case["starter_code"])
    h = item["hint_test_index"]
    held_out = [ok for i, ok in enumerate(hidden_ok) if i != h]
    out.update({
        "code": code, "public_ok": public_ok, "hidden_ok": hidden_ok, "hint_test_ok": hidden_ok[h],
        "success": all(public_ok) and all(held_out),
        "success_hidden_only": all(held_out), "grader": GRADER,
    })
    return out


def run(args) -> None:
    from repro.adapters.agent import LCBAgent
    pool = [json.loads(l) for l in args.pool.read_text().splitlines() if l.strip()]
    if args.limit:
        rng = random.Random(args.seed)
        by_problem: dict[str, list[dict]] = {}
        for item in pool:
            by_problem.setdefault(item["instance_id"], []).append(item)
        chosen = sorted(by_problem)
        rng.shuffle(chosen)
        pool = [by_problem[q][0] for q in chosen[:args.limit]]  # one attempt per problem
    by_id, tests = load_problems(None, difficulty="all")
    agent = LCBAgent(args.base_url, args.model, args.api_key, temperature=args.temperature,
                     max_tokens=args.max_tokens, timeout=args.timeout)
    user = LCBAgent(args.user_base_url or args.base_url, args.user_model or args.model, args.api_key,
                    temperature=args.user_temperature, max_tokens=args.user_max_tokens, timeout=args.timeout)
    done = set()
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["key"], r["condition"], r["sample"]))
    jobs = [(item, c, s) for item in pool for c in args.conditions for s in range(args.samples)
            if (item["key"], c, s) not in done]
    print(f"{len(pool)} attempts x {len(args.conditions)} conditions x {args.samples} samples: "
          f"{len(jobs)} to run, {len(done)} done", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    lock, failures = Lock(), 0
    with ThreadPoolExecutor(args.workers) as ex, args.out.open("a") as f:
        futures = {ex.submit(run_one, item, c, s, agent, user,
                             {"prompt": build_prompt(by_id[item["instance_id"]])},
                             tests.problems[item["instance_id"]], args.seed,
                             args.ask_max_tokens): (item["key"], c, s)
                   for item, c, s in jobs}
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                row = fut.result()
            except Exception as error:  # a failed request is retried by rerunning (resumable)
                failures += 1
                print(f"FAILED {futures[fut]}: {type(error).__name__}: {error}", flush=True)
                continue
            with lock:
                f.write(json.dumps(row) + "\n")
                f.flush()
            print(f"[{n}/{len(jobs)}] {row['key']} {row['condition']} s{row['sample']}: "
                  f"success={row['success']} hint_test_ok={row['hint_test_ok']}"
                  + (f" asked={row['asked']}" if "asked" in row else ""), flush=True)
    if failures:
        sys.exit(f"{failures} jobs failed; rerun the same command to retry them")


# ---------------------------------------------------------------- summarize

def summarize(rows: list[dict], boot: int = 1000, seed: int = 42) -> dict:
    import numpy as np
    conditions = [c for c in CONDITIONS if any(r["condition"] == c for r in rows)]
    problems = sorted({r["instance_id"] for r in rows})
    # per problem, per condition: (successes, trials)
    table = {c: {q: [0, 0] for q in problems} for c in conditions}
    for r in rows:
        cell = table[r["condition"]][r["instance_id"]]
        cell[0] += r["success"]
        cell[1] += 1

    def rate(c, qs):
        s = sum(table[c][q][0] for q in qs)
        n = sum(table[c][q][1] for q in qs)
        return s / n if n else float("nan")

    rng = np.random.default_rng(seed)
    draws = [rng.choice(problems, size=len(problems), replace=True) for _ in range(boot)]

    def ci(f):
        vals = np.array([f(qs) for qs in draws])
        vals = vals[~np.isnan(vals)]
        return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)] if len(vals) else None

    out = {"pilot": PILOT_VERSION, "n_rows": len(rows), "n_problems": len(problems),
           "n_attempts": len({r["key"] for r in rows}), "bootstrap": {"B": boot, "seed": seed, "over": "problems"},
           "conditions": {}}
    for c in conditions:
        rs = [r for r in rows if r["condition"] == c]
        out["conditions"][c] = {
            "n": len(rs),
            "repair_success": round(rate(c, problems), 3), "ci95": ci(lambda qs: rate(c, qs)),
            "repair_success_hidden_only": round(sum(r["success_hidden_only"] for r in rs) / len(rs), 3),
            "hint_test_fixed": round(sum(r["hint_test_ok"] for r in rs) / len(rs), 3),
            "truncated": sum((r.get("repair_call") or {}).get("finish_reason") == "length" for r in rs),
        }
        bases = [b for b in dict.fromkeys([BASELINES.get(c, "none"), "none"]) if b != c and b in conditions]
        for i, base in enumerate(bases):
            out["conditions"][c][f"delta_vs_{base}"] = round(rate(c, problems) - rate(base, problems), 3)
            out["conditions"][c]["delta_ci95" if i == 0 else f"delta_vs_{base}_ci95"] = \
                ci(lambda qs, base=base: rate(c, qs) - rate(base, qs))
        if c in DEBUG_CONDITIONS:
            out["conditions"][c]["rounds"] = {
                "success_after_round": [round(sum(r["rounds"][min(k, len(r["rounds"])) - 1]["success"]
                                                  for r in rs if r["rounds"]) / len(rs), 3)
                                        for k in range(1, MULTI_ROUNDS + 1)],
                "repairs": sum(len(r["rounds"]) for r in rs),
                "unchanged_repairs": sum(x["unchanged"] for r in rs for x in r["rounds"]),
                "stopped_context_length": sum(r.get("stopped") == "context_length" for r in rs),
            }
    for c in DIALOGUE_CONDITIONS:
        cl = [r for r in rows if r["condition"] == c]
        if not cl:
            continue
        asked = [r for r in cl if r.get("asked")]
        quality = [r["user"]["quality"] for r in asked if r["user"]["quality"] is not None]
        out["conditions"][c]["dialogue"] = {
            "communication_rate": round(sum(r["communicated"] for r in cl) / len(cl), 3),
            "routed_to_user": len(asked),
            "good_question_rate": round(sum(q == 3 for q in quality) / len(cl), 3),
            "quality_counts": {str(k): quality.count(k) for k in (1, 2, 3)},
            "user_parse_failures": sum(not r["user"]["parse_ok"] for r in asked),
            "answers_with_code": sum(r["user"]["answer_has_code"] for r in asked),
            "success_when_asked": round(sum(r["success"] for r in asked) / len(asked), 3) if asked else None,
            "success_when_not_asked": (round(sum(r["success"] for r in cl if not r.get("asked"))
                                             / (len(cl) - len(asked)), 3) if len(cl) > len(asked) else None),
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("pool")
    s.add_argument("--gen-dir", type=Path, required=True, help="baseline generation dir with critic_results.jsonl")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--released-after", default=QWEN25_CODER_32B_RELEASE, help="'' for no lower bound")
    s.add_argument("--released-until", default=None, help="keep problems dated on or before this date")
    s.add_argument("--difficulty", default="medium", choices=["easy", "medium", "hard", "all"])
    s.add_argument("--workers", type=int, default=6)
    s = sub.add_parser("run")
    s.add_argument("--pool", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--base-url", required=True)
    s.add_argument("--api-key", default="EMPTY")
    s.add_argument("--user-model", default=None, help="simulated user; default: same as --model")
    s.add_argument("--user-base-url", default=None)
    s.add_argument("--conditions", nargs="+", default=list(DEFAULT_CONDITIONS), choices=CONDITIONS)
    s.add_argument("--samples", type=int, default=1, help="repairs per attempt and condition")
    s.add_argument("--limit", type=int, default=0, help="number of problems (one attempt each); 0 = all attempts")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--temperature", type=float, default=0.7)
    s.add_argument("--max-tokens", type=int, default=4000)
    s.add_argument("--ask-max-tokens", type=int, default=1000)
    s.add_argument("--user-temperature", type=float, default=EVALUATOR_TEMPERATURE)
    s.add_argument("--user-max-tokens", type=int, default=1000)
    s.add_argument("--timeout", type=float, default=300)
    s.add_argument("--workers", type=int, default=1)
    s = sub.add_parser("summarize")
    s.add_argument("trajectories", type=Path)
    s.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.cmd == "pool":
        rows = build_pool(args.gen_dir, args.released_after or None, args.workers, args.released_until, args.difficulty)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{len(rows)} attempts from {len({r['instance_id'] for r in rows})} problems -> {args.out}")
    elif args.cmd == "run":
        run(args)
    else:
        rows = [json.loads(l) for l in args.trajectories.read_text().splitlines() if l.strip()]
        summary = summarize(rows)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

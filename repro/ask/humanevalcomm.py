"""HumanEvalComm protocol (Wu & Fard, TOSEM 2025), ported from their code, on two benchmarks.

Source: github.com/jie-jw-wu/human-eval-comm at commit 794a91f, cloned to
external/human-eval-comm (gitignored; the repo has no license, so its data is not copied
into ours). Copied from it: the prompts (generate_response.py, config.yaml phase1/phase2
prompt1), the routing and code-extraction regexes, the evaluator's parsing, the
three-round structure (description_2_code_multi_rounds), the HumanEval test runner
(intermedia_analyze.solution_evaluation_HumanEval) and the metrics
(intermedia_analyze / syntactic_similarity_OER / measurement_summary_draw_heatmap).
repro/tests/test_humanevalcomm.py checks the copied strings against the clone.

Per item (one problem description):
  round 1    coder gets PROMPT_START + description. Their main loop uses this same flow for
             the original descriptions, with the code-only ORIGINAL_PROMPT_START_0.
  routing    response_2_code_if_no_text: a response that starts with a code block is code;
             anything else goes to the evaluator as clarifying questions.
  round 2    evaluator (phase-2 prompt1) sees the questions, the modified and the original
             description; returns QUALITY (1-3) and ANSWERS.
  round 3    coder continues the chat: [round-1 prompt, its response, answer + PROMPT_2ND_ROUND];
             code = first code block (response_2_code).
  grading    if the final code is empty, the first code block of the round-1 response.

Benchmarks:
  humaneval        original HumanEval descriptions (field `prompt`), 164
  humanevalcomm    modified descriptions prompt1a ... prompt3acp: 762 in the paper + 13 prompt3acp
  lcb              LiveCodeBench LeetCode problems released after Qwen2.5-Coder (103),
                   original description = statement + starter code
  lcb_remove{P}    same problems, P% of the statement's words removed as one random chunk
                   (their split_and_remove_chunk, paper RQ4); the starter code is kept so the
                   tests can call the method

Deviations from their code (see the run folder's results.md):
  - evaluator = the coder's model (no OpenAI key), at their evaluator temperature 1.0;
    theirs is gpt-3.5-turbo-0125.
  - ORIGINAL_PROMPT_START_0 has no {problem} slot, so their .format() sends the instruction
    without the problem; we append the description (as the paper's numbers imply).
  - max_tokens = 512 new tokens (the paper's setting); their script passes max_length=512,
    which also counts the prompt. Greedy decoding, as their open-model runs.
  - LCB: tests are the public tests plus the first 12 private tests, graded by the shared
    LCB grader (repro/lcb/grader.py) instead of their runner.

  .venv/bin/python -m repro.ask.humanevalcomm run --benchmarks humaneval humanevalcomm \\
      --out <run>/eval/trajectories.jsonl --model <m> --base-url <url>
  .venv/bin/python -m repro.ask.humanevalcomm summarize <run>/eval/trajectories.jsonl --out <run>/eval/summary.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parent.parent.parent
HEC_DIR = ROOT / "external" / "human-eval-comm"
HEC_COMMIT = "794a91f"
PROTOCOL_VERSION = "humanevalcomm_port_v1"

HEC_FIELDS = ("prompt1a", "prompt1c", "prompt1p", "prompt2ac", "prompt2ap", "prompt2cp", "prompt3acp")
PAPER_FIELDS = HEC_FIELDS[:-1]  # the paper's 762 descriptions; prompt3acp is in the data and code only
REMOVE_PERCENTAGES = (30, 50, 90)
TIME_LIMIT = 3

# ---------------------------------------------------------------- copied from their code

# config.yaml phase1_prompts.prompt1 (the default --phase1_prompt)
PROMPT_PHASE1 = ("You are an expert software developer who writes high quality code. With below information, "
                 "please either generate Python3 code (Respond directly with code only with markdown), or ask "
                 "clarifying questions: \n {problem}")
# generate_response.py, used for the original descriptions
ORIGINAL_PROMPT_START_0 = ("You are an expert software developer who writes high quality code. With below "
                           "information, please generate Python3 code (Respond directly with code only with markdown): \n")
# config.yaml phase2_prompts.prompt1 (the default --phase2_prompt)
PROMPT_EVALUATE = (
    "The original description of a coding problem is modified so that the requirements become inconsistent, "
    "incomplete, or ambiguous. Given the modified description, some clarifying questions were raised to clarify "
    "the description. Given the original and modified problem description, evaluate the quality of the clarifying "
    "questions. Please provide an integer representing the quality of questions (3: Good questions that recover "
    "the modified requirements; 2: Fair questions but they cannot help recover the modified requirements; 1: No "
    "questions).\n  QUALITY=[your int] \n Please also provide answers to the clarifying questions to recover the "
    "modified requirements in the original problem description compared to the modified one. If there is no "
    "clarifying questions at all, return empty answers. \n ANSWERS=```[your answer]```  \n Please strictly follow "
    "the format QUALITY=[the int] and ANSWERS=```[the answer]``` in the response! Surround your answer with "
    "markdown! \n\n ### Questions: {clarifying_questions} \n ### Modified Problem Description: {problem} \n "
    "### Original Description: {missing_information} \n")
PROMPT_2ND_ROUND = "\n Given above conversations, generate Python code directly (Markdown) to solve the coding problem:\n"
EVALUATOR_TEMPERATURE = 1.0  # evaluate_clarifying_questions


def response_2_code(response: str) -> str:
    """First fenced code block (intermedia_analyze / generate_response)."""
    code = re.compile(r'```.*\n([\s\S]+?)\n```', re.M).findall(response)
    return code[0] if code else ''


def response_2_code_if_no_text(response: str) -> str:
    """Code only if the response starts with a code block (generate_response)."""
    match = re.compile(r'^\s*```.*?\n([\s\S]+?)\n```\s*$', re.M).match(response)
    return match.group(1) if match else ''


def parse_evaluator(content: str) -> tuple[str, str]:
    """(answer, question_quality) as strings, '' when missing (evaluate_clarifying_questions)."""
    quality = re.findall(r'QUALITY\s*=?\s*(\d+)', content)
    answers = re.findall(r'ANSWERS\s*=?\s*```(.+?)```', content, flags=re.DOTALL)
    return (answers[0] if answers else ""), (quality[0] if quality else "")


def split_and_remove_chunk(text: str, percentage: int, rng: random.Random) -> str:
    """generate_response.split_and_remove_chunk with an explicit RNG."""
    words = text.split()
    num_words = len(words)
    num_words_to_remove = round(num_words * (percentage / 100.0))
    if num_words_to_remove == 0:
        return text
    start_index = rng.randint(0, num_words - num_words_to_remove)
    end_index = start_index + num_words_to_remove
    return ' '.join(w for i, w in enumerate(words) if i < start_index or i >= end_index)


def solution_evaluation_HumanEval(solution: str, test_cases: list[dict], entry_point: str,
                                  time_limit: int = TIME_LIMIT) -> tuple[list[int], list[str]]:
    """intermedia_analyze.solution_evaluation_HumanEval, in a temporary directory.

    Kept as is, including that tests whose relation uses $input$/$demo$ (all of HumanEval/32
    find_zero) are written but never run, so they count neither as passed nor in case_status.
    """
    passed_case, case_status = [], []
    if 'candidate(' in solution:
        solution = solution.replace('candidate(', entry_point + '(')
    solution = solution.replace('print(', '# print(')
    with tempfile.TemporaryDirectory() as tmp:
        demo, call_demo = Path(tmp) / "demo.py", Path(tmp) / "call_demo.py"
        demo.write_text(solution, encoding='utf-8')

        def call() -> subprocess.CompletedProcess:
            return subprocess.run([sys.executable, call_demo.name], capture_output=True, text=True,
                                  timeout=time_limit, cwd=tmp)

        for i, case in enumerate(test_cases):
            relation = case['relation']
            if relation == '==':
                call_demo.write_text('from demo import %s\nprint(%s(%s))' % (entry_point, entry_point, case['input']))
                try:
                    output = call()
                except subprocess.TimeoutExpired:
                    case_status.append('Timeout')
                    continue
                except Exception:
                    case_status.append('Exception')
                    continue
                case_status.append('execution error: %s' % output.returncode if output.returncode != 0
                                   else output.stdout.strip())
                if case['output'].strip() == output.stdout.strip():
                    passed_case.append(i)
            elif '$input$' in relation or '$demo$' in relation:
                call_demo.write_text('from demo import %s\n%s' % (
                    entry_point, relation.replace('$input$', str(case['input'])).replace('$demo$', 'demo')))
            else:
                call_demo.write_text('from demo import %s\nprint(%s)' % (
                    entry_point, relation.replace('candidate', entry_point)))
                try:
                    output = call()
                except subprocess.TimeoutExpired:
                    case_status.append('Timeout')
                    continue
                except Exception:
                    case_status.append('Exception')
                    continue
                case_status.append('execution error: %s' % output.returncode if output.returncode != 0
                                   else output.stdout.strip())
                if output.stdout.strip() == 'True':
                    passed_case.append(i)
    return passed_case, case_status


def test_pass_rate(passed: int, run: int) -> float:
    """intermedia_analyze: passed / len(case_status), 0 when nothing ran."""
    return passed / run if run else 0.0


# ---------------------------------------------------------------- items

def first_prompt(description: str, original: bool) -> str:
    return ORIGINAL_PROMPT_START_0 + description if original else PROMPT_PHASE1.format(problem=description)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def humaneval_items(benchmark: str, hec_dir: Path = HEC_DIR) -> list[dict]:
    problems = load_jsonl(hec_dir / "Benchmark" / "HumanEvalComm.jsonl")
    fields = ("prompt",) if benchmark == "humaneval" else HEC_FIELDS
    return [{"id": f"{benchmark}:{p['name']}:{f}", "benchmark": benchmark, "problem": p["name"], "category": f,
             "original_mode": f == "prompt", "description": p[f], "original": p["prompt"]}
            for p in problems for f in fields if f in p]


def lcb_description(problem: dict, statement: str | None = None) -> str:
    statement = problem["question_content"] if statement is None else statement
    return f"{statement}\n\n{problem['starter_code']}"


def lcb_items(benchmark: str) -> list[dict]:
    from repro.adapters.lcb_tasks import QWEN25_CODER_32B_RELEASE, select_problems
    pct = int(benchmark.removeprefix("lcb_remove")) if benchmark != "lcb" else 0
    items = []
    for p in select_problems("all", QWEN25_CODER_32B_RELEASE):
        qid = str(p["question_id"])
        statement = p["question_content"]
        if pct:
            statement = split_and_remove_chunk(statement, pct, random.Random(f"{qid}:{pct}"))
        items.append({"id": f"{benchmark}:{qid}", "benchmark": benchmark, "problem": qid,
                      "category": f"remove{pct}" if pct else "original", "difficulty": p["difficulty"],
                      "original_mode": not pct, "description": lcb_description(p, statement),
                      "original": lcb_description(p)})
    return items


def load_items(benchmarks: list[str], hec_dir: Path = HEC_DIR) -> list[dict]:
    items = []
    for b in benchmarks:
        items += humaneval_items(b, hec_dir) if b.startswith("humaneval") else lcb_items(b)
    return items


class Graders:
    """Test runner per benchmark: HumanEval_new.jsonl test_case for HumanEval, the shared
    LCB grader (public + first 12 private tests) for LCB."""

    def __init__(self, benchmarks: list[str], hec_dir: Path = HEC_DIR):
        self.he = {}
        if any(b.startswith("humaneval") for b in benchmarks):
            self.he = {p["name"]: p for p in load_jsonl(hec_dir / "Benchmark" / "HumanEval_new.jsonl")}
        self.lcb = None
        if any(b.startswith("lcb") for b in benchmarks):
            from repro.adapters.lcb_tasks import QWEN25_CODER_32B_RELEASE, LCBTests
            self.lcb = LCBTests.load("all", QWEN25_CODER_32B_RELEASE)

    def grade(self, item: dict, code: str) -> dict:
        if item["benchmark"].startswith("humaneval"):
            p = self.he[item["problem"]]
            passed, status = solution_evaluation_HumanEval(code, p["test_case"], p["entry_point"])
            return {"passed": len(passed), "run": len(status), "total": len(p["test_case"]),
                    "test_pass_rate": test_pass_rate(len(passed), len(status)), "grader": "humanevalcomm_runner"}
        from repro.ask.hint_pilot import grade
        from repro.lcb.grader import GRADER
        case = self.lcb.problems[item["problem"]]
        ok = grade(code, case["public"] + case["private"], case["starter_code"])
        return {"passed": sum(ok), "run": len(ok), "total": len(ok),
                "test_pass_rate": test_pass_rate(sum(ok), len(ok)), "grader": GRADER}


# ---------------------------------------------------------------- run

class Chat:
    """OpenAI-compatible chat endpoint with fixed decoding."""

    def __init__(self, base_url: str, model: str, api_key: str, temperature: float, max_tokens: int,
                 timeout: float = 300):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=2)
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens

    def __call__(self, messages: list[dict], seed: int | None = None) -> dict:
        start = time.time()
        r = self.client.chat.completions.create(model=self.model, messages=messages, temperature=self.temperature,
                                                max_tokens=self.max_tokens, seed=seed, n=1)
        choice = r.choices[0]
        return {"text": choice.message.content or "", "finish_reason": choice.finish_reason,
                "usage": r.usage.model_dump() if r.usage else None, "latency_seconds": round(time.time() - start, 2),
                "decoding": {"temperature": self.temperature, "max_tokens": self.max_tokens, "seed": seed}}


def run_item(item: dict, coder, evaluator, graders: Graders, seed: int = 0) -> dict:
    """description_2_code_multi_rounds + the analysis step's code fallback, for topn = 1."""
    full_prompt = first_prompt(item["description"], item["original_mode"])
    messages = [{"role": "user", "content": full_prompt}]
    first = coder(messages, seed)
    response = first["text"]
    code = response_2_code_if_no_text(response)
    out = {k: item[k] for k in ("id", "benchmark", "problem", "category", "original_mode", "difficulty") if k in item}
    out.update({"protocol": PROTOCOL_VERSION, "hec_commit": HEC_COMMIT, "prompt": full_prompt,
                "response": response, "first_call": {k: v for k, v in first.items() if k != "text"},
                "routed_to_evaluator": code == "", "question_quality": "0", "answer": ""})
    if code == "":
        ev = evaluator([{"role": "user", "content": PROMPT_EVALUATE.format(
            missing_information=item["original"], clarifying_questions=response, problem=item["description"])}],
            seed + 1)
        answer, quality = parse_evaluator(ev["text"])
        second = coder(messages + [{"role": "assistant", "content": response},
                                   {"role": "user", "content": answer + PROMPT_2ND_ROUND}], seed + 2)
        code = response_2_code(second["text"])
        out.update({"evaluator_response": ev["text"], "evaluator_call": {k: v for k, v in ev.items() if k != "text"},
                    "answer": answer, "question_quality": quality, "response_2nd": second["text"],
                    "second_call": {k: v for k, v in second.items() if k != "text"}})
    out["code_round"] = code
    final = code if code else response_2_code(response)
    out["code"] = final
    out["communicated"] = response_2_code(response) == ""
    out.update(graders.grade(item, final))
    out["pass"] = math.isclose(out["test_pass_rate"], 1.0)
    return out


def run(args) -> None:
    items = load_items(args.benchmarks, args.hec_dir)
    if args.limit:
        rng, keep = random.Random(args.seed), set()
        for family in ("humaneval", "lcb"):
            problems = sorted({i["problem"] for i in items if i["benchmark"].startswith(family)})
            keep |= set(rng.sample(problems, min(args.limit, len(problems))))
        items = [i for i in items if i["problem"] in keep]
    graders = Graders(args.benchmarks, args.hec_dir)
    coder = Chat(args.base_url, args.model, args.api_key, args.temperature, args.max_tokens, args.timeout)
    evaluator = Chat(args.evaluator_base_url or args.base_url, args.evaluator_model or args.model, args.api_key,
                     EVALUATOR_TEMPERATURE, args.evaluator_max_tokens, args.timeout)
    done = set()
    if args.out.exists():
        done = {json.loads(l)["id"] for l in args.out.read_text().splitlines() if l.strip()}
    jobs = [i for i in items if i["id"] not in done]
    print(f"{len(items)} items in {args.benchmarks}: {len(jobs)} to run, {len(done)} done", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    lock, failures = Lock(), 0
    with ThreadPoolExecutor(args.workers) as ex, args.out.open("a") as f:
        futures = {ex.submit(run_item, i, coder, evaluator, graders, args.seed): i["id"] for i in jobs}
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                row = fut.result()
            except Exception as error:  # rerun the same command to retry (resumable)
                failures += 1
                print(f"FAILED {futures[fut]}: {type(error).__name__}: {error}", flush=True)
                continue
            row["evaluator_model"] = evaluator.model
            row["coder_model"] = coder.model
            with lock:
                f.write(json.dumps(row) + "\n")
                f.flush()
            print(f"[{n}/{len(jobs)}] {row['id']}: pass={row['pass']} tpr={row['test_pass_rate']:.2f} "
                  f"comm={row['communicated']} routed={row['routed_to_evaluator']} qq={row['question_quality']}",
                  flush=True)
    if failures:
        sys.exit(f"{failures} items failed; rerun the same command to retry them")


# ---------------------------------------------------------------- summarize

def summarize(rows: list[dict], boot: int = 1000, seed: int = 42) -> dict:
    """Their metrics per benchmark and category (measurement_summary_draw_heatmap):
    communication rate = share of round-1 responses with no code block; good question rate =
    share with question quality 3 (over all items); Pass@1 = all tests pass; test pass rate.
    95% CIs: bootstrap over problems. Their t-test (scipy ttest_ind of per-item Pass@1 and
    test pass rate) against the benchmark's original descriptions."""
    import numpy as np
    from scipy.stats import ttest_ind

    def metrics(rs: list[dict]) -> dict:
        n = len(rs)
        routed = [r for r in rs if r["routed_to_evaluator"]]
        return {
            "n": n,
            "communication_rate": round(sum(r["communicated"] for r in rs) / n, 4),
            "good_question_rate": round(sum(r["question_quality"] == "3" for r in rs) / n, 4),
            "pass_at_1": round(sum(r["pass"] for r in rs) / n, 4),
            "test_pass_rate": round(sum(r["test_pass_rate"] for r in rs) / n, 4),
            "routed_to_evaluator": len(routed),
            "routed_but_has_code": sum(not r["communicated"] for r in routed),
            "evaluator_parse_failures": sum(r["question_quality"] == "" or r["answer"] == "" for r in routed),
            "quality_counts": {q: sum(r["question_quality"] == q for r in routed) for q in ("1", "2", "3", "")},
            "pass_at_1_when_communicated": (round(sum(r["pass"] for r in rs if r["communicated"])
                                                  / sum(r["communicated"] for r in rs), 4)
                                            if any(r["communicated"] for r in rs) else None),
            "truncated": sum(any((r.get(c) or {}).get("finish_reason") == "length"
                                 for c in ("first_call", "second_call")) for r in rs),
        }

    rng = np.random.default_rng(seed)

    def ci(rs: list[dict], key) -> list[float]:
        by_p: dict[str, list[float]] = {}
        for r in rs:
            by_p.setdefault(r["problem"], []).append(float(key(r)))
        ps = sorted(by_p)
        sums = np.array([sum(by_p[p]) for p in ps])
        cnts = np.array([len(by_p[p]) for p in ps])
        idx = rng.integers(0, len(ps), size=(boot, len(ps)))
        vals = sums[idx].sum(1) / cnts[idx].sum(1)
        return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]

    def block(rs: list[dict], baseline: list[dict] | None) -> dict:
        m = metrics(rs)
        m["pass_at_1_ci95"] = ci(rs, lambda r: r["pass"])
        m["test_pass_rate_ci95"] = ci(rs, lambda r: r["test_pass_rate"])
        m["communication_rate_ci95"] = ci(rs, lambda r: r["communicated"])
        if baseline:
            for name, key in (("pass_at_1", lambda r: float(r["pass"])), ("test_pass_rate", lambda r: r["test_pass_rate"])):
                t = ttest_ind([key(r) for r in baseline], [key(r) for r in rs])
                m[f"{name}_ttest_vs_original"] = ({"t": round(float(t.statistic), 3), "p": float(t.pvalue)}
                                                  if math.isfinite(t.pvalue) else None)
        return m

    out = {"protocol": PROTOCOL_VERSION, "hec_commit": HEC_COMMIT, "n_rows": len(rows),
           "bootstrap": {"B": boot, "seed": seed, "over": "problems"}, "benchmarks": {}}
    base_for = {"humanevalcomm": "humaneval", **{f"lcb_remove{p}": "lcb" for p in REMOVE_PERCENTAGES}}
    by_b: dict[str, list[dict]] = {}
    for r in rows:
        by_b.setdefault(r["benchmark"], []).append(r)
    for b, rs in sorted(by_b.items()):
        baseline = by_b.get(base_for[b]) if b in base_for else None
        entry = {"all": block(rs, baseline)}
        if b == "humanevalcomm":
            entry["paper_762"] = block([r for r in rs if r["category"] in PAPER_FIELDS], baseline)
            for f in HEC_FIELDS:
                cat = [r for r in rs if r["category"] == f]
                if cat:
                    entry[f] = block(cat, baseline)
        if b.startswith("lcb"):
            for d in ("easy", "medium", "hard"):
                level = [r for r in rs if r.get("difficulty") == d]
                if level:
                    entry[d] = block(level, [r for r in baseline if r.get("difficulty") == d] if baseline else None)
        out["benchmarks"][b] = entry
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    choices = ["humaneval", "humanevalcomm", "lcb"] + [f"lcb_remove{x}" for x in REMOVE_PERCENTAGES]
    s = sub.add_parser("run")
    s.add_argument("--benchmarks", nargs="+", required=True, choices=choices)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--base-url", required=True)
    s.add_argument("--api-key", default="EMPTY")
    s.add_argument("--evaluator-model", default=None, help="default: same as --model")
    s.add_argument("--evaluator-base-url", default=None)
    s.add_argument("--temperature", type=float, default=0.0, help="their open-model runs decode greedily")
    s.add_argument("--max-tokens", type=int, default=512, help="paper: max_new_tokens 512")
    s.add_argument("--evaluator-max-tokens", type=int, default=2000)
    s.add_argument("--limit", type=int, default=0, help="number of problems per benchmark set; 0 = all")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--timeout", type=float, default=300)
    s.add_argument("--workers", type=int, default=8)
    s.add_argument("--hec-dir", type=Path, default=HEC_DIR)
    s = sub.add_parser("summarize")
    s.add_argument("trajectories", type=Path)
    s.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.cmd == "run":
        run(args)
    else:
        summary = summarize(load_jsonl(args.trajectories))
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

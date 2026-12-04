"""Generate LiveCodeBench candidates with a local model and score them.

Uses the paper's loader, prompt, code extraction and syntax critic (verbatim copies
in repro/paper_code/lcb_harness.py) and the shared grader (repro/lcb/grader.py, D5:
the paper's test runner with arguments via file), and writes records in the paper
repo's critic_results.jsonl schema plus a `grader` field. The LLM-judge critic is
not run.

Backends:
  --backend ollama  Ollama native /api/chat (Mac smoke runs).
  --backend vllm    OpenAI-compatible server (vLLM), same chat-completions call as
                    the paper repo's calibration/lcb.py.

--harness lcb_prelude (default) prepends LiveCodeBench's import header to the
extracted code before running public and hidden tests; --harness repo runs the
paper's harness unchanged.

--workers N runs N (problem, candidate) jobs concurrently. Records are appended
as they finish; rerunning the same command skips (problem, candidate) pairs
already in critic_results.jsonl.

--regrade re-scores the saved raw_responses/ of an existing run without calling
the model, writing critic_results.regraded.jsonl (or --regrade-out). Generation
fields (tokens, finish_reason, seed, time) are copied from critic_results.jsonl.

If WANDB_PROJECT is set, generation (not --regrade) logs running counts to
wandb; WANDB_RUN_ID lets several processes share one run.

Usage (from the project root):
  .venv/bin/python -m repro.lcb.generate --n-instances 20 --out repro/experiments/2026-11-16_S2_lcb_smoke_7b
  .venv/bin/python -m repro.lcb.generate --n-instances 20 --out repro/experiments/2026-11-16_S2_lcb_smoke_7b --regrade
  python -m repro.lcb.generate --backend vllm --base-url http://127.0.0.1:8000/v1 \\
      --model Qwen/Qwen2.5-Coder-32B-Instruct --generator-key qwen25_32b \\
      --n-instances 207 --workers 32 --out repro/experiments/YYYY-MM-DD_<name>
"""
from __future__ import annotations

import argparse
import json
import os
import random
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from repro.lcb.grader import GRADER, check_tests
from repro.paper_code.lcb_harness import (
    CACHED_LCB, MAX_PRIVATE_TESTS, build_prompt, critic_L0_syntax, decode_private_tests, extract_code, load_lcb,
)

# cumulative releases the paper's loader has no option for (it knows v1 and all)
LCB_RELEASE_FILES = {"v2": ["test.jsonl", "test2.jsonl"]}


def load_lcb_release(difficulty: str, platform: str, lcb_version: str) -> list[dict]:
    if lcb_version not in LCB_RELEASE_FILES:
        return load_lcb(difficulty, platform, lcb_version)
    ids = {json.loads(line)["question_id"] for f in LCB_RELEASE_FILES[lcb_version]
           for line in open(CACHED_LCB.parent / f)}
    return [p for p in load_lcb(difficulty, platform, "all") if p["question_id"] in ids]

GENERATION_FIELDS = ("gen_seconds", "prompt_tokens", "completion_tokens", "finish_reason", "request_seed")

# `import_string` from LiveCodeBench lcb_runner/evaluation/testing_util.py @ 28fef95.
LCB_PRELUDE = "from string import *\nfrom re import *\nfrom datetime import *\nfrom collections import *\nfrom heapq import *\nfrom bisect import *\nfrom copy import *\nfrom math import *\nfrom random import *\nfrom statistics import *\nfrom itertools import *\nfrom functools import *\nfrom operator import *\nfrom io import *\nfrom sys import *\nfrom json import *\nfrom builtins import *\nfrom typing import *\nimport string\nimport re\nimport datetime\nimport collections\nimport heapq\nimport bisect\nimport copy\nimport math\nimport random\nimport statistics\nimport itertools\nimport functools\nimport operator\nimport io\nimport sys\nimport json\nsys.setrecursionlimit(50000)\n"


def select_problems(difficulty: str, lcb_version: str, n_instances: int, seed: int,
                    released_after: str | None = None) -> list[dict]:
    problems = load_lcb_release(difficulty, "leetcode", lcb_version)
    if released_after:
        problems = [p for p in problems if p["contest_date"][:10] > released_after]
    random.seed(seed)
    random.shuffle(problems)
    return problems[:n_instances]


def generate_ollama(args, prompt: str, seed: int) -> tuple[str, dict]:
    del seed  # S1/S2 were run unseeded
    resp = requests.post(f"{args.host}/api/chat", json={
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": args.temperature, "num_predict": args.max_tokens, "num_ctx": args.num_ctx},
    }, timeout=600)
    resp.raise_for_status()
    body = resp.json()
    return body["message"]["content"], {
        "prompt_tokens": body.get("prompt_eval_count"),
        "completion_tokens": body.get("eval_count"),
    }


_client = None


def request_seed(base_seed: int, inst_id: str, pid: int) -> int:
    return (base_seed * 1_000_003 + zlib.crc32(f"{inst_id}:{pid}".encode())) % 2**31


def generate_vllm(args, prompt: str, seed: int) -> tuple[str, dict]:
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI(api_key="EMPTY", base_url=args.base_url, timeout=1800)
    resp = _client.chat.completions.create(
        model=args.model,
        messages=[{"role": "user", "content": prompt}],
        temperature=args.temperature, max_tokens=args.max_tokens, seed=seed,
    )
    return resp.choices[0].message.content or "", {
        "prompt_tokens": resp.usage.prompt_tokens,
        "completion_tokens": resp.usage.completion_tokens,
        "finish_reason": resp.choices[0].finish_reason,
        "request_seed": seed,
    }


def score(text: str, inst: dict, harness: str) -> dict:
    """Critic and verifier outcomes for one raw model response."""
    code = extract_code(text)
    run_code = (LCB_PRELUDE + code) if (code and harness == "lcb_prelude") else code
    starter = inst.get("starter_code", "") or ""
    public_tests = json.loads(inst.get("public_test_cases") or "[]")
    private_tests = decode_private_tests(inst.get("private_test_cases", "") or "")
    l2_pass, l2_total = check_tests(run_code, public_tests, starter_code=starter)
    y_pass, y_total = check_tests(run_code, private_tests[:MAX_PRIVATE_TESTS], starter_code=starter)
    return {
        "Y": 1 if (y_pass == y_total and y_total > 0) else 0,
        "L0_syntax": critic_L0_syntax(code),
        "L2_public_tests": (l2_pass == l2_total) and l2_total > 0,
        "L3_llm_review": None,
        "diff_chars": len(code),
        "y_pass_rate": y_pass / max(y_total, 1),
        "l2_pass_rate": l2_pass / max(l2_total, 1),
        "harness": harness,
        "grader": GRADER,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--backend", default="ollama", choices=["ollama", "vllm"])
    p.add_argument("--model", default="qwen2.5-coder:7b-instruct")
    p.add_argument("--generator-key", default="qwen25_7b_ollama")
    p.add_argument("--n-instances", type=int, default=5)
    p.add_argument("--n-patches", type=int, default=3)
    p.add_argument("--difficulty", default="medium")
    p.add_argument("--lcb-version", default="all", choices=["v1", "v2", "all"])
    p.add_argument("--released-after", default=None, help="keep problems with contest date after YYYY-MM-DD")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=4000)
    p.add_argument("--num-ctx", type=int, default=16384, help="ollama only")
    p.add_argument("--host", default="http://localhost:11434", help="ollama only")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="vllm only")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--harness", default="lcb_prelude", choices=["lcb_prelude", "repo"])
    p.add_argument("--regrade", action="store_true")
    p.add_argument("--regrade-out", default="critic_results.regraded.jsonl", help="file name for --regrade output")
    args = p.parse_args()

    problems = select_problems(args.difficulty, args.lcb_version, args.n_instances, args.seed, args.released_after)
    gen_dir = args.out / args.generator_key
    raw_dir = gen_dir / "raw_responses"
    raw_dir.mkdir(parents=True, exist_ok=True)
    results_path = gen_dir / (args.regrade_out if args.regrade else "critic_results.jsonl")
    generate_fn = generate_vllm if args.backend == "vllm" else generate_ollama

    original: dict[tuple[str, int], dict] = {}
    if args.regrade and (gen_dir / "critic_results.jsonl").exists():
        for line in open(gen_dir / "critic_results.jsonl"):
            if line.strip():
                r = json.loads(line)
                original[(str(r["instance_id"]), int(r["patch_id"]))] = r
    done: set[tuple[str, int]] = set()
    if results_path.exists() and not args.regrade:
        for line in open(results_path):
            if line.strip():
                r = json.loads(line)
                done.add((str(r["instance_id"]), int(r["patch_id"])))
    jobs = [(inst, pid) for inst in problems for pid in range(args.n_patches)
            if (str(inst["question_id"]), pid) not in done]
    print(f"{len(problems)} problems, {len(jobs)} candidates to do ({len(done)} already done)", flush=True)

    def run_one(inst: dict, pid: int) -> dict:
        inst_id = inst["question_id"]
        raw_path = raw_dir / f"{inst_id}_p{pid}.txt"
        extra = {}
        if args.regrade:
            text = raw_path.read_text()
            orig = original.get((str(inst_id), pid), {})
            extra = {k: orig[k] for k in GENERATION_FIELDS if k in orig}
        else:
            t0 = time.perf_counter()
            text, usage = generate_fn(args, build_prompt(inst), request_seed(args.seed, inst_id, pid))
            raw_path.write_text(text)
            extra = {"gen_seconds": round(time.perf_counter() - t0, 2), **usage}
        return {"generator": args.generator_key, "instance_id": inst_id, "patch_id": pid,
                **score(text, inst, args.harness), **extra}

    wb = None
    if os.environ.get("WANDB_PROJECT") and not args.regrade:
        import wandb
        wb = wandb.init(resume="allow", job_type="generate",
                        config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    counts = {"Y": 0, "L0_syntax": 0, "L2_public_tests": 0, "truncated": 0, "failed": 0}

    lock = threading.Lock()
    n_done = 0
    with open(results_path, "w" if args.regrade else "a") as out_fp, \
            ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, inst, pid): (inst["question_id"], pid) for inst, pid in jobs}
        for fut in as_completed(futures):
            inst_id, pid = futures[fut]
            try:
                rec = fut.result()
            except Exception as e:
                print(f"{inst_id} p{pid}: FAILED {type(e).__name__}: {e}", flush=True)
                counts["failed"] += 1
                if wb:
                    wb.log({"failed_requests": counts["failed"]})
                continue
            with lock:
                out_fp.write(json.dumps(rec) + "\n")
                out_fp.flush()
                n_done += 1
            print(f"[{n_done}/{len(jobs)}] {inst_id} p{pid}: Y={rec['Y']} syn={rec['L0_syntax']} "
                  f"pub={rec['L2_public_tests']}", flush=True)
            if wb:
                for f in ("Y", "L0_syntax", "L2_public_tests"):
                    counts[f] += bool(rec[f])
                counts["truncated"] += rec.get("finish_reason") == "length"
                wb.log({"candidates_done": len(done) + n_done, "candidates_total": len(done) + len(jobs),
                        "frac_Y": counts["Y"] / n_done, "frac_syntax_pass": counts["L0_syntax"] / n_done,
                        "frac_public_pass": counts["L2_public_tests"] / n_done,
                        "frac_truncated": counts["truncated"] / n_done, "failed_requests": counts["failed"],
                        "gen_seconds": rec.get("gen_seconds"), "completion_tokens": rec.get("completion_tokens")})
    if wb:
        wb.finish()


if __name__ == "__main__":
    main()

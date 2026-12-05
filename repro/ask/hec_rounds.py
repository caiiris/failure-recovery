"""Q10: later rounds for Q9's failed attempts on HumanEvalComm, so that multi-step policies
(repair, ask, repair again) can be replayed on recorded outputs.

Q9 (repro/experiments/2026-12-04_Q9_hec_ask_train_t07_32b) recorded, for each first attempt F
that failed its visible tests, one call per condition: N1 = repair(F), Q1 = repair(F, realistic
answer to the agent's questions about F), C1 = repair(F, whole description). This continues the
same episodes with the same model, decoding, prompts and grader. Every node repairs its parent's
code with that code's own visible-test result; a branch stops at a visible pass. Her runner
allows one ask per episode and keeps the hint for every later repair, and so does this.

All one-ask paths with up to 3 repair calls (Q9's nodes in brackets):

  none          [N1] -> N2 -> N3
  ask first     [Q1] -> Q2 -> Q3                (hint asked about F)        realistic user
                [C1] -> C2 -> C3                (whole description)          ceiling
  ask after 1   N1 -> ask about N1 -> NQ2 -> NQ3                             realistic user
                N1 -> NC2 -> NC3                                             ceiling
  ask after 2   N2 -> ask about N2 -> NNQ3                                   realistic user
                N2 -> NNC3                                                   ceiling

Seeds: Q9's row seed s. Repairs at depth k share the seed s + 10 + k across branches (common
random numbers, as Q9 shared s + 1 across its conditions). Questions and answers use
realistic_hint's own offsets (+3, +4) from s + 40 (asking about N1) and s + 60 (about N2).

  .venv/bin/python -m repro.ask.hec_rounds verify --q9 <Q9>/eval/trajectories.jsonl --tasks-dir <tasks> --out <json>
  .venv/bin/python -m repro.ask.hec_rounds run --q9 ... --tasks-dir ... --out <run>/eval/rounds.jsonl --model <m> --base-url <url>
"""
from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from repro.adapters.agent import LocalQwenAgent
from repro.adapters.realistic_user import ASK_MAX_TOKENS, call_record, realistic_hint
from repro.adapters.run import DECODING_BY_BENCHMARK, load_task_files
from repro.adapters.sandboxes import AssertSubprocessSandbox
from repro.ask.hec_pilot import grade
from repro.ask.humanevalcomm import EVALUATOR_TEMPERATURE

from benchmark import load_hidden_tests  # noqa: E402

PILOT_VERSION = "hec_rounds_v1"
Q9_NODES = {"N1": "none", "Q1": "ask_q", "C1": "ask"}
# node -> (parent, hint source); hint source: "" none, "Q:<node>" realistic answer about <node>'s code,
# "C" whole description, "=" the parent's hint
TREE = {
    "N2": ("N1", ""), "N3": ("N2", ""),
    "Q2": ("Q1", "="), "Q3": ("Q2", "="),
    "C2": ("C1", "="), "C3": ("C2", "="),
    "NQ2": ("N1", "Q:N1"), "NQ3": ("NQ2", "="),
    "NC2": ("N1", "C"), "NC3": ("NC2", "="),
    "NNQ3": ("N2", "Q:N2"),
    "NNC3": ("N2", "C"),
}
ASK_SEED_BASE = {"N1": 40, "N2": 60}
REPAIR_SEED = 10


def depth(node: str) -> int:
    return int(node[-1])


def q9_rows(path: Path) -> list[dict]:
    rows = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if r.get("status") == "ok" and r["repairs"]:
            rows[(r["task_id"], r["sample"])] = r
    return [rows[k] for k in sorted(rows)]


def node_record(code: str, g: dict, parent_code: str, call: dict | None, **extra) -> dict:
    return {"code": code, "correct": g["correct"], "visible_passed": g["visible_passed"],
            "same_code": code == parent_code, "call": call_record(call) if call else None, **extra}


def run_tree(row: dict, task: dict, hidden: str, agent, user, sandbox) -> dict:
    """The continuation tree for one Q9 row. Returns node -> record, plus Q9's nodes regraded."""
    s = row["seed"]
    graded = {}

    def g(code):
        if code not in graded:
            graded[code] = grade(task, code, hidden, sandbox)
        return graded[code]

    # Q9's round-1 nodes, with the hint each was repaired with; their recorded labels are kept,
    # and a regrade is stored so a grader difference shows up in the data.
    q9_hints = {"N1": "", "Q1": q9_hint(row), "C1": task["human_hint"]}
    nodes, hints, regrade = {}, {}, {}
    for node, cond in Q9_NODES.items():
        rec = row["repairs"][cond]
        r = g(rec["code"])
        regrade[node] = {"correct": r["correct"], "visible_passed": r["visible_passed"],
                         "matches_q9": r["correct"] == rec["correct"] and r["visible_passed"] == rec["visible_passed"]}
        nodes[node] = {"code": rec["code"], "correct": rec["correct"], "visible_passed": rec["visible_passed"]}
        hints[node] = q9_hints[node]
    new = {}
    for node in sorted(TREE, key=lambda n: (depth(n), n)):
        parent, source = TREE[node]
        if parent not in nodes or nodes[parent]["visible_passed"]:
            continue
        pcode = nodes[parent]["code"]
        extra = {}
        if source == "=":
            hint = hints[parent]
        elif source == "C":
            hint = task["human_hint"]
        elif source.startswith("Q:"):
            about = source[2:]
            hint, extra = realistic_hint(task, nodes[about]["code"], g(nodes[about]["code"])["visible_result"].get("feedback", ""),
                                         agent, user, s + ASK_SEED_BASE[about])
            extra["asked_about"] = about
        else:
            hint = ""
        feedback = {"visible_test_result": g(pcode)["visible_result"], "simulated_human_hint": hint}
        out = agent.repair_solution(task, pcode, feedback, seed=s + REPAIR_SEED + depth(node))
        new[node] = nodes[node] = node_record(out["code"], g(out["code"]), pcode, out, parent=parent,
                                              hint_source=source, **extra)
        hints[node] = hint
    return {"nodes": new, "q9_regrade": regrade}


def q9_hint(row: dict) -> str:
    """Q9's realistic hint for Q1, rebuilt from its recorded questions and parsed answers."""
    from repro.ask.hint_pilot import CLARIFY_HINT
    rec = row["repairs"]["ask_q"]
    questions = rec["ask_call"]["raw_response"].strip()
    return CLARIFY_HINT.format(questions=questions, answers=rec["user"]["answers"])


def load(args):
    _, tasks, split, _, _, hidden_path = load_task_files(args.tasks_dir)
    hidden = load_hidden_tests(hidden_path)
    by_id = {t["task_id"]: t for t in tasks}
    rows = q9_rows(args.q9)
    if args.limit:
        keep = set(sorted({r["problem_id"] for r in rows})[:args.limit])
        rows = [r for r in rows if r["problem_id"] in keep]
    return rows, by_id, hidden, split


def verify(args) -> None:
    """Regrade Q9's first attempts and round-1 nodes; the continuation needs the same grader."""
    rows, by_id, hidden, _ = load(args)
    sandbox = AssertSubprocessSandbox()
    jobs = [(r, key, code, rec) for r in rows for key, code, rec in
            [("first", r["first"]["code"], r["first"])] + [(c, r["repairs"][c]["code"], r["repairs"][c]) for c in r["repairs"]]]

    def one(job):
        r, key, code, rec = job
        g = grade(by_id[r["task_id"]], code, hidden[r["task_id"]], sandbox)
        return key, (g["correct"] == rec["correct"], g["visible_passed"] == rec["visible_passed"]), r["task_id"]

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(one, jobs))
    out = {"rows": len(rows), "graded": len(results), "by_node": {}, "mismatches": []}
    for key, (c_ok, v_ok), task_id in results:
        d = out["by_node"].setdefault(key, {"n": 0, "correct_mismatch": 0, "visible_mismatch": 0})
        d["n"] += 1
        d["correct_mismatch"] += not c_ok
        d["visible_mismatch"] += not v_ok
        if not (c_ok and v_ok):
            out["mismatches"].append({"task_id": task_id, "node": key})
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("rows", "graded", "by_node")}, indent=1))
    print("mismatches:", len(out["mismatches"]))


def run(args) -> None:
    rows, by_id, hidden, split = load(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            if r.get("status") == "ok":
                done.add((r["task_id"], r["sample"]))
    temperature, max_tokens = DECODING_BY_BENCHMARK[split["benchmark"]]
    agent = LocalQwenAgent(args.base_url, args.model, args.api_key, temperature=temperature,
                           max_tokens=max_tokens, timeout=args.timeout)
    user = LocalQwenAgent(args.base_url, args.model, args.api_key, temperature=EVALUATOR_TEMPERATURE,
                          max_tokens=ASK_MAX_TOKENS, timeout=args.timeout)
    sandbox = AssertSubprocessSandbox()
    jobs = [r for r in rows if (r["task_id"], r["sample"]) not in done]
    print(f"{len(rows)} failed Q9 attempts; {len(jobs)} to run", flush=True)
    lock = threading.Lock()

    def one(r):
        base = {"pilot": PILOT_VERSION, "task_id": r["task_id"], "problem_id": r["problem_id"],
                "category": r["category"], "sample": r["sample"], "seed": r["seed"]}
        try:
            res = run_tree(r, by_id[r["task_id"]], hidden[r["task_id"]], agent, user, sandbox)
            row = {**base, **res, "status": "ok", "decoding": {"temperature": temperature, "max_tokens": max_tokens}}
        except Exception as error:
            row = {**base, "status": "error", "error": f"{type(error).__name__}: {error}"[:500]}
        with lock, out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        return row["status"]

    with ThreadPoolExecutor(args.workers) as pool:
        statuses = [f.result() for f in as_completed([pool.submit(one, r) for r in jobs])]
    print(f"ok {statuses.count('ok')}, errors {statuses.count('error')}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("verify", "run"):
        p = sub.add_parser(name)
        p.add_argument("--q9", type=Path, required=True)
        p.add_argument("--tasks-dir", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--limit", type=int, default=0, help="first N problems")
        p.add_argument("--workers", type=int, default=16)
        if name == "run":
            p.add_argument("--model", required=True)
            p.add_argument("--base-url", required=True)
            p.add_argument("--api-key", default="local")
            p.add_argument("--timeout", type=float, default=300)
    args = ap.parse_args()
    verify(args) if args.cmd == "verify" else run(args)


if __name__ == "__main__":
    main()

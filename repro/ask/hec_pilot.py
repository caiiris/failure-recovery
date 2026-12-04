"""Q8: does asking help where information is missing? HumanEvalComm train split, Tara's agent.

Design and decision rule: repro/ask/HEC_SPEC.md (pre-registered before the run).

Task files: `repro.adapters.run prepare --dataset humanevalcomm`. Only train-split tasks are
used; eval tasks are kept for the controllers (E6). For each task (a problem's original or
damaged description) and sample s:

  first    Tara's generate prompt, her decoding (T=0.2, 1024 tokens), then her visible
           tests and the offline grade (visible AND hidden EvalPlus tests).
  repairs  only if the visible tests fail (the controller cannot see other failures),
           from the same code with the same seed:
             none   her repair prompt, simulated_human_hint = ""
             ask    her repair prompt, simulated_human_hint = the task's human_hint
                    (the useful draw; human_reliability is a separate parameter)
             fresh  a new first attempt (another seed): the resampling baseline
           Feedback is exactly what run_real passes: {"visible_test_result", "simulated_human_hint"}.

Summary: cluster bootstrap over problems (all variants of a problem resampled together).
Each problem is "within reach" if its original-description first attempts are correct in at
least half the samples. Repair success by (original vs damaged description) x reach x
condition; ask - none, ask - fresh and the difference in differences (damaged minus the
original placebo), against the A4 bar c_a / 20 = 6.5 points.

  .venv/bin/python -m repro.ask.hec_pilot run --tasks-dir repro/data/humanevalcomm_tasks \\
      --out <run>/eval/trajectories.jsonl --model <m> --base-url <url> [--limit N] [--samples 3]
  .venv/bin/python -m repro.ask.hec_pilot summarize <run>/eval/trajectories.jsonl --out <run>/eval/summary.json
"""
from __future__ import annotations

import argparse
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from repro.adapters.agent import LocalQwenAgent
from repro.adapters.humanevalcomm_tasks import category, problem_id
from repro.adapters.run import DECODING, load_task_files
from repro.adapters.sandboxes import AssertSubprocessSandbox
from repro.ask.hint_pilot import request_seed

from benchmark import grade_available_tests, load_hidden_tests  # noqa: E402

PILOT_VERSION = "hec_pilot_v1"
CONDITIONS = ("none", "ask", "fresh")
ASK_BAR = 6.5  # points: c_a / 20 with Tara's c_a = 1.3 and a +10 / -10 outcome (A4)
REACH = 0.5


def call_record(call: dict) -> dict:
    return {k: call.get(k) for k in ("raw_response", "usage", "finish_reason", "latency_seconds")}


def grade(task: dict, code: str, hidden: str, sandbox) -> dict:
    g = grade_available_tests(task, code, hidden, sandbox)
    return {"correct": g["passed"], "visible_passed": g["visible_result"]["passed"],
            "visible_result": g["visible_result"]}


def run_one(task: dict, hidden: str, sample: int, agent, sandbox, base_seed: int) -> dict:
    seed = request_seed(base_seed, task["task_id"], sample)
    first = agent.generate_solution(task, seed=seed)
    g = grade(task, first["code"], hidden, sandbox)
    row = {"pilot": PILOT_VERSION, "task_id": task["task_id"], "problem_id": problem_id(task["task_id"]),
           "category": category(task["task_id"]), "sample": sample, "seed": seed,
           "first": {"code": first["code"], "correct": g["correct"], "visible_passed": g["visible_passed"],
                     "call": call_record(first)},
           "repairs": {}}
    if g["visible_passed"]:
        return row
    for cond in CONDITIONS:
        if cond == "fresh":
            out = agent.generate_solution(task, seed=seed + 2)
        else:
            feedback = {"visible_test_result": g["visible_result"],
                        "simulated_human_hint": task["human_hint"] if cond == "ask" else ""}
            out = agent.repair_solution(task, first["code"], feedback, seed=seed + 1)
        r = grade(task, out["code"], hidden, sandbox)
        row["repairs"][cond] = {"code": out["code"], "correct": r["correct"], "visible_passed": r["visible_passed"],
                                "same_code": out["code"] == first["code"], "call": call_record(out)}
    return row


def run(args) -> None:
    _, tasks, _, _, _, hidden_path = load_task_files(args.tasks_dir)
    hidden = load_hidden_tests(hidden_path)
    tasks = [t for t in tasks if t["split"] == "train" and category(t["task_id"]) in args.categories]
    if args.limit:
        keep = set(sorted({problem_id(t["task_id"]) for t in tasks})[:args.limit])
        tasks = [t for t in tasks if problem_id(t["task_id"]) in keep]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            if r.get("status") == "ok":
                done.add((r["task_id"], r["sample"]))
    temperature, max_tokens = DECODING["assert"]
    agent = LocalQwenAgent(args.base_url, args.model, args.api_key, temperature=temperature,
                           max_tokens=max_tokens, timeout=args.timeout)
    sandbox = AssertSubprocessSandbox()
    jobs = [(t, s) for t in tasks for s in range(args.samples) if (t["task_id"], s) not in done]
    print(f"{len(tasks)} train tasks x {args.samples} samples; {len(jobs)} to run", flush=True)
    lock = threading.Lock()

    def one(job):
        t, s = job
        try:
            row = {**run_one(t, hidden[t["task_id"]], s, agent, sandbox, args.seed), "status": "ok"}
        except Exception as error:
            row = {"pilot": PILOT_VERSION, "task_id": t["task_id"], "sample": s, "status": "error",
                   "error": f"{type(error).__name__}: {error}"[:500]}
        with lock, out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        return row["status"]

    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(one, j) for j in jobs]
        statuses = [f.result() for f in as_completed(futures)]
    print(f"ok {statuses.count('ok')}, errors {statuses.count('error')}", flush=True)


def load_rows(path: Path) -> list[dict]:
    rows = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if r.get("status") == "ok":
            rows[(r["task_id"], r["sample"])] = r
    return list(rows.values())


def reach_by_problem(rows: list[dict]) -> dict:
    orig = {}
    for r in rows:
        if r["category"] == "original":
            orig.setdefault(r["problem_id"], []).append(r["first"]["correct"])
    return {p: ("within" if sum(v) / len(v) >= REACH else "beyond") for p, v in orig.items()}


def cluster_boot(rows: list[dict], stat, boot: int, seed: int) -> dict:
    """Point estimate and 95% percentile CI of stat(rows), resampling problems."""
    by = {}
    for r in rows:
        by.setdefault(r["problem_id"], []).append(r)
    groups = list(by.values())
    point = stat(rows)
    if point is None:
        return {"est": None, "lo": None, "hi": None, "n_attempts": len(rows), "n_problems": len(groups)}
    rng, vals = random.Random(seed), []
    for _ in range(boot):
        v = stat([r for g in rng.choices(groups, k=len(groups)) for r in g])
        if v is not None:
            vals.append(v)
    vals.sort()
    pct = lambda q: vals[min(len(vals) - 1, int(q * len(vals)))]
    return {"est": point, "lo": pct(0.025), "hi": pct(0.975), "n_attempts": len(rows), "n_problems": len(groups)}


def rate(cond):
    return lambda rs: 100 * sum(r["repairs"][cond]["correct"] for r in rs) / len(rs) if rs else None


def diff(a, b):
    return lambda rs: rate(a)(rs) - rate(b)(rs) if rs else None


def did(rs):
    dmg = [r for r in rs if r["category"] != "original"]
    org = [r for r in rs if r["category"] == "original"]
    if not dmg or not org:
        return None
    return diff("ask", "none")(dmg) - diff("ask", "none")(org)


def summarize(rows: list[dict], boot: int = 1000, seed: int = 42) -> dict:
    reach = reach_by_problem(rows)
    for r in rows:
        r["reach"] = reach.get(r["problem_id"], "unknown")
        r["described"] = "original" if r["category"] == "original" else "damaged"
    out = {"pilot": PILOT_VERSION, "n_rows": len(rows), "n_problems": len({r["problem_id"] for r in rows}),
           "ask_bar_points": ASK_BAR, "reach_rule": f"original first attempts correct in >= {REACH:.0%} of samples",
           "problems_within_reach": sum(v == "within" for v in reach.values()),
           "problems_beyond_reach": sum(v == "beyond" for v in reach.values())}
    out["first_attempt_correct_pct"] = {
        cat: cluster_boot([r for r in rows if r["category"] == cat],
                          lambda rs: 100 * sum(r["first"]["correct"] for r in rs) / len(rs) if rs else None, boot, seed)
        for cat in sorted({r["category"] for r in rows})}
    failed = [r for r in rows if r["repairs"]]
    cells = {}
    for described in ("original", "damaged"):
        for rch in ("all", "within", "beyond"):
            rs = [r for r in failed if r["described"] == described and rch in ("all", r["reach"])]
            cells[f"{described}/{rch}"] = {
                **{f"{c}_pct": cluster_boot(rs, rate(c), boot, seed) for c in CONDITIONS},
                "ask_minus_none": cluster_boot(rs, diff("ask", "none"), boot, seed),
                "ask_minus_fresh": cluster_boot(rs, diff("ask", "fresh"), boot, seed),
                "none_same_code_pct": 100 * sum(r["repairs"]["none"]["same_code"] for r in rs) / len(rs) if rs else None}
    out["repair_success_on_failed_attempts"] = cells
    out["ask_effect_beyond_placebo"] = {
        rch: cluster_boot([r for r in failed if rch in ("all", r["reach"])], did, boot, seed)
        for rch in ("all", "within", "beyond")}
    dmg = cells["damaged/all"]["ask_minus_none"]
    out["decision"] = {
        "rule": "ask pays on damaged descriptions iff the CI of ask - none lies above the bar",
        "ask_minus_none_damaged": dmg,
        "verdict": None if dmg["est"] is None else
        ("above bar" if dmg["lo"] > ASK_BAR else "below bar" if dmg["hi"] < ASK_BAR else "inconclusive")}
    out["tara_parameters_train"] = {
        "repair_success": cells["damaged/all"]["none_pct"], "helpful_repair": cells["damaged/all"]["ask_pct"],
        "note": "rates in percent on failed damaged-description attempts; helpful_repair assumes the useful hint draw"}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--tasks-dir", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--base-url", required=True)
    r.add_argument("--api-key", default="local")
    r.add_argument("--samples", type=int, default=3)
    r.add_argument("--categories", nargs="+", default=["original", "1a", "1c", "1p", "2ac", "2ap", "2cp", "3acp"])
    r.add_argument("--limit", type=int, default=0, help="first N train problems (all their variants)")
    r.add_argument("--workers", type=int, default=16)
    r.add_argument("--timeout", type=float, default=300)
    r.add_argument("--seed", type=int, default=42)
    s = sub.add_parser("summarize")
    s.add_argument("trajectories", type=Path)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    if args.cmd == "run":
        run(args)
    else:
        summary = summarize(load_rows(args.trajectories), boot=args.boot)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({k: summary[k] for k in ("n_rows", "n_problems", "problems_within_reach",
                                                  "problems_beyond_reach", "decision")}, indent=2))


if __name__ == "__main__":
    main()

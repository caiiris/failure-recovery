"""Q8: does asking help where information is missing? HumanEvalComm train split, Tara's agent.

Design and decision rule: repro/ask/HEC_SPEC.md (pre-registered before the run).

Task files: `repro.adapters.run prepare --dataset humanevalcomm`. Only train-split tasks are
used; eval tasks are kept for the controllers (E6). For each task (a problem's original or
damaged description) and sample s:

  first    Tara's generate prompt, decoding as for LCB and the Q pilots (T=0.7, 4000 tokens;
           v1 used T=0.2, 1024), then her visible
           tests and the offline grade (visible AND hidden EvalPlus tests).
  repairs  only if the visible tests fail (the controller cannot see other failures),
           from the same code with the same seed:
             none   her repair prompt, simulated_human_hint = ""
             ask    her repair prompt, simulated_human_hint = the task's human_hint
                    (the useful draw; human_reliability is a separate parameter)
             fresh  a new first attempt (another seed): the resampling baseline
             ask_q  realistic user: the agent writes clarifying questions (the LCB pilots'
                    forced-ask prompt, ASK_PROMPT), the simulated user (same model, T=1.0)
                    answers only those from the original description with HumanEvalComm's
                    evaluator prompt, and the questions and answers are the hint (v2)
           Feedback is exactly what run_real passes: {"visible_test_result", "simulated_human_hint"}.

Summary: cluster bootstrap over problems (all variants of a problem resampled together).
Each problem is "within reach" if its original-description first attempts are correct in at
least half the samples. Repair success by (original vs damaged description) x reach x
condition; ask - none, ask_q - none, ask - fresh and the difference in differences (damaged
minus the original placebo), against the A4 bar c_a / 20 = 6.5 points. `ask` is the ceiling
(the whole description, unasked); `ask_q` is the estimate E6 uses.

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
from repro.adapters.humanevalcomm_tasks import category, original_description, problem_id
from repro.adapters.run import DECODING_BY_BENCHMARK, load_task_files
from repro.adapters.sandboxes import AssertSubprocessSandbox
from repro.ask.hint_pilot import ASK_PROMPT, CLARIFY_HINT, parse_user, request_seed
from repro.ask.humanevalcomm import EVALUATOR_TEMPERATURE, PROMPT_EVALUATE

from benchmark import grade_available_tests, load_hidden_tests  # noqa: E402

PILOT_VERSION = "hec_pilot_v2"
CONDITIONS = ("none", "ask", "fresh", "ask_q")
ASK_MAX_TOKENS = 1024
ASK_BAR = 6.5  # points: c_a / 20 with Tara's c_a = 1.3 and a +10 / -10 outcome (A4)
REACH = 0.5


def call_record(call: dict) -> dict:
    return {k: call.get(k) for k in ("raw_response", "usage", "finish_reason", "latency_seconds")}


def grade(task: dict, code: str, hidden: str, sandbox) -> dict:
    g = grade_available_tests(task, code, hidden, sandbox)
    return {"correct": g["passed"], "visible_passed": g["visible_result"]["passed"],
            "visible_result": g["visible_result"]}


def realistic_hint(task: dict, code: str, feedback: str, agent, user, seed: int) -> tuple[str, dict]:
    """Agent asks; the user answers only those questions from the original description."""
    ask = agent.complete([{"role": "user", "content": ASK_PROMPT.format(
        problem=task["prompt"], code=code, feedback=feedback)}], seed=seed + 3, max_tokens=ASK_MAX_TOKENS)
    questions = ask["raw_response"].strip()
    reply = user.complete([{"role": "user", "content": PROMPT_EVALUATE.format(
        clarifying_questions=questions, problem=task["prompt"],
        missing_information=original_description(task["human_hint"]))}], seed=seed + 4)
    parsed = parse_user(reply["raw_response"])
    hint = CLARIFY_HINT.format(questions=questions, answers=parsed["answers"])
    return hint, {"ask_call": call_record(ask), "user_call": call_record(reply), "user": parsed,
                  "answer_chars": len(parsed["answers"])}


def run_one(task: dict, hidden: str, sample: int, agent, sandbox, base_seed: int, user=None,
            conditions=CONDITIONS) -> dict:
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
    for cond in conditions:
        extra = {}
        if cond == "fresh":
            out = agent.generate_solution(task, seed=seed + 2)
        else:
            hint = {"none": "", "ask": task["human_hint"]}.get(cond)
            if cond == "ask_q":
                hint, extra = realistic_hint(task, first["code"], g["visible_result"].get("feedback", ""),
                                             agent, user, seed)
            feedback = {"visible_test_result": g["visible_result"], "simulated_human_hint": hint}
            out = agent.repair_solution(task, first["code"], feedback, seed=seed + 1)
        r = grade(task, out["code"], hidden, sandbox)
        row["repairs"][cond] = {"code": out["code"], "correct": r["correct"], "visible_passed": r["visible_passed"],
                                "same_code": out["code"] == first["code"], "call": call_record(out), **extra}
    return row


def run(args) -> None:
    _, tasks, split, _, _, hidden_path = load_task_files(args.tasks_dir)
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
    temperature, max_tokens = DECODING_BY_BENCHMARK[split["benchmark"]]
    temperature = temperature if args.temperature is None else args.temperature
    max_tokens = max_tokens if args.max_tokens is None else args.max_tokens
    agent = LocalQwenAgent(args.base_url, args.model, args.api_key, temperature=temperature,
                           max_tokens=max_tokens, timeout=args.timeout)
    user = LocalQwenAgent(args.base_url, args.model, args.api_key, temperature=EVALUATOR_TEMPERATURE,
                          max_tokens=ASK_MAX_TOKENS, timeout=args.timeout)
    sandbox = AssertSubprocessSandbox()
    jobs = [(t, s) for t in tasks for s in range(args.samples) if (t["task_id"], s) not in done]
    print(f"{len(tasks)} train tasks x {args.samples} samples; {len(jobs)} to run", flush=True)
    lock = threading.Lock()

    def one(job):
        t, s = job
        try:
            row = {**run_one(t, hidden[t["task_id"]], s, agent, sandbox, args.seed, user, args.conditions), "status": "ok",
                   "decoding": {"temperature": temperature, "max_tokens": max_tokens}}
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


def did(cond):
    def stat(rs):
        dmg = [r for r in rs if r["category"] != "original"]
        org = [r for r in rs if r["category"] == "original"]
        if not dmg or not org:
            return None
        return diff(cond, "none")(dmg) - diff(cond, "none")(org)
    return stat


def verdict(c: dict) -> str | None:
    if c["est"] is None:
        return None
    return "above bar" if c["lo"] > ASK_BAR else "below bar" if c["hi"] < ASK_BAR else "inconclusive"


def summarize(rows: list[dict], boot: int = 1000, seed: int = 42) -> dict:
    reach = reach_by_problem(rows)
    for r in rows:
        r["reach"] = reach.get(r["problem_id"], "unknown")
        r["described"] = "original" if r["category"] == "original" else "damaged"
    failed = [r for r in rows if r["repairs"]]
    conds = [c for c in CONDITIONS if failed and all(c in r["repairs"] for r in failed)]
    asks = [c for c in ("ask", "ask_q") if c in conds]
    out = {"pilot": sorted({r.get("pilot") for r in rows} - {None}), "summary_version": PILOT_VERSION,
           "decoding": sorted({json.dumps(r.get("decoding")) for r in rows}), "conditions": conds,
           "n_rows": len(rows), "n_problems": len({r["problem_id"] for r in rows}),
           "ask_bar_points": ASK_BAR, "reach_rule": f"original first attempts correct in >= {REACH:.0%} of samples",
           "problems_within_reach": sum(v == "within" for v in reach.values()),
           "problems_beyond_reach": sum(v == "beyond" for v in reach.values())}
    out["first_attempt_correct_pct"] = {
        cat: cluster_boot([r for r in rows if r["category"] == cat],
                          lambda rs: 100 * sum(r["first"]["correct"] for r in rs) / len(rs) if rs else None, boot, seed)
        for cat in sorted({r["category"] for r in rows})}
    cells = {}
    for described in ("original", "damaged"):
        for rch in ("all", "within", "beyond"):
            rs = [r for r in failed if r["described"] == described and rch in ("all", r["reach"])]
            cells[f"{described}/{rch}"] = {
                **{f"{c}_pct": cluster_boot(rs, rate(c), boot, seed) for c in conds},
                **{f"{a}_minus_none": cluster_boot(rs, diff(a, "none"), boot, seed) for a in asks},
                **({f"{a}_minus_fresh": cluster_boot(rs, diff(a, "fresh"), boot, seed) for a in asks}
                   if "fresh" in conds else {}),
                "none_same_code_pct": 100 * sum(r["repairs"]["none"]["same_code"] for r in rs) / len(rs) if rs else None}
    out["repair_success_on_failed_attempts"] = cells
    out["ask_effect_beyond_placebo"] = {
        a: {rch: cluster_boot([r for r in failed if rch in ("all", r["reach"])], did(a), boot, seed)
            for rch in ("all", "within", "beyond")} for a in asks}
    out["decision"] = {
        "rule": "an ask condition pays on damaged descriptions iff the CI of (it - none) lies above the bar; "
                "ask_q (realistic user) is the estimate for E6, ask (whole description) the ceiling",
        **{a: {"minus_none_damaged": cells["damaged/all"][f"{a}_minus_none"],
               "verdict": verdict(cells["damaged/all"][f"{a}_minus_none"])} for a in asks}}
    if "ask_q" in conds:
        user = [r["repairs"]["ask_q"] for r in failed]
        out["realistic_user"] = {
            "parse_ok_pct": 100 * sum(u["user"]["parse_ok"] for u in user) / len(user),
            "answer_has_code_pct": 100 * sum(u["user"]["answer_has_code"] for u in user) / len(user),
            "median_answer_chars": sorted(u["answer_chars"] for u in user)[len(user) // 2]}
    helpful = "ask_q" if "ask_q" in conds else asks[0] if asks else None
    out["tara_parameters_train"] = {
        "repair_success": cells["damaged/all"].get("none_pct"),
        "helpful_repair": cells["damaged/all"].get(f"{helpful}_pct"), "helpful_repair_from": helpful,
        "note": "rates in percent on failed damaged-description attempts. helpful_repair is P(fixed | asked), "
                "already averaged over good and bad answers when taken from ask_q: use it with human_reliability = 1, "
                "since Priors computes r * helpful_repair + (1 - r) * misleading_repair"}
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
    r.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    r.add_argument("--temperature", type=float, default=None, help="default 0.7 (as LCB and Q2-Q7)")
    r.add_argument("--max-tokens", type=int, default=None, help="default 4000")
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
        print(json.dumps({k: summary[k] for k in ("n_rows", "n_problems", "conditions", "problems_within_reach",
                                                  "problems_beyond_reach", "decision")}, indent=2))


if __name__ == "__main__":
    main()

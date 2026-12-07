"""Can agreement between independent first attempts detect wrong code that passes the visible tests?

In R5 no E1 action recovers a wrong first attempt that passes the visible tests, because the
agent's only observation (the visible tests) says "pass". This asks what a second observation
would be worth and whether a cheap one exists: run a task's three first attempts (same prompt,
different seeds, from the R5 tape) on the same inputs and see whether they return the same values.

Two stages, CPU only, no model calls:

  run      executes every first attempt on (a) the hidden-test inputs and (b) small mutations
           of the visible-test inputs, and stores a short hash of each return value.
           Model-written code runs in a plain subprocess with a time limit, like the
           harness runner (repro/adapters/sandboxes.py); no further isolation.
  analyze  detector rates and what a detector is worth in paper units.

Input sets:
  hidden   the grader's own inputs, which the agent never sees. A reference for what agreement
           between these attempts shows with good inputs (not a strict bound: other inputs
           could still separate two attempts that fail the same hidden tests).
  mutated  inputs the agent could build itself from the visible tests (no expected values needed).

Detectors, for a first attempt that passes the visible tests ("flag" = do not trust it):
  vis   a sibling attempt fails the visible tests
  mut   a sibling fails the visible tests or returns a different value on a mutated input
  hid   a sibling returns a different value on a hidden input
each with one sibling (averaged over the two) and with both siblings (flag if either differs).

Value: an episode that tests, sees a pass and submits gets +50 or -50. If a flag makes the agent
give up instead (-G), a true flag gains 50 - G and a false flag loses 50 + G.

Usage:
  .venv/bin/python -m repro.analysis.sibling_agreement run --tape <tape> --tasks-dir <dir> --out <outputs.json.gz>
  .venv/bin/python -m repro.analysis.sibling_agreement analyze --outputs <outputs.json.gz> --episodes <episodes.jsonl.gz> --out <file>.json
"""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import inspect
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MUTANTS_PER_TEST = 10
CALL_LIMIT_S = {"hidden": 5.0, "mutated": 2.0}
BUDGET_S = 30.0          # per attempt and input set; later inputs are skipped
PROCESS_LIMIT_S = 90.0
GIVE_UP = (0.0, 25.0, 50.0)
REWARD = 50.0            # correct submit +50, wrong submit -50
COST_FRESH, COST_TEST = 4.5, 2.0   # E1 action costs (R5 episodes)
SKIP, TIMEOUT, ERROR = "SKIP", "TIMEOUT", "EXC"


# ---------------------------------------------------------------- comparing return values

def canon(v) -> str:
    """Text form of a return value. Floats to 6 significant digits; 1 and 1.0 are the same."""
    if v is None or isinstance(v, bool):
        return repr(v)
    if isinstance(v, int):
        return repr(v)
    if isinstance(v, float):
        return "%.6g" % v
    if isinstance(v, str):
        return "s" + repr(v)
    if isinstance(v, (list, tuple)):
        return type(v).__name__[0] + "[" + ",".join(canon(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ",".join(sorted(canon(k) + ":" + canon(x) for k, x in v.items())) + "}"
    if isinstance(v, (set, frozenset)):
        return "S{" + ",".join(sorted(canon(x) for x in v)) + "}"
    return type(v).__name__ + ":" + re.sub(r" at 0x[0-9a-f]+", "", repr(v))


def short_hash(v) -> str:
    return hashlib.sha1(canon(v).encode()).hexdigest()[:10]


# ---------------------------------------------------------------- the subprocess

WORKER = '''
import hashlib, json, os, re, signal, sys, time
job = json.load(open(sys.argv[1]))
sys.stdout = open(os.devnull, "w")
sys.stdin = open(os.devnull)
SKIP, TIMEOUT, ERROR = "SKIP", "TIMEOUT", "EXC"

%(canon)s

%(short_hash)s

class _Limit(BaseException):
    pass

def _alarm(*_):
    raise _Limit()

signal.signal(signal.SIGALRM, _alarm)
_start = [time.monotonic()]

def call(fn, args, limit, keep=False):
    """(hash of the return value or a marker, the value if keep)."""
    if time.monotonic() - _start[0] > job["budget"]:
        return SKIP, None
    value = None
    signal.setitimer(signal.ITIMER_REAL, limit)
    try:
        value = fn(*args)
        if job["json_roundtrip"]:
            value = json.loads(json.dumps(value))
        res = short_hash(value)
    except _Limit:
        res = TIMEOUT
    except BaseException:
        res = ERROR
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    return res, (value if keep else None)

out = {"fatal": None, "hidden": [], "hidden_ok": [], "mutated": []}
ns = {"__name__": "__candidate__"}
try:
    signal.setitimer(signal.ITIMER_REAL, 10)
    exec(job["code"], ns)
    signal.setitimer(signal.ITIMER_REAL, 0)
    if job["method"]:
        target = lambda *a: getattr(ns["Solution"](), job["method"])(*a)
    else:
        target = ns[job["entry_point"]]
except BaseException as error:
    signal.setitimer(signal.ITIMER_REAL, 0)
    out["fatal"] = type(error).__name__
    target = None

if target is not None:
    if job.get("hidden_check"):
        # EvalPlus check(): assertion(candidate(*inp), exp, atol) for each input. Record every
        # return value and whether the original assertion accepts it, without stopping.
        text, last = job["hidden_check"].rstrip().rsplit("\\n", 1)
        tns = {}
        exec(text, tns)
        original = tns["assertion"]

        class Result:
            pass

        def wrapped(*args):
            r = Result()
            r.res, r.value = call(target, args, job["limit_hidden"], keep=True)
            return r

        def assertion(r, expected, atol):
            ok = False
            if r.res not in (SKIP, TIMEOUT, ERROR):
                try:
                    original(r.value, expected, atol)
                    ok = True
                except BaseException:
                    ok = False
            out["hidden"].append(r.res)
            out["hidden_ok"].append(ok)

        tns["assertion"] = assertion
        try:
            tns["check"](wrapped)
        except BaseException as error:
            out["fatal"] = "check:" + type(error).__name__
    for args in job.get("hidden_args", []):
        out["hidden"].append(call(target, json.loads(args), job["limit_hidden"])[0])
    _start[0] = time.monotonic()
    for args in job["mutated_args"]:
        try:
            parsed = json.loads(args) if job["json_args"] else eval(args, {})
        except BaseException:
            out["mutated"].append(ERROR)
            continue
        out["mutated"].append(call(target, parsed, job["limit_mutated"])[0])

json.dump(out, open(sys.argv[2], "w"))
''' % {"canon": inspect.getsource(canon), "short_hash": inspect.getsource(short_hash)}


def run_job(job: dict) -> dict:
    """Run one attempt on its inputs in a subprocess."""
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "worker.py").write_text(WORKER)
        (Path(tmp) / "job.json").write_text(json.dumps(job))
        try:
            subprocess.run([sys.executable, "worker.py", "job.json", "out.json"], cwd=tmp,
                           capture_output=True, timeout=PROCESS_LIMIT_S, stdin=subprocess.DEVNULL)
            return json.loads((Path(tmp) / "out.json").read_text())
        except (subprocess.TimeoutExpired, OSError, ValueError):
            return {"fatal": "process", "hidden": [], "hidden_ok": [], "mutated": []}


# ---------------------------------------------------------------- mutated inputs

def mutate(v, rng: random.Random):
    """One small change that keeps the type and, mostly, the size of the value."""
    if isinstance(v, bool):
        return not v
    if isinstance(v, int):
        return v + rng.choice([-3, -2, -1, 1, 2, 3])
    if isinstance(v, float):
        return rng.choice([v + 0.5, v - 0.5, v * 1.5, float(round(v))])
    if isinstance(v, str):
        if not v:
            return v
        i = rng.randrange(len(v))
        how = rng.choice(["drop", "double", "swap", "copy", "reverse"] if len(v) > 1 else ["double"])
        if how == "drop":
            return v[:i] + v[i + 1:]
        if how == "double":
            return v[:i] + v[i] + v[i:]
        if how == "swap":
            i = min(i, len(v) - 2)
            return v[:i] + v[i + 1] + v[i] + v[i + 2:]
        if how == "copy":
            return v[:i] + v[rng.randrange(len(v))] + v[i + 1:]
        return v[::-1]
    if isinstance(v, (list, tuple)):
        if not v:
            return v
        items = list(v)
        i = rng.randrange(len(items))
        how = rng.choice(["drop", "double", "swap", "reverse", "inner", "inner"] if len(items) > 1
                         else ["double", "inner"])
        if how == "drop":
            del items[i]
        elif how == "double":
            items.insert(i, items[i])
        elif how == "swap":
            j = rng.randrange(len(items))
            items[i], items[j] = items[j], items[i]
        elif how == "reverse":
            items.reverse()
        else:
            items[i] = mutate(items[i], rng)
        return type(v)(items) if isinstance(v, tuple) else items
    if isinstance(v, dict):
        if not v:
            return v
        k = rng.choice(sorted(v, key=repr))
        return {**v, k: mutate(v[k], rng)}
    return v


def mutants(arg_lists: list[list], seed: str, per_test: int = MUTANTS_PER_TEST) -> list[list]:
    """Up to `per_test` distinct mutated argument lists for each visible input."""
    rng = random.Random(seed)
    seen = {repr(a) for a in arg_lists}
    out = []
    for args in arg_lists:
        if not args:
            continue
        made = 0
        for _ in range(per_test * 6):
            if made == per_test:
                break
            new = list(args)
            i = rng.randrange(len(new))
            new[i] = mutate(new[i], rng)
            if repr(new) not in seen:
                seen.add(repr(new))
                out.append(new)
                made += 1
    return out


def visible_args_assert(visible_tests: list[str]) -> list[list]:
    """Argument lists of `assert (_got := f(...)) == ...` lines whose arguments are literals."""
    out = []
    for line in visible_tests:
        try:
            calls = [n for n in ast.walk(ast.parse(line)) if isinstance(n, ast.NamedExpr)]
            call = calls[0].value
            if call.keywords:
                continue
            out.append([ast.literal_eval(a) for a in call.args])
        except (SyntaxError, ValueError, IndexError, AttributeError):
            continue
    return out


# ---------------------------------------------------------------- run stage

def slug(task_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", task_id)


def first_attempts(tape: Path, task_id: str) -> dict[int, dict]:
    """repeat -> {code, sha, visible_passed, hidden_passed} for the task's first attempts."""
    out = {}
    folder = tape / "calls" / slug(task_id)
    for rep in sorted(folder.glob("r*")):
        for path in rep.glob("*.json"):
            e = json.loads(path.read_text())
            if e["kind"] == "generate" and e["nth"] == 0 and not e["context"]:
                code = e["call"]["code"] or ""
                sha = hashlib.sha256(code.encode()).hexdigest()
                grade = json.loads((tape / "grades" / slug(task_id) / f"{sha}.json").read_text())
                out[e["repeat"]] = {"code": code, "sha": sha, "visible_passed": grade["visible_passed"],
                                    "hidden_passed": grade["hidden_passed"]}
    return out


def run(args):
    from repro.adapters import run as adapter
    from repro.adapters.lcb_tasks import method_name
    from repro.lcb.generate import LCB_PRELUDE
    from repro.paper_code.lcb_harness import _parse_lcb_test_input, _parse_lcb_test_output

    kind, tasks, split, tests, public, hidden_path = adapter.load_task_files(args.tasks_dir)
    folds = json.loads((args.tasks_dir / "folds.json").read_text())
    hidden = {}
    for line in open(hidden_path):
        row = json.loads(line)
        hidden[row["task_id"]] = row["hidden_tests"]
    if args.limit:
        tasks = tasks[:args.limit]

    jobs, records = [], []
    for task in tasks:
        tid = task["task_id"]
        attempts = first_attempts(args.tape, tid)
        if not attempts:
            continue
        base = {"budget": BUDGET_S, "limit_hidden": CALL_LIMIT_S["hidden"], "limit_mutated": CALL_LIMIT_S["mutated"]}
        expected = None
        if kind == "lcb":
            case = tests.problems[tid]
            vis = [_parse_lcb_test_input(t["input"]) for t in case["public"]]
            mut = mutants(vis, tid)
            expected = [short_hash(_parse_lcb_test_output(t["output"])) for t in case["private"]]
            base.update(method=method_name(case["starter_code"]), entry_point=None, json_roundtrip=True, json_args=True,
                        hidden_args=[json.dumps(_parse_lcb_test_input(t["input"])) for t in case["private"]],
                        mutated_args=[json.dumps(a) for a in mut])
            prefix = LCB_PRELUDE
        else:
            mut = mutants(visible_args_assert(task["visible_tests"]), tid)
            base.update(method=None, entry_point=task["entry_point"], json_roundtrip=False, json_args=False,
                        hidden_check=hidden[tid], mutated_args=[repr(a) for a in mut])
            prefix = ""
        record = {"task_id": tid, "problem_id": folds["problem_of_task"][tid], "n_mutated": len(mut),
                  "expected": expected, "attempts": []}
        by_sha = {}
        for repeat in sorted(attempts):
            a = attempts[repeat]
            record["attempts"].append({"repeat": repeat, "sha": a["sha"], "visible_passed": a["visible_passed"],
                                       "hidden_passed": a["hidden_passed"]})
            if a["sha"] not in by_sha:
                by_sha[a["sha"]] = len(jobs)
                jobs.append({**base, "code": prefix + a["code"]})
        record["job_of_sha"] = by_sha
        records.append(record)

    print(f"{len(records)} tasks, {len(jobs)} distinct first attempts to run", flush=True)
    done = [0]

    def work(job):
        result = run_job(job)
        done[0] += 1
        if done[0] % 200 == 0:
            print(f"  {done[0]}/{len(jobs)}", flush=True)
        return result

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(work, jobs))

    for record in records:
        by_sha = record.pop("job_of_sha")
        expected = record.pop("expected")
        for a in record["attempts"]:
            r = results[by_sha[a["sha"]]]
            a["fatal"], a["hidden"], a["mutated"] = r["fatal"], r["hidden"], r["mutated"]
            a["hidden_ok"] = ([h == e for h, e in zip(r["hidden"], expected)] if expected is not None
                              else r["hidden_ok"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt") as f:
        json.dump({"benchmark": split.get("benchmark"), "kind": kind, "mutants_per_test": MUTANTS_PER_TEST,
                   "call_limit_s": CALL_LIMIT_S, "budget_s": BUDGET_S, "tasks": records}, f)
    print("wrote", args.out)


# ---------------------------------------------------------------- analyze stage

def differ(a: list[str], b: list[str]) -> bool | None:
    """Do two attempts return different values on any input both ran? None if nothing to compare."""
    pairs = [(x, y) for x, y in zip(a, b) if SKIP not in (x, y)]
    if not pairs:
        return None
    return any(x != y for x, y in pairs)


def attempt_rows(tasks: list[dict]) -> list[dict]:
    """One row per first attempt that passes the visible tests, with what each sibling shows."""
    rows = []
    for t in tasks:
        atts = t["attempts"]
        if len(atts) < 2:
            continue
        for a in atts:
            if not a["visible_passed"]:
                continue
            sib = []
            for b in atts:
                if b is a:
                    continue
                vis = not b["visible_passed"]
                same_code = b["sha"] == a["sha"]
                mut = False if same_code else bool(differ(a["mutated"], b["mutated"]))
                hid = False if same_code else bool(differ(a["hidden"], b["hidden"]))
                sib.append({"vis": vis, "mut": vis or mut, "hid": hid, "same_code": same_code,
                            "wrong_pass": b["visible_passed"] and not b["hidden_passed"]})
            rows.append({"task_id": t["task_id"], "problem_id": t["problem_id"], "repeat": a["repeat"],
                         "wrong": not a["hidden_passed"], "sib": sib})
    return rows


DETECTORS = [(sig, n) for sig in ("vis", "mut", "hid") for n in (1, 2)]


def flag(row: dict, sig: str, n: int) -> float:
    """Chance the detector flags this attempt (one sibling: mean over the siblings)."""
    hits = [s[sig] for s in row["sib"]]
    return float(any(hits)) if n == 2 else sum(hits) / len(hits)


def rates(rows: list[dict], sig: str, n: int) -> dict:
    wrong = [flag(r, sig, n) for r in rows if r["wrong"]]
    right = [flag(r, sig, n) for r in rows if not r["wrong"]]
    tp, fp = sum(wrong), sum(right)
    return {"tpr": tp / len(wrong) if wrong else float("nan"),
            "fpr": fp / len(right) if right else float("nan"),
            "p_wrong_if_flag": tp / (tp + fp) if tp + fp else float("nan"),
            "p_wrong_if_clear": ((len(wrong) - tp) / (len(wrong) - tp + len(right) - fp)
                                 if len(wrong) - tp + len(right) - fp else float("nan"))}


def structure(rows: list[dict], distinct_code: bool = False) -> dict:
    """How alike are the siblings of a wrong attempt that passes the visible tests?
    distinct_code: leave out siblings whose code is identical to the attempt's."""
    wrong = [r for r in rows if r["wrong"]]
    pairs = [s for r in wrong for s in r["sib"] if not (distinct_code and s["same_code"])]
    wp = [s for s in pairs if s["wrong_pass"]]
    return {
        "n_pairs": len(pairs),
        "sibling_also_wrong_pass": len(wp) / len(pairs) if pairs else float("nan"),
        "sibling_same_code": sum(s["same_code"] for s in pairs) / len(pairs) if pairs else float("nan"),
        # of sibling pairs that are both wrong and both pass: same values on every hidden input
        "wrong_pass_pair_same_hidden_outputs": (sum(not s["hid"] for s in wp) / len(wp)) if wp else float("nan"),
        "wrong_pass_pair_same_mutated_outputs": (sum(not s["mut"] for s in wp) / len(wp)) if wp else float("nan"),
    }


def by_variant(rows: list[dict]) -> dict:
    """HumanEvalComm only: the unchanged task ("#original") against the modified descriptions."""
    out = {}
    for name in ("original", "modified"):
        sel = [r for r in rows if "#" in r["task_id"] and (r["task_id"].endswith("#original")) == (name == "original")]
        if sel:
            wrong = [r for r in sel if r["wrong"]]
            out[name] = {"n_passing": len(sel), "n_wrong": len(wrong), "p_wrong": len(wrong) / len(sel),
                         "structure": structure(sel), "hid_2_tpr": rates(sel, "hid", 2)["tpr"]}
    return out


def value(rows: list[dict], episodes: dict, sig: str, n: int, g: float) -> dict:
    """Mean change in utility per episode if a flag turns `test, pass, submit` into give up.
    `episodes`: (task, repeat) -> 1 for every episode of the base policy (the denominator)."""
    gain = 0.0
    for r in rows:
        f = 1.0 if sig == "oracle" and r["wrong"] else 0.0 if sig == "oracle" else flag(r, sig, n)
        gain += f * ((REWARD - g) if r["wrong"] else -(REWARD + g))
    n_ep = len(episodes)
    p_pass = len(rows) / n_ep
    cost = 0.0 if sig == "oracle" else n * (COST_FRESH + COST_TEST)
    gross = gain / n_ep
    return {"gross": gross, "p_pass": p_pass, "cost_per_use": cost, "net": gross - p_pass * cost,
            "break_even_cost": gross / p_pass if p_pass else float("nan")}


def pick_accuracy(tasks: list[dict]) -> dict:
    """Among tasks where some attempt passes: correctness of a random passing attempt, and of a
    random attempt from the largest group of passing attempts that agree on the mutated inputs."""
    by_problem = defaultdict(list)
    for t in tasks:
        ok = [a for a in t["attempts"] if a["visible_passed"]]
        if not ok:
            continue
        groups: list[list] = []
        for a in ok:
            for grp in groups:
                if a["sha"] == grp[0]["sha"] or not differ(a["mutated"], grp[0]["mutated"]):
                    grp.append(a)
                    break
            else:
                groups.append([a])
        top = max(len(grp) for grp in groups)
        best = [a for grp in groups if len(grp) == top for a in grp]
        by_problem[t["problem_id"]].append((sum(a["hidden_passed"] for a in ok) / len(ok),
                                            sum(a["hidden_passed"] for a in best) / len(best),
                                            float(len(groups) > 1)))
    return by_problem


def bootstrap(problems: list[str], stat, n_boot: int, seed: int = 0) -> list[float]:
    """95% percentile interval of stat(list of problems) resampling problems."""
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        v = stat([rng.choice(problems) for _ in problems])
        if v == v:
            vals.append(v)
    vals.sort()
    if not vals:
        return [float("nan"), float("nan")]
    return [vals[int(0.025 * len(vals))], vals[min(len(vals) - 1, int(0.975 * len(vals)))]]


def sanity(tasks: list[dict]) -> dict:
    """Does this runner reproduce the tape's hidden-test grades?"""
    c = Counter()
    for t in tasks:
        for a in t["attempts"]:
            c["attempts"] += 1
            ran = a["hidden_ok"] and SKIP not in a["hidden"]
            if not ran:
                c["no_hidden_outputs"] += 1
                continue
            c["compared"] += 1
            c["same_grade"] += (all(a["hidden_ok"]) == bool(a["hidden_passed"]))
        good = [a for a in t["attempts"] if a["hidden_passed"]]
        for i, a in enumerate(good):
            for b in good[i + 1:]:
                d = differ(a["hidden"], b["hidden"])
                if d is not None:
                    c["correct_pairs"] += 1
                    c["correct_pairs_differ_hidden"] += d
    return dict(c)


def analyze(args):
    data = json.load(gzip.open(args.outputs, "rt"))
    tasks = data["tasks"]
    rows = attempt_rows(tasks)
    base = {}
    for line in gzip.open(args.episodes, "rt"):
        e = json.loads(line)
        if e["policy"] == "test_only" and e["give_up_penalty"] == 0.0:
            base[(e["task_id"], e["repeat"])] = 1
    by_problem = defaultdict(list)
    for r in rows:
        by_problem[r["problem_id"]].append(r)
    ep_by_problem = defaultdict(dict)
    problem_of = {t["task_id"]: t["problem_id"] for t in tasks}
    for key in base:
        ep_by_problem[problem_of[key[0]]][key] = 1
    problems = sorted(ep_by_problem)

    def pooled(ids):
        return [r for i in ids for r in by_problem.get(i, [])]

    def pooled_eps(ids):
        # resampled problems count once per draw
        return {(k, j): 1 for j, i in enumerate(ids) for k in ep_by_problem[i]}

    out = {"benchmark": data["benchmark"], "n_problems": len(problems), "n_tasks": len(tasks),
           "n_episodes": len(base), "n_passing_attempts": len(rows),
           "n_wrong_passing": sum(r["wrong"] for r in rows), "sanity": sanity(tasks),
           "structure": structure(rows), "structure_distinct_code": structure(rows, distinct_code=True),
           "by_variant": by_variant(rows), "detectors": {}, "value": {}}
    for sig, n in DETECTORS:
        name = f"{sig}_{n}"
        point = rates(rows, sig, n)
        out["detectors"][name] = {
            k: {"value": v, "ci": bootstrap(problems, lambda ids, k=k: rates(pooled(ids), sig, n)[k], args.n_boot)}
            for k, v in point.items()}
    for g in GIVE_UP:
        out["value"][str(g)] = {}
        for sig, n in [("oracle", 0)] + DETECTORS:
            name = "oracle" if sig == "oracle" else f"{sig}_{n}"
            point = value(rows, base, sig, n, g)
            for k in ("gross", "net"):
                point[k + "_ci"] = bootstrap(
                    problems, lambda ids, k=k: value(pooled(ids), pooled_eps(ids), sig, n, g)[k], args.n_boot)
            out["value"][str(g)][name] = point
    picks = pick_accuracy(tasks)
    ids = sorted(picks)

    def pick_stat(sel, k):
        vals = [x[k] for i in sel for x in picks[i]]
        return sum(vals) / len(vals)

    out["pick"] = {
        "n_tasks": sum(len(v) for v in picks.values()),
        "random_passing": pick_stat(ids, 0), "largest_group": pick_stat(ids, 1),
        "tasks_with_disagreement": pick_stat(ids, 2),
        "difference_ci": bootstrap(ids, lambda sel: pick_stat(sel, 1) - pick_stat(sel, 0), args.n_boot)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(report(out))


def report(out: dict) -> str:
    f = lambda x: f"{x['value']:.3f} [{x['ci'][0]:.3f}, {x['ci'][1]:.3f}]"
    lines = [f"{out['benchmark']}: {out['n_problems']} problems, {out['n_tasks']} tasks, {out['n_episodes']} episodes",
             f"first attempts that pass the visible tests: {out['n_passing_attempts']}, wrong: {out['n_wrong_passing']}",
             f"sanity: {out['sanity']}", f"structure: " + ", ".join(f"{k}={v:.3f}" for k, v in out["structure"].items()),
             f"structure, distinct code only: " + ", ".join(f"{k}={v:.3f}" for k, v in out["structure_distinct_code"].items()),
             *[f"{name}: passing {v['n_passing']}, wrong {v['n_wrong']} ({v['p_wrong']:.3f}), sibling also wrong and passing "
               f"{v['structure']['sibling_also_wrong_pass']:.3f}, hid_2 TPR {v['hid_2_tpr']:.3f}"
               for name, v in out["by_variant"].items()],
             "", "detector   TPR                    FPR                    P(wrong|flag)          P(wrong|clear)"]
    for name, d in out["detectors"].items():
        lines.append(f"{name:<10} " + "  ".join(f"{f(d[k]):<21}" for k in ("tpr", "fpr", "p_wrong_if_flag", "p_wrong_if_clear")))
    for g, table in out["value"].items():
        lines += ["", f"G = {g}: change in utility per episode if a flag means give up",
                  "detector   gross (signal free)      net of sibling cost      break-even cost per use"]
        for name, v in table.items():
            lines.append(f"{name:<10} {v['gross']:6.2f} [{v['gross_ci'][0]:6.2f}, {v['gross_ci'][1]:6.2f}]"
                         f"  {v['net']:6.2f} [{v['net_ci'][0]:6.2f}, {v['net_ci'][1]:6.2f}]  {v['break_even_cost']:6.2f}")
    p = out["pick"]
    lines += ["", f"pick among passing attempts ({p['n_tasks']} tasks): random {p['random_passing']:.3f}, "
                  f"largest agreeing group {p['largest_group']:.3f}, difference CI "
                  f"[{p['difference_ci'][0]:.3f}, {p['difference_ci'][1]:.3f}]; "
                  f"tasks where passing attempts disagree: {p['tasks_with_disagreement']:.3f}"]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    r = sub.add_parser("run")
    r.add_argument("--tape", type=Path, required=True)
    r.add_argument("--tasks-dir", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    r.add_argument("--limit", type=int, default=0)
    a = sub.add_parser("analyze")
    a.add_argument("--outputs", type=Path, required=True)
    a.add_argument("--episodes", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    run(args) if args.stage == "run" else analyze(args)


if __name__ == "__main__":
    main()

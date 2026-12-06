"""Budget estimate for E1 (redefined 12-05) from measured runs; no model calls.

cost = requests x GPU-container seconds per request x dollars per container second, plus startup.
Every input is measured on a finished run except the ones marked as design assumptions in
SCENARIOS (LCB first-attempt failure share, rollback probes, workers):

- dollars per container second: Q13's bill ($12.42) over its four containers' logged time;
- seconds per request: each dataset's own runs, from the vLLM logs (`vllm_usage.py`);
- live requests: Q13's episodes (first attempts per task and repeat, recovery calls per episode
  by policy, split by whether the first visible test failed), validated against Q13's logged
  request count;
- collection requests: Q9 + Q10 per failed first attempt (whole-description branches dropped
  on LCB, where no such hint exists).

    .venv/bin/python -m repro.analysis.e1_cost --out repro/experiments/2026-12-05_A17_e1_cost_estimate/eval
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from repro.analysis.vllm_usage import parse

EXP = Path("repro/experiments")
Q9 = EXP / "2026-12-04_Q9_hec_ask_train_t07_32b"
Q10 = EXP / "2026-12-04_Q10_hec_rounds_32b"
Q13 = EXP / "2026-12-05_Q13_e6_hec_eval_rounds_32b"
Q13_DOLLARS = 12.42
HEC_TASKS, HEC_TRAIN_TASKS = 899, 680
LCB_PROBLEMS, SAMPLES = 444, 3
E1_POLICIES = ("fixed_retry", "fixed_escalation", "always_ask", "one_step_voi", "pomdp", "pomdp_rounds")
FIXED = ("fixed_retry", "fixed_escalation", "always_ask")
REPEATS, G_VALUES = 3, 3
CONTAINERS = {"hec": 2 * G_VALUES, "lcb": 2 * G_VALUES}

HEC_SPR_RUNS = [Q13 / f"logs/vllm_cost_{c}.log" for c in ("0.5", "1.3", "3", "5")] + [
    EXP / "2026-12-04_Q12_e6_hec_eval_32b/logs/vllm.log",
    EXP / "2026-12-04_Q12_e6_hec_eval_32b/logs/vllm_cost5_rerun.log",
]
LCB_SPR_RUNS = {
    "low": EXP / "2026-12-03_Q6_repair_seen_32b/logs/vllm.log",
    "mid": EXP / "2026-12-02_R3_recovery_lcb_post_smoke_32b/logs/vllm.log",
    "high": EXP / "2026-12-02_Q2_hint_pilot_32b/logs/vllm.log",
}
SCENARIOS = {
    "low": {"lcb_fail": 0.30, "rollback_probes": 0.0, "lcb_collect_per_fail": "no_whole_description"},
    "mid": {"lcb_fail": 0.45, "rollback_probes": 1.0, "lcb_collect_per_fail": "no_whole_description"},
    "high": {"lcb_fail": 0.60, "rollback_probes": 1.0, "lcb_collect_per_fail": "full_tree"},
}


def jsonl(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f]


def recovery_calls(events: list[dict]) -> int:
    return sum(e["action"] in ("debug", "repair", "resample") for e in events) + 2 * sum(e["action"] == "ask" for e in events)


def price() -> dict:
    logs = [parse(Q13 / f"logs/vllm_cost_{c}.log") for c in ("0.5", "1.3", "3", "5")]
    seconds = sum(r["startup_seconds"] + r["serving_seconds"] for r in logs)
    return {"dollars_per_container_hour": Q13_DOLLARS / seconds * 3600, "container_seconds": seconds,
            "startup_seconds": sum(r["startup_seconds"] for r in logs) / len(logs)}


def live_model() -> dict:
    rows = jsonl(Q13 / "eval/episodes.jsonl.gz")
    first = {(r["human_cost"], r["task_id"], r["repeat"]) for r in rows}
    by = defaultdict(lambda: {"fail": [], "pass": []})
    for r in rows:
        failed = bool(r["events"]) and r["events"][0]["action"] == "test" and r["events"][0].get("passed") is False
        by[r["policy"]]["fail" if failed else "pass"].append(recovery_calls(r["events"]))
    logged = sum(parse(Q13 / f"logs/vllm_cost_{c}.log")["requests"] for c in ("0.5", "1.3", "3", "5"))
    predicted = len(first) + sum(recovery_calls(r["events"]) for r in rows)
    fail_share = sum(len(v["fail"]) for v in by.values()) / len(rows)
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0
    return {
        "per_policy": {p: {"given_fail": mean(v["fail"]), "given_pass": mean(v["pass"])} for p, v in by.items()},
        "hec_fail_share": fail_share,
        "check": {"predicted_requests": predicted, "logged_requests": logged},
    }


def collection_model() -> dict:
    q9 = jsonl(Q9 / "eval/trajectories.jsonl")
    q10 = jsonl(Q10 / "eval/rounds.jsonl")
    failed = len(q10)
    q9_requests = parse(Q9 / "logs/vllm.log")["requests"]
    q10_requests = parse(Q10 / "logs/vllm.log")["requests"]
    nodes = Counter(k for r in q10 for k in r["nodes"])
    whole_description = failed + sum(n for k, n in nodes.items() if "C" in k)
    recovery = q9_requests - len(q9) + q10_requests
    return {
        "first_attempts": len(q9), "failed": failed,
        "full_tree": recovery / failed,
        "no_whole_description": (recovery - whole_description) / failed,
    }


def episodes_requests(n_tasks: float, fail: float, live: dict, g_values: int, policies=E1_POLICIES) -> float:
    per = live["per_policy"]
    recovery = sum(fail * per[p]["given_fail"] + (1 - fail) * per[p]["given_pass"] for p in policies)
    return n_tasks * REPEATS * g_values * (1 + recovery)


def estimate(scenario: str, spr: dict, live: dict, coll: dict, cost: dict) -> dict:
    s = SCENARIOS[scenario]
    f_hec, f_lcb = live["hec_fail_share"], s["lcb_fail"]
    planners = tuple(p for p in E1_POLICIES if p not in FIXED)
    rows = {}
    eval_tasks = HEC_TASKS - HEC_TRAIN_TASKS
    hec_collect = eval_tasks * SAMPLES * (1 + coll["fail_share"] * coll["full_tree"]) \
        + HEC_TASKS * SAMPLES * (1 - coll["fail_share"]) * s["rollback_probes"]
    lcb_first = LCB_PROBLEMS * SAMPLES
    lcb_collect = lcb_first * (1 + f_lcb * coll[s["lcb_collect_per_fail"]]) \
        + lcb_first * (1 - f_lcb) * s["rollback_probes"]
    # Fixed rules never give up, so with shared seeds their episodes are the same at every G.
    lower_g = lambda n, f: episodes_requests(n, f, live, G_VALUES, planners) + episodes_requests(n, f, live, 1, FIXED)
    for name, n_req, sec in [
        ("hec_collect", hec_collect, spr["hec"][scenario]),
        ("hec_live", episodes_requests(HEC_TASKS, f_hec, live, G_VALUES), spr["hec"][scenario]),
        ("hec_live_fixed_once", lower_g(HEC_TASKS, f_hec), spr["hec"][scenario]),
        ("lcb_collect", lcb_collect, spr["lcb"][scenario]),
        ("lcb_live", episodes_requests(LCB_PROBLEMS, f_lcb, live, G_VALUES), spr["lcb"][scenario]),
        ("lcb_live_fixed_once", lower_g(LCB_PROBLEMS, f_lcb), spr["lcb"][scenario]),
    ]:
        hours = n_req * sec / 3600
        rows[name] = {"requests": round(n_req), "seconds_per_request": sec, "gpu_hours": hours,
                      "dollars": hours * cost["dollars_per_container_hour"]}
    startup = sum(CONTAINERS.values()) * cost["startup_seconds"] / 3600 * cost["dollars_per_container_hour"]
    total = lambda keys: sum(rows[k]["dollars"] for k in keys) + startup
    return {"assumptions": s, "rows": rows, "startup_dollars": startup,
            "total_dollars": total(["hec_collect", "hec_live", "lcb_collect", "lcb_live"]),
            "total_dollars_fixed_once": total(["hec_collect", "hec_live_fixed_once", "lcb_collect", "lcb_live_fixed_once"]),
            "gpu_hours": sum(rows[k]["gpu_hours"] for k in ["hec_collect", "hec_live", "lcb_collect", "lcb_live"])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cost, live, coll = price(), live_model(), collection_model()
    coll["fail_share"] = coll["failed"] / coll["first_attempts"]
    hec = sorted(parse(p)["seconds_per_request"] for p in HEC_SPR_RUNS)
    spr = {"hec": {"low": hec[0], "mid": hec[len(hec) // 2], "high": hec[-1]}, "hec_range": [hec[0], hec[-1]],
           "lcb": {k: parse(p)["seconds_per_request"] for k, p in LCB_SPR_RUNS.items()}}
    out = {"price": cost, "seconds_per_request": spr, "live_model": live, "collection_model": coll,
           "scenarios": {k: estimate(k, spr, live, coll, cost) for k in SCENARIOS}}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "e1_cost.json").write_text(json.dumps(out, indent=1))
    print(f"price ${cost['dollars_per_container_hour']:.2f}/container-hour; s/req hec {spr['hec_range']}, lcb {spr['lcb']}")
    print(f"live model check: predicted {live['check']['predicted_requests']} vs logged {live['check']['logged_requests']}")
    print(f"collection per failed attempt: full {coll['full_tree']:.1f}, no whole-description {coll['no_whole_description']:.1f}")
    for k, e in out["scenarios"].items():
        print(f"\n{k}: {e['assumptions']}")
        for name, r in e["rows"].items():
            print(f"  {name:22s} {r['requests']:>8d} req  {r['seconds_per_request']:.2f} s/req  {r['gpu_hours']:6.1f} h  ${r['dollars']:7.2f}")
        print(f"  startup ${e['startup_dollars']:.2f}; TOTAL ${e['total_dollars']:.0f} ({e['gpu_hours']:.0f} GPU-h); "
              f"fixed rules run once: ${e['total_dollars_fixed_once']:.0f}")


if __name__ == "__main__":
    main()

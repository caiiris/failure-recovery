"""Net value of another attempt after a failed first answer, under the controller's reward.

The controller (src/recovery.py) scores an episode (+10 if the final code is correct, -10 if
not) minus action costs (debug 0.9, test 0.4, ask 1.3; arbitrary units). Every attempt in
the hint-pilot pools fails a public test, so stopping now is worth -10. A policy that
repairs up to K times (stopping on a public pass) gains, over stopping,

    G_K = 20 * P(correct after <= K repairs) - c_debug * E[repairs] - c_ask * E[asks]

and one more repair, given that the first k-1 did not pass the public tests, is worth it
iff 20 * p_k > c_debug, i.e. p_k > 4.5% (6.5% if each repair is also tested, c_test 0.4).

Reads trajectories from repro/experiments (Q2, Q4, Q5, Q6) and F1's other attempts for
the fresh-attempt baseline. Bootstrap over problems (B = 1000, seed 42).

  python -m repro.analysis.retry_value --out repro/experiments/2026-12-03_A4_retry_value/eval
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

EXP = Path("repro/experiments")
F1 = EXP / "2026-12-02_F1_lcb_medium_32b_modal/qwen25_32b/critic_results.jsonl"
POOLS = {"post": EXP / "2026-12-02_Q2_hint_pilot_32b/eval/pool.jsonl",
         "pre": EXP / "2026-12-03_Q6_repair_seen_32b/eval/pool.jsonl"}
RUNS = {"post": {"Q2": EXP / "2026-12-02_Q2_hint_pilot_32b", "Q4": EXP / "2026-12-03_Q4_ask_wording_32b",
                 "Q5": EXP / "2026-12-03_Q5_debug_reasoning_32b"},
        "pre": {"Q6": EXP / "2026-12-03_Q6_repair_seen_32b"}}
WIN, LOSS = 10.0, -10.0
COST = {"debug": 0.9, "test": 0.4, "ask": 1.3}
MULTI = ("multi_none", "multi_reason_history")


def rows_for(pool: str) -> dict[str, list[dict]]:
    """condition -> per-attempt dicts with the outcome after each allowed number of repairs."""
    out = defaultdict(list)
    for run, folder in RUNS[pool].items():
        for line in (folder / "eval/trajectories.jsonl").read_text().splitlines():
            r = json.loads(line)
            rounds = r.get("rounds") or [{"success": r["success"]}]
            out[f"{r['condition']} ({run})"].append({
                "q": r["instance_id"], "asks": int(bool(r.get("hint"))),
                "round_success": [bool(x["success"]) for x in rounds]})
    return out


def fresh_rows(pool: str) -> list[dict]:
    """A fresh attempt instead of a repair: F1's other 2 attempts, strict label (public and hidden)."""
    strict = {}
    for line in F1.read_text().splitlines():
        r = json.loads(line)
        strict[(r["instance_id"], r["patch_id"])] = bool(r["Y"] and r["L2_public_tests"])
    out = []
    for line in POOLS[pool].read_text().splitlines():
        it = json.loads(line)
        others = [strict[(it["instance_id"], k)] for k in range(3) if k != it["patch_id"]]
        out.append({"q": it["instance_id"], "asks": 0, "p": sum(others) / len(others)})
    return out


def policy_value(rows: list[dict], k: int, test_each: bool) -> tuple[float, float, float]:
    """(success, mean repairs, gain over stopping) for 'repair up to k times'."""
    if "p" in rows[0]:
        succ = np.mean([r["p"] for r in rows]); repairs = 1.0; asks = 0.0
    else:
        succ = np.mean([any(r["round_success"][:k]) for r in rows])
        repairs = np.mean([min(len(r["round_success"]), k) for r in rows])
        asks = np.mean([r["asks"] for r in rows])
    per_repair = COST["debug"] + (COST["test"] if test_each else 0.0)
    return succ, repairs, (WIN - LOSS) * succ - per_repair * repairs - COST["ask"] * asks


def conditional_round(rows: list[dict], k: int) -> tuple[float, int]:
    """Success of the k-th repair among attempts that got a k-th repair (earlier ones failed public tests)."""
    got = [r for r in rows if len(r["round_success"]) >= k]
    return (np.mean([r["round_success"][k - 1] for r in got]) if got else float("nan")), len(got)


def bootstrap(rows: list[dict], stat, boot: int, rng) -> list[float]:
    by_q = defaultdict(list)
    for r in rows:
        by_q[r["q"]].append(r)
    qs = sorted(by_q)
    vals = []
    for _ in range(boot):
        sample = [r for q in rng.choice(qs, len(qs)) for r in by_q[q]]
        v = stat(sample)
        if not np.isnan(v):
            vals.append(v)
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def analyse(boot: int = 1000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    out = {"reward": {"correct": WIN, "wrong": LOSS}, "costs": COST,
           "break_even_repair": COST["debug"] / (WIN - LOSS),
           "break_even_repair_tested": (COST["debug"] + COST["test"]) / (WIN - LOSS),
           "break_even_ask_over_repair": COST["ask"] / (WIN - LOSS),
           "bootstrap": {"B": boot, "seed": seed, "over": "problems"}, "pools": {}}
    for pool in POOLS:
        conds = rows_for(pool)
        conds[f"fresh attempt (F1)"] = fresh_rows(pool)
        res = {}
        for name, rows in sorted(conds.items()):
            multi = any(name.startswith(m) for m in MULTI)
            entry = {"n_attempts": len(rows), "n_problems": len({r["q"] for r in rows}), "policies": {}}
            for k in ((1, 2, 3) if multi else (1,)):
                s, rep, g = policy_value(rows, k, False)
                _, _, gt = policy_value(rows, k, True)
                entry["policies"][f"up to {k}"] = {
                    "success": round(float(s), 4),
                    "success_ci95": bootstrap(rows, lambda x, k=k: policy_value(x, k, False)[0], boot, rng),
                    "mean_repairs": round(float(rep), 3),
                    "gain": round(float(g), 3),
                    "gain_ci95": bootstrap(rows, lambda x, k=k: policy_value(x, k, False)[2], boot, rng),
                    "gain_tested": round(float(gt), 3),
                    "gain_tested_ci95": bootstrap(rows, lambda x, k=k: policy_value(x, k, True)[2], boot, rng)}
            if multi:
                entry["round_conditional"] = {}
                for k in (1, 2, 3):
                    p, n = conditional_round(rows, k)
                    entry["round_conditional"][str(k)] = {
                        "p": round(float(p), 4), "n": n,
                        "ci95": bootstrap(rows, lambda x, k=k: conditional_round(x, k)[0], boot, rng)}
            res[name] = entry
        out["pools"][pool] = res
    return out


def plot(result: dict, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4))
    series = [("post", "multi_none (Q5)", "post-release, code-only"),
              ("post", "multi_reason_history (Q5)", "post-release, reasoning + history"),
              ("pre", "multi_none (Q6)", "pre-release, code-only")]
    for i, (pool, name, label) in enumerate(series):
        rc = result["pools"][pool][name]["round_conditional"]
        ks = np.array([1, 2, 3]) + (i - 1) * 0.08
        p = np.array([rc[str(k)]["p"] for k in (1, 2, 3)]) * 100
        lo = np.array([rc[str(k)]["ci95"][0] for k in (1, 2, 3)]) * 100
        hi = np.array([rc[str(k)]["ci95"][1] for k in (1, 2, 3)]) * 100
        ax.errorbar(ks, p, yerr=[p - lo, hi - p], marker="o", capsize=3, label=label)
    ax.axhline(result["break_even_repair"] * 100, color="k", ls="--", lw=1, label="break-even (repair 0.9)")
    ax.axhline(result["break_even_repair_tested"] * 100, color="gray", ls=":", lw=1,
               label="break-even (repair + test 1.3)")
    ax.set(xticks=[1, 2, 3], xlabel="repair number k", ylabel="success of repair k (%)\namong attempts that reach it",
           title="Qwen2.5-Coder-32B, LCB medium: value of each extra repair")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "round_success_vs_break_even.png", dpi=160)

    fig, ax = plt.subplots(figsize=(7, 5.2))
    labels, gains, los, his, colors = [], [], [], [], []
    for pool, color in (("post", "tab:blue"), ("pre", "tab:orange")):
        for name, entry in result["pools"][pool].items():
            for pol, v in entry["policies"].items():
                tag = name if len(entry["policies"]) == 1 else f"{name}, {pol}"
                labels.append(f"{pool}: {tag}")
                gains.append(v["gain"]); los.append(v["gain_ci95"][0]); his.append(v["gain_ci95"][1])
                colors.append(color)
    y = np.arange(len(labels))
    g = np.array(gains)
    for yi, gi, lo, hi, c in zip(y, g, los, his, colors):
        ax.errorbar([gi], [yi], xerr=[[gi - lo], [hi - gi]], fmt="o", color=c, ms=4, capsize=2)
    ax.axvline(0, color="k", lw=1)
    ax.set(yticks=y, yticklabels=labels, xlabel="expected reward gain over stopping now (controller units)\nblue: post-release pool (39 problems), orange: pre-release pool (68)",
           title="Gain over stopping after a failed first answer (95% CI)")
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "net_gain_by_policy.png", dpi=160)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = analyse(args.boot, args.seed)
    (args.out / "retry_value.json").write_text(json.dumps(result, indent=1))
    plot(result, args.out)
    for pool, res in result["pools"].items():
        for name, e in res.items():
            for pol, v in e["policies"].items():
                print(f"{pool:4s} {name:34s} {pol:8s} success {v['success']:.3f} {v['success_ci95']}  "
                      f"repairs {v['mean_repairs']:.2f}  gain {v['gain']:+.2f} {v['gain_ci95']}  "
                      f"tested {v['gain_tested']:+.2f} {v['gain_tested_ci95']}")
            for k, v in e.get("round_conditional", {}).items():
                print(f"{'':48s} repair {k}: {v['p']:.3f} {v['ci95']} (n={v['n']})")


if __name__ == "__main__":
    main()

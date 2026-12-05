"""Offline replay of the latent-type controller (repro/adapters/latent_type.py) next to A7's controllers.

Same recordings, folds (5, seed 42, over problems), runner (repro.adapters.resample.run_trajectory
with the replay agent and sandbox of repro/analysis/replay.py), budget (7 actions, 3 model calls)
and scoring (paper_utility, every test and call charged) as A7. In each fold the latent model is fitted
by EM on the 4 training folds only; phi is A7's false_pass for that fold.

  latent_1    the latent-type controller with one type: pooled fresh-draw and per-round repair rates,
              same planner and code. latent_2 minus latent_1 is the value of telling problems apart.
  latent_2    two types.
  latent_2_siblings_free   latent_2 that also sees, before the episode and at no cost, the visible
              results of the problem's other first attempts (A9's sibling signal), with no RESAMPLE.
              Not deployable as priced (those draws and tests cost 2 calls and 2 tests): it bounds
              what the sibling information is worth to the repair / stop decision on this attempt.
  A7 policies fixed_retry, fixed_resample (test, resample on a failure: best-of-n, sequential),
              pomdp_by_attempt, pomdp_resample_by_attempt, and the baselines submit_untested,
              test_only, best_baseline, all through repro/analysis/replay.py unchanged.

Rigor outputs, besides utility with 95% CIs over problems and paired differences:
  heldout_loglik   per-problem predictive log-likelihood of the held-out problems' labels (fresh
                   draws and repairs) under the 1- and 2-type fits: does the type generalize at all,
                   independent of any decision?
  calibration      for submitted episodes, the controller's P(correct) at submission against the
                   recorded label (binned, Brier score).
  off_chain        requests the recording cannot answer, per policy (A7's definition).

HumanEvalComm (Q9, damaged descriptions): one unit per task (3 samples; a RESAMPLE draws the task's
other samples, as LCB draws a problem's other first attempts), folds and CIs over problem ids. Q9 has
one recorded call after a failure (`none`); with --q10 the repair chain extends to Q10's N2 and N3.

  .venv/bin/python -m repro.analysis.replay_latent --out repro/experiments/<run>/eval [--q10 path]
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from repro.adapters import costs
from repro.adapters import latent_type as lt
from repro.adapters.run import paper_utility
from repro.analysis import replay as rp
from repro.analysis import replay_hec as rh

A7 = Path("repro/experiments/2026-12-04_A7_offline_replay_fixed/eval")
LCB = ("q7", "lcb_post", "lcb_pre")
COLUMNS = ("tara", "fast", "slow")
A7_POLICIES = ("fixed_retry", "fixed_resample", "pomdp_by_attempt", "pomdp_resample_by_attempt")
LATENT = {"latent_1": 1, "latent_2": 2}
SIBLINGS_FREE = "latent_2_siblings_free"
N_RATES = 2
PAIRS = ((SIBLINGS_FREE, "latent_2"), (SIBLINGS_FREE, "pomdp_by_attempt"), ("latent_2", "latent_1"), ("latent_2", "pomdp_resample_by_attempt"), ("latent_2", "pomdp_by_attempt"),
         ("latent_2", "fixed_resample"), ("latent_2", "best_baseline"), ("latent_1", "pomdp_resample_by_attempt"),
         ("latent_1", "best_baseline"))
BINS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0001)


# ---------------------------------------------------------------- recordings

def hec_recording(q9: Path = rh.Q9, q10: Path | None = None) -> tuple[dict, dict]:
    """task_id -> {"attempts": [{"key", "first", "chains": {0: [none, (N2, N3)]}}]}, and task -> problem id."""
    rows = [json.loads(l) for l in q9.open()]
    rows = [r for r in rows if r.get("status") == "ok" and r["category"] != "original"]
    later = {}
    if q10 is not None:
        for l in q10.open():
            r = json.loads(l)
            if r.get("status") == "ok":
                later[(r["task_id"], r["sample"])] = r["nodes"]
    recording, cluster = {}, {}
    for r in sorted(rows, key=lambda r: (r["task_id"], r["sample"])):
        chain = []
        if not r["first"]["visible_passed"] and "none" in r["repairs"]:
            chain = [rh.version(r["repairs"]["none"])]
            nodes = later.get((r["task_id"], r["sample"]), {})
            for name in ("N2", "N3"):
                if name not in nodes or chain[-1]["public"]:
                    break
                chain.append(rh.version(nodes[name]))
        task = recording.setdefault(r["task_id"], {"difficulty": "all", "attempts": []})
        task["attempts"].append({"key": f"{r['task_id']}#s{r['sample']}", "first": rh.version(r["first"]),
                                 "chains": {0: chain} if chain else {}})
        cluster[r["task_id"]] = r["problem_id"]
    return recording, cluster


def units(recording: dict, keys) -> list[lt.Unit]:
    out = []
    for q in keys:
        u = lt.Unit()
        for a in recording[q]["attempts"]:
            u.fresh.append(bool(a["first"]["correct"]))
            for chain in a["chains"].values():
                for k, v in enumerate(chain):
                    u.repairs.append((k, bool(v["correct"])))
        out.append(u)
    return out


def unit_loglik(model: lt.LatentModel, unit: lt.Unit) -> float:
    f, r = lt._counts([unit], len(model.r[0]))
    ll = lt._loglik(f, r, np.array(model.w), np.array(model.pi), np.array(model.r))[0]
    m = ll.max()
    return float(m + np.log(np.exp(ll - m).sum()))


# ---------------------------------------------------------------- replay

def replay_episode(problem, start, sample, policy, controller, priors, column, workdir: Path, counter=[0]) -> dict:
    """repro.analysis.replay.replay_episode, plus the completed actions in order."""
    agent = rp.ReplayAgent(problem, start, sample)
    task = {"task_id": problem["attempts"][start]["key"], "split": "eval", "prompt": "", "visible_tests": []}
    counter[0] += 1
    trace = costs.run_trajectory(task, agent, rp.ReplaySandbox(agent), policy, priors, rp.BUDGET, 0,
                                 workdir / str(counter[0]), initial_generation={"code": agent.original},
                                 controller=controller)
    final = trace["versions"][trace["final_version"]]["code"]
    correct = agent.lookup(final)["correct"]
    u = paper_utility(trace, correct, column)
    done = [e["action"] for e in trace["events"] if e.get("status") == "completed"]
    return {"utility": u["utility"], "correct": correct and u["submitted"], "gave_up": not u["submitted"],
            "calls": sum(a in ("debug", "resample") for a in done), "tests": done.count("test"),
            "rollbacks": done.count("rollback"), "resamples": done.count("resample"),
            "off_chain": len(agent.off_chain), "off_chain_reasons": agent.off_chain,
            "actions": done, "first_public": problem["attempts"][start]["first"]["public"]}


def folds_by_cluster(keys: list[str], cluster: dict, folds: int, seed: int) -> dict:
    ids = sorted({cluster[q] for q in keys})
    order = np.random.default_rng(seed).permutation(len(ids))
    fold_of_id = {ids[i]: k % folds for k, i in enumerate(order)}
    return {q: fold_of_id[cluster[q]] for q in keys}


def run(recording: dict, cluster: dict, max_calls: int, folds=rp.FOLDS, seed=rp.SEED) -> dict:
    keys = sorted(recording)
    fold_of = folds_by_cluster(keys, cluster, folds, seed)
    episodes = defaultdict(lambda: defaultdict(list))  # (column, policy) -> cluster -> episodes
    fits, heldout, calib = [], defaultdict(dict), defaultdict(list)
    with tempfile.TemporaryDirectory() as tmp, rp.no_trace_files():
        for fold in range(folds):
            test = [q for q in keys if fold_of[q] == fold]
            train = [q for q in keys if fold_of[q] != fold]
            rates = rp.fit_rates(recording, train)
            models = {}
            for name, n in LATENT.items():
                models[name], info = lt.fit_em(units(recording, train), rates["false_pass"], n, N_RATES, seed=fold)
                fits.append({"fold": fold, "policy": name, "n_eval": len(test), "model": models[name].__dict__, **info})
            for q, u in zip(test, units(recording, test)):
                for name, m in models.items():
                    heldout[name][q] = unit_loglik(m, u)
            for column in COLUMNS:
                priors = rp.priors_for(rates, column, max_calls)
                for policy in A7_POLICIES:
                    controllers = rp.episode_controllers(policy, priors, rates, column)
                    for q in test:
                        p = recording[q]
                        ctl = controllers(len(p["attempts"]) - 1)
                        for start in range(len(p["attempts"])):
                            for sample in rp.samples(p):
                                episodes[(column, policy)][cluster[q]].append(
                                    replay_episode(p, start, sample, policy, ctl, priors, column, Path(tmp)))
                m = models["latent_2"]
                for q in test:
                    p = recording[q]
                    for start in range(len(p["attempts"])):
                        seen = [b["first"]["public"] for j, b in enumerate(p["attempts"]) if j != start]
                        ctl = lt.LatentTypeController(m, column, max_calls, 0, seen)
                        for sample in rp.samples(p):
                            e = replay_episode(p, start, sample, SIBLINGS_FREE, ctl, priors, column, Path(tmp))
                            episodes[(column, SIBLINGS_FREE)][cluster[q]].append(e)
                for name, m in models.items():
                    cache = {}
                    for q in test:
                        p = recording[q]
                        limit = len(p["attempts"]) - 1
                        ctl = cache.setdefault(limit, lt.LatentTypeController(m, column, max_calls, limit))
                        for start in range(len(p["attempts"])):
                            for sample in rp.samples(p):
                                e = replay_episode(p, start, sample, name, ctl, priors, column, Path(tmp))
                                e["p_correct"] = ctl.last["p_correct"]
                                episodes[(column, name)][cluster[q]].append(e)
                                if not e["gave_up"]:
                                    calib[(column, name)].append((ctl.last["p_correct"], bool(e["correct"])))
                for policy in rp.BASELINES:
                    for q in test:
                        for start in range(len(recording[q]["attempts"])):
                            episodes[(column, policy)][cluster[q]].append(
                                rp.baseline_episode(recording[q], start, policy, column))
                best = rp.best_baseline(recording, train, column)
                fits.append({"fold": fold, "column": column, "best_baseline": best})
                for q in test:
                    n = len(recording[q]["attempts"])
                    episodes[(column, "best_baseline")][cluster[q]].extend(
                        rp.baseline_episode(recording[q], s, best, column) for s in range(n))
    return {"fold_of": fold_of, "fits": fits, "episodes": episodes, "heldout": heldout, "calibration": calib}


# ---------------------------------------------------------------- summaries

def heldout_summary(heldout: dict, cluster: dict) -> dict:
    by = {name: defaultdict(float) for name in heldout}
    for name, vals in heldout.items():
        for q, v in vals.items():
            by[name][cluster[q]] += v
    ids = sorted(by["latent_1"])
    diff = {i: by["latent_2"][i] - by["latent_1"][i] for i in ids}
    return {"per_problem_mean": {n: float(np.mean([by[n][i] for i in ids])) for n in by},
            "latent_2 - latent_1": rp.boot_mean(diff, ids), "n_problems": len(ids)}


def calibration_summary(calib: dict) -> dict:
    out = {}
    for (column, name), pairs in sorted(calib.items()):
        p = np.array([x for x, _ in pairs])
        y = np.array([float(c) for _, c in pairs])
        bins = []
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            sel = (p >= lo) & (p < hi)
            if sel.any():
                bins.append({"bin": [lo, min(hi, 1.0)], "n": int(sel.sum()), "predicted": float(p[sel].mean()),
                             "observed": float(y[sel].mean())})
        out[f"{column}/{name}"] = {"n": len(pairs), "brier": float(np.mean((p - y) ** 2)) if len(p) else None,
                                   "mean_predicted": float(p.mean()) if len(p) else None,
                                   "mean_observed": float(y.mean()) if len(p) else None, "bins": bins}
    return out


def summarize(result: dict) -> dict:
    table = {k: rp.per_problem(v) for k, v in result["episodes"].items()}
    out = {}
    for column in COLUMNS:
        names = sorted(p for c, p in table if c == column)
        ids = sorted(table[(column, "latent_2")])
        col = {p: {m: rp.boot_mean({q: table[(column, p)][q][m] for q in ids}, ids) for m in rp.METRICS} for p in names}
        for p in names:
            reasons = defaultdict(int)
            for es in result["episodes"][(column, p)].values():
                for e in es:
                    for r in e["off_chain_reasons"]:
                        reasons[r] += 1
            col[p]["off_chain_requests"] = dict(reasons)
        col["utility_differences"] = {
            f"{a} - {b}": rp.boot_mean({q: table[(column, a)][q]["utility"] - table[(column, b)][q]["utility"]
                                        for q in ids}, ids) for a, b in PAIRS}
        out[column] = col
    return out


def after_first_failure(result: dict) -> dict:
    """Over episodes whose first attempt was tested and failed: the share whose next action is each
    action, and how many distinct full action sequences the policy used."""
    out = {}
    for (column, policy), by in sorted(result["episodes"].items()):
        nxt, seqs, n = defaultdict(int), set(), 0
        for es in by.values():
            for e in es:
                a = e.get("actions")
                if a is None or e["first_public"] or not a or a[0] != "test":
                    continue
                n += 1
                nxt[a[1] if len(a) > 1 else "give_up" if e["gave_up"] else "submit"] += 1
                seqs.add(tuple(a))
        if n:
            out[f"{column}/{policy}"] = {"episodes": n, "next": {k: v / n for k, v in sorted(nxt.items())},
                                         "distinct_sequences": len(seqs)}
    return out


def text_report(name: str, checks: dict, summary: dict, heldout: dict, calib: dict, fits: list, after: dict) -> str:
    fmt = lambda s: f"{s['est']:7.2f} [{s['lo']:7.2f}, {s['hi']:7.2f}]"
    lines = [f"dataset {name}: {json.dumps(checks)}", "latent fits (training folds):"]
    for f in fits:
        if "model" in f:
            m = f["model"]
            lines.append(f"  fold {f['fold']} {f['policy']}: w {np.round(m['w'], 3).tolist()}, pi {np.round(m['pi'], 3).tolist()},"
                         f" r {np.round(m['r'], 3).tolist()}, phi {m['phi']:.3f}")
    h = heldout["latent_2 - latent_1"]
    lines.append(f"held-out log-likelihood per problem: latent_1 {heldout['per_problem_mean']['latent_1']:.3f}, "
                 f"latent_2 {heldout['per_problem_mean']['latent_2']:.3f}; latent_2 - latent_1 {fmt(h)} "
                 f"({heldout['n_problems']} problems)")
    for column, col in summary.items():
        lines.append(f"\n== column {column}")
        lines.append(f"  {'policy':28s} {'utility [95% CI]':28s} correct  gave_up  calls  tests  resamples  off_chain")
        for p, s in col.items():
            if p == "utility_differences":
                continue
            lines.append(f"  {p:28s} {fmt(s['utility'])}  {100 * s['correct']['est']:5.1f}%  {100 * s['gave_up']['est']:5.1f}%"
                         f"  {s['calls']['est']:5.2f}  {s['tests']['est']:5.2f}  {s['resamples']['est']:5.2f}"
                         f"      {100 * s['off_chain']['est']:5.1f}%")
        lines.append("  paired utility differences:")
        for k, s in col["utility_differences"].items():
            lines.append(f"    {k:52s} {fmt(s)}")
        lines.append("  after a failed first test (share of episodes by next action; distinct action sequences):")
        for key, a in after.items():
            if key.startswith(column + "/"):
                lines.append(f"    {key.split('/', 1)[1]:28s} n {a['episodes']:5d}  "
                             + ", ".join(f"{k} {100 * v:.1f}%" for k, v in a["next"].items())
                             + f"; {a['distinct_sequences']} sequences")
        for p in LATENT:
            c = calib.get(f"{column}/{p}")
            if c and c["n"]:
                lines.append(f"  calibration {p}: {c['n']} submissions, predicted {c['mean_predicted']:.3f}, observed "
                             f"{c['mean_observed']:.3f}, Brier {c['brier']:.3f}; bins "
                             + "; ".join(f"[{b['bin'][0]:.1f},{b['bin'][1]:.1f}) n {b['n']} pred {b['predicted']:.2f}"
                                         f" obs {b['observed']:.2f}" for b in c["bins"]))
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--datasets", nargs="+", choices=LCB + ("hec",), default=list(LCB) + ["hec"])
    ap.add_argument("--q10", type=Path, default=None)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        if name == "hec":
            recording, cluster = hec_recording(rh.Q9, args.q10)
            max_calls = 3 if args.q10 else 1
            checks = {"tasks": len(recording), "problems": len(set(cluster.values())),
                      "attempts": sum(len(p["attempts"]) for p in recording.values()),
                      "chain_lengths": dict(sorted(defaultdict(int, {
                          n: sum(len(c) == n for p in recording.values() for a in p["attempts"] for c in a["chains"].values())
                          for n in range(1, 4)}).items())),
                      "q10": str(args.q10) if args.q10 else None}
        else:
            cache = args.out / f"strict_cache_{name}.json"
            if not cache.exists():
                shutil.copy(A7 / cache.name, cache)
            recording = rp.build_recording(name, args.out)
            cluster = {q: q for q in recording}
            max_calls = rp.MAX_REPAIRS
            checks = rp.recording_checks(recording, name)
        result = run(recording, cluster, max_calls)
        summary = summarize(result)
        heldout = heldout_summary(result["heldout"], cluster)
        calib = calibration_summary(result["calibration"])
        after = after_first_failure(result)
        tag = name + ("_q10" if name == "hec" and args.q10 else "")
        payload = {"dataset": tag, "checks": checks, "budget": rp.BUDGET, "max_calls": max_calls, "n_rates": N_RATES,
                   "folds": rp.FOLDS, "seed": rp.SEED, "bootstrap": rp.BOOT, "fits": result["fits"],
                   "heldout_loglik": heldout, "calibration": calib, "after_first_failure": after, "summary": summary}
        (args.out / f"latent_{tag}.json").write_text(json.dumps(payload, indent=1) + "\n")
        report = text_report(tag, checks, summary, heldout, calib, result["fits"], after)
        (args.out / f"latent_{tag}.txt").write_text(report)
        print(report, flush=True)


if __name__ == "__main__":
    main()

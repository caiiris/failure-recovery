"""Papamarkou et al. 2026 Bayesian controllers (greedy and finite horizon DP), replayed on our candidate pools.

Ported from experiments/orchestration_hypothesis_testing/analysis/controller.py (BayesianController)
and lcb_compare.py (GreedyController) in the paper repo. Same logic, written again with our Costs.

belief b = P(current candidate is correct). actions: L0 (syntax), L2 (public tests), verify, generate, give_up.
generate = move to the next saved candidate. with the iid kernel the belief goes back to the prior.

Usage:
  .venv/bin/python -m repro.analysis.bayes_controllers <critic_results.jsonl> --label hidden --out <file>.json
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from repro.baselines.heuristics import (REGIMES, REFERENCE, POLICIES, Outcome, calibration_stats,
                                        load_pools, paired_bootstrap_ci, paper_split)

DEBUG = False


def likes_from_stats(stats):
    # stats is the dict from calibration_stats (train split, beta(1,1) smoothing)
    likes = {}
    likes["L0_syntax"] = {"p1": stats["L0_syntax"]["P_pass_Y1"], "p0": stats["L0_syntax"]["P_pass_Y0"]}
    likes["L2_public_tests"] = {"p1": stats["L2_public_tests"]["P_pass_Y1"], "p0": stats["L2_public_tests"]["P_pass_Y0"]}
    return likes


def bayes_update(b, like, passed):
    # P(Y=1 | z) from bayes rule
    if passed:
        num = like["p1"] * b
        den = num + like["p0"] * (1 - b)
    else:
        num = (1 - like["p1"]) * b
        den = num + (1 - like["p0"]) * (1 - b)
    new_b = num / max(den, 1e-12)
    return new_b


class Greedy:
    # one step lookahead, no backward induction
    def __init__(self, prior, likes, costs, give_up=0.0):
        self.prior = prior
        self.give_up = give_up  # value of giving up; the paper's is 0
        self.likes = likes
        self.costs = costs
        self.critic_cost = {"L0_syntax": costs.c_syn, "L2_public_tests": costs.c_test}

    def q_values(self, b):
        cm = self.costs
        q = {}
        q["verify"] = cm.reward * b - cm.c_ver
        q["give_up"] = self.give_up
        # greedy assumes we verify right after a new candidate, at the prior
        q["generate"] = -cm.c_gen + cm.reward * self.prior - cm.c_ver
        for name, like in self.likes.items():
            p_pass = like["p1"] * b + like["p0"] * (1 - b)
            b_pass = bayes_update(b, like, True)
            b_fail = bayes_update(b, like, False)
            v_pass = max(cm.reward * b_pass - cm.c_ver, self.give_up)
            v_fail = max(cm.reward * b_fail - cm.c_ver, self.give_up)
            q[name] = -self.critic_cost[name] + p_pass * v_pass + (1 - p_pass) * v_fail
        return q

    def select_action(self, b, step):
        q = self.q_values(b)
        best = max(q, key=lambda a: q[a])
        return best


class DP:
    # backward induction over (belief grid, step), horizon = number of candidates it may use
    def __init__(self, prior, likes, costs, p_fix, p_break, horizon=3, n_belief=51, give_up=0.0):
        self.prior = prior
        self.give_up = give_up  # value of giving up; the paper's is 0
        self.likes = likes
        self.costs = costs
        self.p_fix = p_fix
        self.p_break = p_break
        self.horizon = horizon
        self.grid = np.linspace(0.0, 1.0, n_belief)
        self.critic_cost = {"L0_syntax": costs.c_syn, "L2_public_tests": costs.c_test}
        self.policy = [None] * horizon
        self.build()

    def next_belief_after_generate(self, b):
        # with iid kernel (p_fix = prior, p_break = 1 - prior) this is just the prior
        return b * (1 - self.p_break) + (1 - b) * self.p_fix

    def nearest(self, b):
        return int(np.argmin(np.abs(self.grid - b)))

    def q_values(self, b, step, v_next):
        cm = self.costs
        q = {}
        q["verify"] = cm.reward * b - cm.c_ver
        q["give_up"] = self.give_up
        if step + 1 >= self.horizon:
            q["generate"] = -cm.c_gen + self.give_up
        else:
            nb = self.next_belief_after_generate(b)
            q["generate"] = -cm.c_gen + v_next[self.nearest(nb)]

        for name, like in self.likes.items():
            p_pass = like["p1"] * b + like["p0"] * (1 - b)
            vals = []
            for passed, prob in [(True, p_pass), (False, 1 - p_pass)]:
                b_new = bayes_update(b, like, passed)
                # after the critic we pick the best of verify / give up / generate
                options = [cm.reward * b_new - cm.c_ver, self.give_up]
                if step + 1 < self.horizon:
                    nb = self.next_belief_after_generate(b_new)
                    options.append(-cm.c_gen + v_next[self.nearest(nb)])
                vals.append(prob * max(options))
            q[name] = -self.critic_cost[name] + sum(vals)
        return q

    def build(self):
        cm = self.costs
        n = len(self.grid)
        v = np.array([max(cm.reward * b - cm.c_ver, self.give_up) for b in self.grid])
        for step in range(self.horizon - 1, -1, -1):
            new_v = np.zeros(n)
            actions = []
            for i, b in enumerate(self.grid):
                q = self.q_values(b, step, v)
                best = max(q, key=lambda a: q[a])
                new_v[i] = q[best]
                actions.append(best)
            self.policy[step] = actions
            v = new_v

    def select_action(self, b, step):
        i = self.nearest(b)
        return self.policy[step][i]


def replay(cands, controller, costs, max_actions=64):
    """run one controller on one problem's saved candidates. first generation is free (sunk)."""
    out = Outcome()
    belief = controller.prior
    idx = 0
    step = 0
    n = len(cands)
    critic_field = {"L0_syntax": "L0_syntax", "L2_public_tests": "L2_public_tests"}
    critic_cost = {"L0_syntax": costs.c_syn, "L2_public_tests": costs.c_test}
    done = False
    while not done and step < n:
        if len(out.actions) >= max_actions:
            # same safety cap as the paper's sim
            out.actions.append("give_up_cap")
            break
        rec = cands[idx]
        a = controller.select_action(belief, step)
        if DEBUG:
            print("   step", step, "belief", round(belief, 3), "->", a)
        if a == "verify":
            out.pay("verify", costs.c_ver)
            out.reward = costs.reward * rec["Y"]
            done = True
        elif a == "give_up":
            out.actions.append("give_up")
            done = True
        elif a == "generate":
            out.pay("generate", costs.c_gen)
            idx += 1
            step += 1
            belief = controller.next_belief_after_generate(belief) if isinstance(controller, DP) else controller.prior
            if idx >= n:
                out.actions.append("give_up")
                done = True
        else:
            # a critic: pay, see the result on this candidate, update belief
            out.pay(a, critic_cost[a])
            passed = bool(rec[critic_field[a]])
            belief = bayes_update(belief, controller.likes[a], passed)
    return out


def build_controllers(train_pools, costs, horizons):
    stats = calibration_stats(train_pools)
    prior = stats["prior"]
    likes = likes_from_stats(stats)
    print("prior", round(prior, 4), "likes", likes)
    ctrls = {"bayes_greedy": Greedy(prior, likes, costs)}
    for h in horizons:
        # iid kernel like the paper's default
        ctrls["bayes_dp_h%d" % h] = DP(prior, likes, costs, p_fix=prior, p_break=1 - prior, horizon=h)
    return ctrls


def evaluate_bayes(train_pools, eval_pools, costs, horizons, n_boot=1000):
    ids = sorted(eval_pools)
    ctrls = build_controllers(train_pools, costs, horizons)
    utils = {}
    outs = {}
    for name, c in ctrls.items():
        outs[name] = [replay(eval_pools[i], c, costs) for i in ids]
        utils[name] = np.array([o.utility for o in outs[name]])
    ref_outs = [POLICIES[REFERENCE](eval_pools[i], costs) for i in ids]
    utils[REFERENCE] = np.array([o.utility for o in ref_outs])
    results = {}
    for name in ctrls:
        d, lo, hi = paired_bootstrap_ci(utils[name], utils[REFERENCE], n_boot)
        o = outs[name]
        n_verify = np.mean([("verify" in x.actions) for x in o])
        n_give = np.mean([("give_up" in x.actions) or ("give_up_cap" in x.actions) for x in o])
        results[name] = {
            "mean_utility": float(utils[name].mean()),
            "solve_rate": float(np.mean([x.reward > 0 for x in o])),
            "mean_cost": float(np.mean([x.cost for x in o])),
            "frac_verified": float(n_verify),
            "frac_gave_up": float(n_give),
            "delta_vs_ref": d, "ci95_lo": lo, "ci95_hi": hi,
        }
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("records", type=Path)
    p.add_argument("--label", choices=["hidden", "strict"], default="hidden")
    p.add_argument("--horizons", default="3", help="comma list, paper uses 3")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--only-ids-from", type=Path, default=None,
                   help="heuristics json (e.g. the post-release one), keep only its train and test ids")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()

    global DEBUG
    DEBUG = args.debug
    horizons = [int(h) for h in args.horizons.split(",")]

    pools = load_pools(args.records, args.label)
    if args.only_ids_from:
        split = json.load(open(args.only_ids_from))["split"]
        keep = set(str(i) for i in split["train_ids"] + split["test_ids"])
        pools = {i: v for i, v in pools.items() if i in keep}
        print("kept", len(pools), "problems from", args.only_ids_from.name)
    train_ids, test_ids = paper_split(list(pools))
    print(len(train_ids), "train", len(test_ids), "test")
    train_pools = {i: pools[i] for i in train_ids}
    test_pools = {i: pools[i] for i in test_ids}

    report = {"records": str(args.records), "label": args.label, "horizons": horizons, "regimes": {}}
    for regime, costs in REGIMES.items():
        print("\n===", regime, asdict(costs))
        res = evaluate_bayes(train_pools, test_pools, costs, horizons, args.n_boot)
        report["regimes"][regime] = {"costs": asdict(costs), "policies": res}
        for name, r in res.items():
            print(" ", name, "utility", round(r["mean_utility"], 2), "solved", round(r["solve_rate"], 3),
                  "cost", round(r["mean_cost"], 2), "delta", round(r["delta_vs_ref"], 2),
                  "[", round(r["ci95_lo"], 2), round(r["ci95_hi"], 2), "]",
                  "verified", round(r["frac_verified"], 2), "gave up", round(r["frac_gave_up"], 2))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2))
        print("wrote", args.out)


if __name__ == "__main__":
    main()

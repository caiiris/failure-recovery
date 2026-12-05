"""Is "fixable" a property of the failed attempt? Within-attempt clustering of first repairs.

Each failed attempt in Q6 (pre-release) and Q2 + Q5 (post-release) has 4 independent first
repairs (2 samples each of `none` and `multi_none` round 1, same prompt). If every attempt had
the same fix rate, successes per attempt would be binomial. A two-type model (a share pi of
attempts fixable, each repair fixing one with probability r) is fitted by grid MLE on these
counts alone, independently of the round-by-round rates in A4. No model calls.

  python repro/analysis/repair_fixability.py
"""
import collections
import json
from math import comb
from pathlib import Path

import numpy as np

EXP = Path("repro/experiments")
POOLS = {
    "pre-release (Q6)": [EXP / "2026-12-03_Q6_repair_seen_32b/eval/trajectories.jsonl"],
    "post-release (Q2 + Q5)": [EXP / "2026-12-02_Q2_hint_pilot_32b/eval/trajectories.jsonl",
                               EXP / "2026-12-03_Q5_debug_reasoning_32b/eval/trajectories.jsonl"],
}
CONDITIONS = {"none", "multi_none"}


def first_repairs(paths):
    by = collections.defaultdict(list)
    for path in paths:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r["condition"] in CONDITIONS:
                s = r["rounds"][0]["success"] if r.get("rounds") else r["success"]
                by[r["key"]].append((r["instance_id"], bool(s)))
    return by


def two_type_fit(counts):
    best = None
    for pi in np.linspace(0.005, 1, 200):
        for r in np.linspace(0.005, 1, 200):
            ll = sum(np.log(pi * comb(n, k) * r ** k * (1 - r) ** (n - k) + (1 - pi) * (k == 0)) for k, n in counts)
            if best is None or ll > best[0]:
                best = (ll, pi, r)
    return best[1], best[2]


def main():
    for name, paths in POOLS.items():
        by = first_repairs(paths)
        counts = [(sum(s for _, s in v), len(v)) for v in by.values()]
        n = collections.Counter(m for _, m in counts).most_common(1)[0][0]
        p = sum(k for k, _ in counts) / sum(m for _, m in counts)
        obs = collections.Counter(k for k, m in counts if m == n)
        a = sum(obs.values())
        pairs = sum(k * (k - 1) for k, _ in counts) / sum(k * (m - 1) for k, m in counts)
        pi, r = two_type_fit(counts)
        print(f"{name}: {len(counts)} attempts, {n} first repairs each, fix rate {p:.3f}")
        print(f"  attempts fixed by 0..{n} repairs: observed {[obs.get(k, 0) for k in range(n + 1)]}, "
              f"same-rate model {[round(a * comb(n, k) * p ** k * (1 - p) ** (n - k), 1) for k in range(n + 1)]}")
        print(f"  P(another repair of the same attempt fixes it | one did) {pairs:.2f} (same-rate model {p:.2f})")
        print(f"  two-type fit: pi {pi:.2f}, r {r:.2f}; P(next repair fixes | one failed) "
              f"{pi * (1 - r) * r / (pi * (1 - r) + 1 - pi):.3f}")


if __name__ == "__main__":
    main()

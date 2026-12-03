"""Plots for the heuristic baselines on one run's critic_results.jsonl.

  delta.png     Δ utility vs always_verify with paired-bootstrap 95% CIs, both cost regimes
  cver_sweep.png  mean utility of each policy as C_ver varies (other costs from the slow-oracle regime)

Usage:
  .venv/bin/python -m repro.analysis.plot_heuristics repro/experiments/2026-11-16_S2_lcb_smoke_7b/qwen25_7b_ollama/critic_results.jsonl
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from repro.baselines.heuristics import POLICIES, REFERENCE, REGIMES, evaluate, load_pools  # noqa: E402

COLORS = {
    "always_verify": "#444444", "always_verify_retry": "#999999",
    "best_of_3": "#8c564b", "best_of_3_repo": "#c49c94",
    "gate_syn": "#9467bd", "gate_test": "#1f77b4", "gate_test_repo": "#aec7e8",
    "fixed_pipeline": "#2ca02c",
}


def plot_delta(pools, title: str, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    names = [n for n in POLICIES if n != REFERENCE]
    y = np.arange(len(names))
    for ax, (regime, costs) in zip(axes, REGIMES.items()):
        res = evaluate(pools, costs)
        d = np.array([res[n]["delta_vs_ref"] for n in names])
        lo = d - np.array([res[n]["ci95_lo"] for n in names])
        hi = np.array([res[n]["ci95_hi"] for n in names]) - d
        ax.barh(y, d, xerr=[lo, hi], color=[COLORS[n] for n in names], capsize=3)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(y, names)
        ax.invert_yaxis()
        ax.set_title(f"{regime}  (C_ver={costs.c_ver:g}, C_gen={costs.c_gen:g}, "
                     f"C_syn={costs.c_syn:g}, C_test={costs.c_test:g})", fontsize=9)
        ax.set_xlabel(f"Δ mean utility vs {REFERENCE}")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_cver_sweep(pools, title: str, out: Path) -> None:
    base = REGIMES["slow_oracle"]
    cvers = np.arange(0, 101, 2)
    ids = sorted(pools)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for name, fn in POLICIES.items():
        u = [np.mean([fn(pools[i], replace(base, c_ver=float(c))).utility for i in ids]) for c in cvers]
        ax.plot(cvers, u, label=name, color=COLORS[name],
                lw=2.2 if name in (REFERENCE, "gate_test") else 1.3,
                ls="--" if name.endswith(("_repo", "_retry")) else "-")
    for regime, costs in REGIMES.items():
        ax.axvline(costs.c_ver, color="gray", lw=0.6, ls=":")
        ax.text(costs.c_ver + 1, ax.get_ylim()[1] * 0.95 if ax.get_ylim()[1] > 0 else 0, regime,
                fontsize=8, color="gray")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("C_ver  (C_gen=10, C_syn=1, C_test=2, R=100)")
    ax.set_ylabel("mean utility per problem")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("records", type=Path)
    p.add_argument("--title", default=None)
    args = p.parse_args()
    pools = load_pools(args.records)
    title = args.title or f"{args.records.parent.parent.name}/{args.records.parent.name}  ({len(pools)} problems)"
    plot_delta(pools, title, args.records.with_name("delta.png"))
    plot_cver_sweep(pools, title, args.records.with_name("cver_sweep.png"))
    print("wrote", args.records.with_name("delta.png"), args.records.with_name("cver_sweep.png"))


if __name__ == "__main__":
    main()

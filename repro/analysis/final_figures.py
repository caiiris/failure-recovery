"""Make paper figures from a saved final-evaluation summary, without model calls.

Run from the repository root:
  python -m repro.analysis.final_figures --summary <summary.json> --outdir <run>/plots

The input contains normalized ``rows`` and paired ``contrasts``. Confidence
intervals are read as saved; this module never treats episodes as independent or
computes a policy difference from two separate confidence intervals.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


DATASETS = ("humanevalcomm", "lcb_user")
DATASET_NAMES = {"humanevalcomm": "HumanEvalComm", "lcb_user": "LiveCodeBench (user subset)"}
POLICIES = ("submit_untested", "test_only", "fixed_retry", "fixed_resample",
            "fixed_escalation", "always_ask", "one_step_voi", "pomdp")
POLICY_NAMES = {
    "submit_untested": "Submit untested", "test_only": "Test only",
    "fixed_retry": "Fixed retry", "fixed_resample": "Fixed fresh attempt",
    "fixed_escalation": "Fixed escalation", "always_ask": "Always ask",
    "one_step_voi": "One-step VoI", "pomdp": "POMDP",
}
# Okabe-Ito colours, paired with distinct markers for monochrome printing.
COLOURS = ("#777777", "#56B4E9", "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#000000")
MARKERS = ("o", "s", "^", "v", "D", "P", "X", "*")
METRICS = ("correct_submitted", "utility", "action_cost", "n_debug", "n_resample", "n_ask")


def load_summary(path: Path) -> dict:
    """Reject incomplete plotting inputs instead of quietly drawing missing data."""
    summary = json.loads(path.read_text())
    if not isinstance(summary.get("metadata"), dict):
        raise ValueError("summary needs metadata describing sources and uncertainty")
    if not summary.get("rows"):
        raise ValueError("summary has no policy rows")
    seen = set()
    for row in summary["rows"]:
        key = tuple(row[k] for k in ("experiment", "dataset", "cohort", "policy", "give_up_penalty", "human_cost"))
        if key in seen:
            raise ValueError(f"duplicate policy row: {key}")
        seen.add(key)
        if row["n_problems"] < 1 or row["n_episodes"] < 1:
            raise ValueError(f"empty policy cohort: {key}")
        for metric in METRICS:
            interval = row["metrics"][metric]
            values = [interval[k] for k in ("mean", "lo", "hi")]
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
                raise ValueError(f"non-finite {metric} in {key}")
            if interval["lo"] > interval["hi"]:
                raise ValueError(f"reversed interval for {metric} in {key}")
    return summary


def select_rows(summary: dict, dataset: str, policies: tuple[str, ...], penalty=None) -> list[dict]:
    """Use the complete R5 cohort and one human-cost setting throughout a panel."""
    rows = [r for r in summary["rows"] if r["experiment"] == "R5" and r["cohort"] == "complete"
            and r["dataset"] == dataset and r["policy"] in policies
            and math.isclose(r["human_cost"], 1.3)
            and (penalty is None or math.isclose(r["give_up_penalty"], penalty))]
    if not rows:
        raise ValueError(f"no complete R5 rows for {dataset}, G={penalty}, human cost 1.3")
    expected = set(policies)
    for give_up in {r["give_up_penalty"] for r in rows}:
        present = {r["policy"] for r in rows if r["give_up_penalty"] == give_up}
        if present != expected:
            raise ValueError(f"missing policies for {dataset}, G={give_up}: {sorted(expected - present)}")
    return rows


def style_for(policy: str, policies: tuple[str, ...]) -> dict:
    index = POLICIES.index(policy) if policy in POLICIES else len(POLICIES) + policies.index(policy)
    return {"color": COLOURS[index % len(COLOURS)], "marker": MARKERS[index % len(MARKERS)],
            "markersize": 9 if policy == "pomdp" else 5,
            "label": POLICY_NAMES.get(policy, policy.replace("_", " "))}


def clean_axis(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="0.9", linewidth=0.6)
    axis.set_axisbelow(True)


def save_figure(figure, outdir: Path, name: str):
    for suffix in ("png", "pdf"):
        figure.savefig(outdir / f"{name}.{suffix}", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def cost_correctness(summary: dict, outdir: Path, policies: tuple[str, ...], penalty: float):
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 4.6), sharey=True)
    for axis, dataset in zip(axes, DATASETS):
        rows = select_rows(summary, dataset, policies, penalty)
        for policy in policies:
            row = next(r for r in rows if r["policy"] == policy)
            cost, correct = row["metrics"]["action_cost"], row["metrics"]["correct_submitted"]
            style = style_for(policy, policies)
            # Separate line segments also handle bootstrap intervals that exclude the mean.
            axis.plot([cost["lo"], cost["hi"]], [100 * correct["mean"]] * 2,
                      color=style["color"], linewidth=0.8, alpha=0.65)
            axis.plot([cost["mean"]] * 2, [100 * correct["lo"], 100 * correct["hi"]],
                      color=style["color"], linewidth=0.8, alpha=0.65)
            axis.plot(cost["mean"], 100 * correct["mean"], linestyle="none", markeredgewidth=0.5,
                      markeredgecolor="white", **style)
        axis.set_title(f"{DATASET_NAMES[dataset]}\n{rows[0]['n_problems']} problems")
        axis.set_xlabel("Mean action cost (utility units)")
        axis.set_xlim(left=-0.5)
        clean_axis(axis)
    axes[0].set_ylabel("Correct submissions (% of all episodes)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8)
    figure.suptitle(f"Correctness and action cost at give-up penalty G = {penalty:g}", fontsize=12)
    figure.tight_layout(rect=(0, 0.14, 1, 0.93))
    save_figure(figure, outdir, f"cost_correctness_g{penalty:g}")


def planner_advantage(summary: dict, outdir: Path):
    figure, axes = plt.subplots(1, 2, figsize=(8.2, 3.8), sharey=True)
    has_family = False
    for axis, dataset in zip(axes, DATASETS):
        rows = sorted([r for r in summary.get("contrasts", []) if r["experiment"] == "R5"
                       and r["dataset"] == dataset and r["metric"] == "utility"
                       and r["comparison"] == "pomdp - best_rule_crossfit"
                       and math.isclose(r["human_cost"], 1.3)], key=lambda r: r["give_up_penalty"])
        if not rows:
            raise ValueError(f"no paired primary utility contrasts for {dataset}")
        axis.axhline(0, color="0.5", linewidth=0.8, linestyle="--")
        for row in rows:
            x = row["give_up_penalty"]
            if "family_ci95" in row:
                family = row["family_ci95"]
                axis.plot([x, x], [family["lo"], family["hi"]], color="0.65", linewidth=1.1)
                has_family = True
            axis.plot([x, x], [row["lo"], row["hi"]], color="black", linewidth=3)
            axis.plot(x, row["mean"], "o", color="black", markersize=5)
        axis.set_xticks([r["give_up_penalty"] for r in rows])
        axis.set_xlabel("Give-up penalty G")
        axis.set_title(DATASET_NAMES[dataset])
        clean_axis(axis)
    axes[0].set_ylabel("POMDP − cross-fitted best rule\nMean utility difference")
    if has_family:
        family_size = sum(r.get("comparison") == "pomdp - best_rule_crossfit" and r.get("metric") == "utility"
                          for r in summary.get("contrasts", []))
        handles = [Line2D([0], [0], color="black", linewidth=3, label="Marginal 95% interval"),
                   Line2D([0], [0], color="0.65", linewidth=1.1,
                          label=f"95% family interval ({family_size} comparisons)")]
        figure.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8)
    figure.tight_layout(rect=(0, 0.08 if has_family else 0, 1, 1))
    save_figure(figure, outdir, "planner_advantage")


def recovery_actions(summary: dict, outdir: Path, policies: tuple[str, ...]):
    figure, axes = plt.subplots(2, 3, figsize=(10, 6), sharex=True, sharey=True)
    for axes_row, dataset in zip(axes, DATASETS):
        rows = select_rows(summary, dataset, policies)
        for axis, metric, title in zip(axes_row, ("n_debug", "n_resample", "n_ask"),
                                       ("Repairs", "Fresh attempts", "Help requests")):
            for policy in policies:
                group = sorted([r for r in rows if r["policy"] == policy], key=lambda r: r["give_up_penalty"])
                style = style_for(policy, policies)
                axis.plot([r["give_up_penalty"] for r in group],
                          [r["metrics"][metric]["mean"] for r in group], linewidth=0.9, **style)
                for row in group:
                    interval, x = row["metrics"][metric], row["give_up_penalty"]
                    axis.plot([x, x], [interval["lo"], interval["hi"]], color=style["color"],
                              linewidth=0.6, alpha=0.45)
            axis.set_xticks(sorted({r["give_up_penalty"] for r in rows}))
            axis.set_ylim(bottom=-0.03)
            axis.set_title(title)
            clean_axis(axis)
        axes_row[0].set_ylabel(f"{DATASET_NAMES[dataset]}\nMean actions per episode")
    for axis in axes[-1]:
        axis.set_xlabel("Give-up penalty G")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8)
    figure.tight_layout(rect=(0, 0.12, 1, 1))
    save_figure(figure, outdir, "recovery_actions")


def write_data(summary: dict, outdir: Path):
    """Keep the plotted numbers easy to inspect, including policies outside the main panels."""
    fields = ("experiment", "dataset", "cohort", "policy", "give_up_penalty", "human_cost", "n_problems", "n_episodes")
    metric_fields = [f"{metric}_{value}" for metric in METRICS for value in ("mean", "lo", "hi")]
    with (outdir / "figure_data.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*fields, *metric_fields])
        writer.writeheader()
        for row in summary["rows"]:
            flat = {field: row[field] for field in fields}
            flat.update({f"{metric}_{value}": row["metrics"][metric][value]
                         for metric in METRICS for value in ("mean", "lo", "hi")})
            writer.writerow(flat)


def make_figures(summary_path: Path, outdir: Path, policies=POLICIES, penalty=25.0):
    summary = load_summary(summary_path)
    outdir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                         "pdf.fonttype": 42, "ps.fonttype": 42}):
        cost_correctness(summary, outdir, policies, penalty)
        planner_advantage(summary, outdir)
        recovery_actions(summary, outdir, policies)
    write_data(summary, outdir)
    family_size = sum(row.get("comparison") == "pomdp - best_rule_crossfit" and row.get("metric") == "utility"
                      for row in summary.get("contrasts", []))
    family_note = (
        "Thin grey bars also show the saved Bonferroni percentile-bootstrap 95% family "
        f"intervals across {family_size} primary comparisons; thick black bars are marginal 95% intervals."
        if any("family_ci95" in row for row in summary.get("contrasts", []))
        else "The figure makes no multiple-testing adjustment.")
    captions = f"""# Figure captions

**Correctness and action cost (G = {penalty:g}).** R5 complete cohorts, human cost 1.3.
Each point is a policy's mean over problems; bars show the saved 95% bootstrap intervals
over problems. Correctness counts correct submissions among all episodes, including those
that give up. Action cost excludes the shared first attempt and terminal submit/give-up
charges. Coordinates are not jittered: policies with identical outcomes can overlap.
Displayed policies: {', '.join(POLICY_NAMES.get(p, p) for p in policies)}.

**Planner advantage.** Paired POMDP utility minus the best fixed rule chosen on other
folds, at each give-up penalty. Bars are saved paired problem-bootstrap intervals.
{family_note} An interval containing zero does not establish an advantage or equivalence.

**Recovery actions.** Mean repairs, fresh attempts, and help requests per episode by
give-up penalty on the same R5 complete cohorts. Bars show saved 95% problem-bootstrap
intervals. Connecting lines link evaluated cost settings; they do not interpolate
unobserved trajectories. Overlapping lines can represent identical policies.

The figures read only the normalized saved summary; they make no model calls, regrade
code, or estimate unobserved policy outcomes. All policy rows, including undisplayed
ablations, are retained in `figure_data.csv`. Source hashes and limitations remain in
the input summary metadata.
"""
    (outdir / "figure_captions.md").write_text(captions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--give-up", type=float, default=25.0)
    parser.add_argument("--policies", nargs="+", default=list(POLICIES))
    args = parser.parse_args()
    make_figures(args.summary, args.outdir, tuple(args.policies), args.give_up)


if __name__ == "__main__":
    main()

"""Plot exact recorded-rule repricing, never an optimized-planner regime map.

  python -m repro.analysis.measured_cost_figures --cost-dir <A20>/eval/cost_sweep \\
      --out <A20>/plots/fixed_rule_cost_sweep

All panels share a continuous color scale centered at zero. Axis coordinates
are the actual sampled submit/model costs. Color cells show point estimates;
anchor uncertainty intervals remain in the companion measured-cost JSONs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DATASETS = ("humanevalcomm", "lcb_user")
LABELS = {"humanevalcomm": "HumanEvalComm", "lcb_user": "LiveCodeBench user set"}


def panel_data(reports):
    """Validate equal complete cost grids before making the panels comparable."""
    if not reports or any(report.get("kind") != "recorded_fixed_rule_cost_sweep_v1" for report in reports):
        raise ValueError("Expected recorded fixed-rule cost sweep reports")
    if len({report["dataset"] for report in reports}) != len(reports):
        raise ValueError("Each dataset must occur once")
    reference, panels = None, []
    for report in reports:
        cells = report["grid"]
        verify = sorted({cell["verify_cost"] for cell in cells})
        model = sorted({cell["model_cost"] for cell in cells})
        penalties = sorted({cell["give_up_penalty"] for cell in cells})
        if not verify or not model or not penalties:
            raise ValueError("A cost grid cannot be empty")
        signature = (verify, model, penalties, report["fixed_costs"], report["cost_units"])
        if reference is None:
            reference = signature
        elif signature != reference:
            raise ValueError("Panel datasets must use identical grids, fixed costs, and units")
        indexed = {}
        for cell in cells:
            key = cell["give_up_penalty"], cell["model_cost"], cell["verify_cost"]
            if key in indexed:
                raise ValueError("Duplicate cost-grid cell")
            difference = cell["crossfit_best"]["mean_utility"] - cell["policies"]["test_only"]["mean_utility"]
            if not np.isfinite(difference):
                raise ValueError("Non-finite recorded mean utility")
            indexed[key] = difference
        expected = {(g, m, v) for g in penalties for m in model for v in verify}
        if set(indexed) != expected:
            raise ValueError("A panel has missing cost-grid cells")
        matrices = [np.array([[indexed[g, m, v] for v in verify] for m in model]) for g in penalties]
        panels.append({"dataset": report["dataset"], "n_problems": report["n_problems"], "matrices": matrices})
    limit = max(1e-9, max(float(np.abs(matrix).max()) for panel in panels for matrix in panel["matrices"]))
    return {"verify_costs": reference[0], "model_costs": reference[1], "penalties": reference[2],
            "panels": panels, "color_limit": limit}


def cell_edges(values):
    values = np.asarray(values, dtype=float)
    if len(values) == 1:
        return np.array([values[0] - .5, values[0] + .5])
    middle = (values[1:] + values[:-1]) / 2
    return np.r_[values[0] - (values[1] - values[0]) / 2, middle,
                 values[-1] + (values[-1] - values[-2]) / 2]


def make_figure(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    nrows, ncols = len(data["panels"]), len(data["penalties"])
    figure, axes = plt.subplots(nrows, ncols, figsize=(3.6*ncols + 1.0, 2.65*nrows + 1.2), squeeze=False)
    figure.subplots_adjust(left=.075, right=.875, bottom=.15, top=.80, hspace=.42, wspace=.20)
    norm = TwoSlopeNorm(vmin=-data["color_limit"], vcenter=0, vmax=data["color_limit"])
    x, y = data["verify_costs"], data["model_costs"]
    for row, panel in enumerate(data["panels"]):
        label = LABELS.get(panel["dataset"], panel["dataset"])
        for column, penalty in enumerate(data["penalties"]):
            ax = axes[row, column]
            matrix = panel["matrices"][column]
            mesh = ax.pcolormesh(cell_edges(x), cell_edges(y), matrix, cmap="RdBu", norm=norm, shading="flat")
            for iy, model_cost in enumerate(y):
                for ix, verify_cost in enumerate(x):
                    value = matrix[iy, ix]
                    text = "0.0" if abs(value) < .05 else f"{value:+.1f}"
                    ax.text(verify_cost, model_cost, text, ha="center", va="center", fontsize=8,
                            color="white" if abs(value) > .6*data["color_limit"] else "black")
            ax.set_title(f"{label}, G = {penalty:g}", fontsize=9.5, pad=8)
            ax.set_xticks(x, [f"{value:g}" for value in x])
            ax.set_yticks(y, [f"{value:g}" for value in y])
            ax.tick_params(labelsize=8)
            if row == nrows-1:
                ax.set_xlabel("Submit cost (points)", fontsize=9)
            if column == 0:
                ax.set_ylabel("Model call cost (points)", fontsize=9)
    color_axes = figure.add_axes([.905, .18, .016, .59])
    bar = figure.colorbar(mesh, cax=color_axes)
    bar.set_label("Selected rule minus test-only mean utility (points)", fontsize=9)
    bar.ax.tick_params(labelsize=8)
    figure.suptitle("Recorded fixed rules: point estimates\nCross-fitted rule selection versus test only", fontsize=13, y=.965)
    cohorts = "; ".join(f"{LABELS.get(panel['dataset'],panel['dataset'])}: {panel['n_problems']} problems" for panel in data["panels"])
    figure.text(.075, .055, cohorts, fontsize=8)
    figure.text(.075, .025, "Fixed action sequences repriced; no new planner runs. Shared color scale; uncertainty is not shown in these exploratory cells.", fontsize=8)
    return figure


def render(cost_dir, output):
    cost_dir, output = Path(cost_dir), Path(output)
    reports = [json.loads((cost_dir/f"measured_costs_{dataset}.json").read_text()) for dataset in DATASETS]
    data = panel_data(reports)
    png, pdf = output.with_suffix(".png"), output.with_suffix(".pdf")
    if png.exists() or pdf.exists():
        raise FileExistsError("Use a new figure prefix; cost-sweep figures are not overwritten")
    figure = make_figure(data)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(png, dpi=220)
    figure.savefig(pdf)
    import matplotlib.pyplot as plt
    plt.close(figure)
    return png, pdf


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cost-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New PNG/PDF filename prefix")
    args = parser.parse_args()
    try:
        paths = render(args.cost_dir, args.out)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, "Cost-sweep figure failed: " + str(error) + "\n")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()

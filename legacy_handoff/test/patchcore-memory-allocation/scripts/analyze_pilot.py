"""Build paired pilot tables, oracle gaps and budget-D frontier plots."""

import argparse
import json
from pathlib import Path

import numpy as np

from patchcore_budget.analysis import build_study_report


def plot_frontiers(output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    candidates = json.loads((output / "candidate_metrics.json").read_text())
    categories = sorted({r["category"] for r in candidates})
    fig, axes = plt.subplots(
        1, len(categories), figsize=(max(7, 4 * len(categories)), 3.8), squeeze=False
    )
    for axis, category in zip(axes[0], categories, strict=True):
        rows = [
            r
            for r in candidates
            if r["category"] == category and r["variant"] == "pca" and r["selector_candidate"]
        ]
        dims = sorted({r["dimension"] for r in rows})
        budgets = sorted({r["budget_bytes"] for r in rows})
        values = np.full((len(budgets), len(dims)), np.nan)
        for i, budget in enumerate(budgets):
            for j, dim in enumerate(dims):
                group = [r for r in rows if r["budget_bytes"] == budget and r["dimension"] == dim]
                scores = [r["aupro_0_3"] for r in group if r["aupro_0_3"] is not None]
                if scores:
                    values[i, j] = np.mean(scores)
                if group:
                    axis.text(
                        j,
                        i,
                        f"{values[i, j]:.3f}\nN={group[0]['bank_count']}",
                        ha="center",
                        va="center",
                        color="white" if values[i, j] > 0.6 else "black",
                        fontsize=9,
                    )
        heat = axis.imshow(values, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
        axis.set_xticks(range(len(dims)), dims)
        axis.set_yticks(range(len(budgets)), [f"{b // 1024}" for b in budgets])
        axis.set_xlabel("Descriptor dimension D")
        axis.set_ylabel("Budget (KiB)")
        axis.set_title(category)
    fig.colorbar(heat, ax=list(axes[0]), label="AUPRO (mean over algorithm seeds)", fraction=0.025)
    fig.suptitle("PCA budget-D frontier\nN is the largest feasible bank under each budget")
    fig.subplots_adjust(left=0.06, right=0.89, top=0.8, bottom=0.17, wspace=0.32)
    fig.savefig(output / "budget_dimension_frontier.png", dpi=180)
    fig.savefig(output / "budget_dimension_frontier.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(
        2, len(categories), figsize=(max(7, 4 * len(categories)), 6), squeeze=False
    )
    for column, category in enumerate(categories):
        rows = [
            r
            for r in candidates
            if r["category"] == category and r["variant"] == "pca" and r["selector_candidate"]
        ]
        dims = sorted({r["dimension"] for r in rows})
        for budget in sorted({r["budget_bytes"] for r in rows}):
            for row_index, metric in ((0, "joint"), (1, "aupro_0_3")):
                groups = [
                    [
                        r[metric]
                        for r in rows
                        if r["dimension"] == dim
                        and r["budget_bytes"] == budget
                        and r[metric] is not None
                    ]
                    for dim in dims
                ]
                means = [np.mean(group) if group else np.nan for group in groups]
                deviations = [np.std(group, ddof=1) if len(group) > 1 else 0 for group in groups]
                axis = axes[row_index, column]
                axis.plot(dims, means, marker="o", label=f"{budget // 1024} KiB")
                axis.fill_between(
                    dims, np.array(means) - deviations, np.array(means) + deviations, alpha=0.15
                )
                axis.set_xticks(dims)
                axis.set_xlabel("Descriptor dimension D")
                axis.set_ylabel(
                    "Calibration loss (lower is better)"
                    if row_index == 0
                    else "Test AUPRO (higher is better)"
                )
                axis.grid(alpha=0.25)
        axes[0, column].set_title(category)
        axes[0, column].legend()
    fig.suptitle(
        "Calibration proxy versus test quality\nMean +/- algorithm-seed SD; post-hoc diagnostics"
    )
    fig.tight_layout()
    fig.savefig(output / "calibration_quality_diagnostics.png", dpi=180)
    fig.savefig(output / "calibration_quality_diagnostics.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    build_study_report(args.runs, args.out)
    if args.plots:
        plot_frontiers(args.out)
    print(f"Pilot analysis saved: {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Create one combined figure for a single dataset/k combination and several b values.

Each row corresponds to one b value.
The three columns reproduce the three plots from plots_for_paper.py:
  1. Relative cost ratio over timesteps + number of points
  2. Distribution of relative cost ratios
  3. Percentage of budget used

The b value is shown once per row on the left, rotated by 90 degrees.
Only one global legend is shown at the top.

Example:
    python plot_b_values_stacked.py \
        --dataset wildfirejune \
        --k 10 \
        --timesteps 50 \
        --b_values 0.0 0.1 0.5 1.0
"""

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from result_files import budget_label, find_csv, method_names, reference_label


PALETTE = {
    "form": "#1f77b4",
    "hist_form": "#7fb3d9",
    "fid": "#ff7f0e",
    "hist_fid": "#ffbb78",
    "opt_fid": "#2ca02c",
    "opt_mc": "#d62728",
}

LINESTYLES = {
    "baseline_heuristic": "-",
    "form": "-",
    "hist_form": "--",
    "fid": "-",
    "hist_fid": "--",
    "opt_fid": "-",
    "opt_mc": "-",
}

METHODS_TO_PLOT = ["hist_form", "form", "hist_fid", "fid"]

METHOD_NAMES = {
    "form": "FORM",
    "hist_form": "HIST FORM",
    "fid": "FID",
    "hist_fid": "HIST FID",
    "opt_fid": "OPT FID",
    "opt_mc": "OPT MC",
}

NON_HIST_METHODS = ["form", "fid"]

# The figure is drawn at the size it is printed (full text width of the paper), so that the
# font sizes below are the printed sizes in pt.
FIG_WIDTH = 6.0  # inches (text width of the arxiv version)
ROW_HEIGHT = 1.35  # inches per b value
LINE_WIDTH = 1.0

DATASET_NAMES = {
    "wildfire": "Wildfire Dataset",
    "uber": "Uber Dataset",
    "twitter": "Twitter Dataset",
    "online_retail": "Online Retail Dataset",
    "household_power": "Household Power Dataset",
}


def load_dataframes(
    results_dir, dataset, k, timesteps, heuristics, b_values, num_kernels=None, opt=False
):
    dataframes = {}

    for b in b_values:
        path = find_csv(
            Path(results_dir) / dataset,
            dataset,
            k,
            timesteps,
            heuristics,
            b,
            num_kernels,
            opt,
        )

        if path is None:
            raise FileNotFoundError(
                f"Missing CSV for {dataset}, k={k}, b={b}, opt={opt} in {results_dir}"
            )

        df = pd.read_csv(path)

        if df.empty:
            raise ValueError(f"CSV is empty: {path}")

        dataframes[b] = df

    return dataframes


def plot_row(ax1, ax2, ax3, df, b, show_left_ratio_axis, show_right_points_axis):
    names = method_names(METHOD_NAMES, df)
    # ============================================================
    # Plot 1: Relative cost ratio over timesteps
    # ============================================================
    ax1.axhline(
        y=1.0,
        color="black",
        linestyle=":",
        linewidth=LINE_WIDTH,
        alpha=0.7,
        label=reference_label(df),
    )

    for method in METHODS_TO_PLOT:
        method_data = df[df["method"] == method].sort_values("timestep")

        if not method_data.empty and "relative_cost_ratio" in df.columns:
            ax1.plot(
                method_data["timestep"],
                method_data["relative_cost_ratio"],
                label=names[method],
                color=PALETTE.get(method, "gray"),
                linestyle=LINESTYLES.get(method, "-"),
                linewidth=LINE_WIDTH,
            )

    ax1.set_xlabel("Time step")
    ax1.set_title("Cost ratio over time")
    ax1.grid(True, alpha=0.3)

    if show_left_ratio_axis:
        ax1.set_ylabel("Cost ratio")
    else:
        ax1.tick_params(axis="y", left=False, labelleft=False)

    # Add number of points on secondary right axis.
    points_data = None

    for method in NON_HIST_METHODS:
        method_data = df[df["method"] == method].sort_values("timestep")

        if not method_data.empty and "num_points" in method_data.columns:
            points_data = method_data
            break

    if points_data is not None:
        ax1_right = ax1.twinx()

        ax1_right.plot(
            points_data["timestep"],
            points_data["num_points"],
            color="gray",
            linestyle=":",
            linewidth=LINE_WIDTH,
            alpha=0.7,
            label="Number of points",
        )

        if show_right_points_axis:
            ax1_right.set_ylabel("Points")
        else:
            ax1_right.tick_params(
                axis="y",
                right=False,
                labelright=False,
            )

        ax1_right.grid(False)

    # ============================================================
    # Plot 2: Distribution of relative costs
    # ============================================================
    if "relative_cost_ratio" in df.columns:
        method_ratios = (
            df.groupby("method")["relative_cost_ratio"]
            .apply(list)
            .to_dict()
        )

        box_data = []
        box_labels = []
        box_colors = []

        for method in METHODS_TO_PLOT:
            if method in method_ratios:
                ratios = [
                    r
                    for r in method_ratios[method]
                    if pd.notna(r) and np.isfinite(r)
                ]

                if ratios:
                    box_data.append(ratios)
                    box_labels.append(names[method])
                    box_colors.append(PALETTE.get(method, "gray"))

        bp = ax2.boxplot(
            box_data,
            tick_labels=box_labels,
            patch_artist=True,
            widths=0.6,
            flierprops={"markersize": 2},
            boxprops={"linewidth": 0.6},
            whiskerprops={"linewidth": 0.6},
            capprops={"linewidth": 0.6},
            medianprops={"linewidth": 0.8},
        )

        for patch, color in zip(bp["boxes"], box_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)

        ax2.axhline(
            y=1.0,
            color="black",
            linestyle="--",
            linewidth=LINE_WIDTH,
            alpha=0.7,
        )

        ax2.set_ylabel("Cost ratio")
        ax2.set_title("Distribution of cost ratios")
        ax2.grid(True, alpha=0.3, axis="y")
        ax2.set_xticklabels(
            box_labels,
            rotation=45,
            ha="right",
            rotation_mode="anchor",
        )

    # ============================================================
    # Plot 3: Distribution of budget used (violin plot, FORM vs FID)
    # ============================================================
    # A time-series line here jumps sharply between values because
    # percentage_used only takes on a couple of distinct levels across
    # timesteps, which straight interpolated lines make look misleading.
    # A violin instead shows the full distribution of values per method,
    # which is a more honest representation of "mostly at X%, sometimes Y%".
    violin_data = []
    violin_labels = []
    violin_colors = []

    for method in NON_HIST_METHODS:
        method_data = df[df["method"] == method].sort_values("timestep")

        if (
            not method_data.empty
            and "b_abs_used" in df.columns
            and "num_points" in df.columns
        ):
            percentage_used = (
                method_data["b_abs_used"]
                / method_data["num_points"]
            )
            percentage_used = percentage_used[np.isfinite(percentage_used)]

            if not percentage_used.empty:
                violin_data.append(percentage_used.values)
                violin_labels.append(names[method])
                violin_colors.append(PALETTE.get(method, "gray"))

    if violin_data:
        parts = ax3.violinplot(
            violin_data,
            showmeans=True,
            showextrema=True,
        )

        for body, color in zip(parts["bodies"], violin_colors):
            body.set_facecolor(color)
            body.set_alpha(0.6)
            body.set_edgecolor("black")
            body.set_linewidth(0.5)

        for key in ("cmeans", "cmaxes", "cmins", "cbars"):
            if key in parts:
                parts[key].set_color("black")
                parts[key].set_alpha(0.7)
                parts[key].set_linewidth(0.6)

        ax3.set_xticks(range(1, len(violin_labels) + 1))
        ax3.set_xticklabels(
            violin_labels,
            rotation=30,
            ha="right",
            rotation_mode="anchor",
        )

    ax3.set_title(f"Budget used (at most {budget_label(b)})")
    ax3.set_ylabel("Fraction of points")
    ax3.set_ylim(0, 1.05 * b if b > 0 else 0.01)
    ax3.grid(True, alpha=0.3, axis="y")


def main():
    global ROW_HEIGHT
    parser = argparse.ArgumentParser(
        description=(
            "Create stacked rows of the three paper plots "
            "for several b values."
        )
    )

    parser.add_argument(
        "--dataset",
        required=True,
        help="Dataset identifier.",
    )
    parser.add_argument(
        "--k",
        required=True,
        type=int,
        help="Number of clusters.",
    )
    parser.add_argument(
        "--timesteps",
        required=True,
        type=int,
        help="Number of timesteps.",
    )
    parser.add_argument(
        "--num_kernels",
        default=None,
        type=int,
        help="Kernel/job count included in the input CSV filenames (default: any).",
    )
    parser.add_argument(
        "--b_values",
        nargs="+",
        required=True,
        type=float,
        help="List of b values, e.g. 0.0 0.1 0.5 1.0",
    )
    parser.add_argument(
        "--heuristic",
        nargs="+",
        default=["kmedianppwpost"],
        help="Baselines in order of preference.",
    )
    parser.add_argument(
        "--opt",
        action="store_true",
        help="Read the results of --opt runs and also show OPT FID and OPT MC.",
    )
    parser.add_argument(
        "--results_dir",
        default="results/propagation",
    )
    parser.add_argument(
        "--output_dir",
        default="plots/paper",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Titles only in the first row and x tick labels only in the last row (appendix figures).",
    )
    parser.add_argument(
        "--row_height",
        type=float,
        default=ROW_HEIGHT,
        help="Height of one b row in inches (default: %(default)s).",
    )

    args = parser.parse_args()
    ROW_HEIGHT = args.row_height

    if args.opt:
        METHODS_TO_PLOT[:] = ["hist_form", "form", "opt_mc", "hist_fid", "fid", "opt_fid"]
        NON_HIST_METHODS.extend(["opt_fid", "opt_mc"])

    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 7.5,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 7,
            "axes.linewidth": 0.6,
            "grid.linewidth": 0.4,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.pad": 1.5,
            "ytick.major.pad": 1.5,
            "axes.titlepad": 3,
            "axes.labelpad": 2,
        }
    )

    dataframes = load_dataframes(
        results_dir=args.results_dir,
        dataset=args.dataset,
        k=args.k,
        timesteps=args.timesteps,
        heuristics=args.heuristic,
        num_kernels=args.num_kernels,
        b_values=args.b_values,
        opt=args.opt,
    )

    n_rows = len(args.b_values)

    fig, axes = plt.subplots(
        n_rows,
        3,
        figsize=(FIG_WIDTH, ROW_HEIGHT * n_rows + 0.4),
        squeeze=False,
    )

    for row_idx, b in enumerate(args.b_values):
        plot_row(
            axes[row_idx, 0],
            axes[row_idx, 1],
            axes[row_idx, 2],
            dataframes[b],
            b,
            show_left_ratio_axis=True,
            show_right_points_axis=True,
        )

    if args.compact:
        # All rows share the x axes, so label them once: titles on top, ticks at the bottom.
        for row_idx in range(n_rows):
            for col_idx in range(3):
                ax = axes[row_idx, col_idx]
                if row_idx > 0:
                    ax.set_title("")
                if row_idx < n_rows - 1:
                    ax.set_xlabel("")
                    ax.tick_params(axis="x", labelbottom=False)
        axes[0, 2].set_title("Budget used")

    # Single global legend at the very top.
    handles, labels = axes[0, 0].get_legend_handles_labels()

    # Add the number-of-points line to the global legend manually.
    from matplotlib.lines import Line2D

    handles.append(
        Line2D(
            [0],
            [0],
            color="gray",
            linestyle=":",
            linewidth=LINE_WIDTH,
            alpha=0.7,
        )
    )
    labels.append("Number of points")

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(labels) if args.compact else (len(labels) + 1) // 2,
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
        handlelength=1.5 if args.compact else 1.8,
        columnspacing=0.8 if args.compact else 1.2,
    )

    dataset_title = DATASET_NAMES.get(
        args.dataset,
        args.dataset,
    )

    plt.subplots_adjust(
        left=0.09,
        right=0.99,
        bottom=0.05,
        top=0.97,
        hspace=0.25 if args.compact else 0.75,
        wspace=0.6,
    )

    # Add each b value once on the far left of its row.
    for row_idx, b in enumerate(args.b_values):
        row_box = axes[row_idx, 0].get_position()
        y_center = (row_box.y0 + row_box.y1) / 2

        fig.text(
            0.005,
            y_center,
            f"$b = {budget_label(b)}$",
            rotation=90,
            ha="center",
            va="center",
            fontsize=8,
        )


    os.makedirs(args.output_dir, exist_ok=True)

    b_suffix = "_".join(str(b) for b in args.b_values)

    output_path = (
        Path(args.output_dir)
        / (
            f"stacked_{args.dataset}_"
            f"k{args.k}_t{args.timesteps}_"
            f"b{b_suffix}.png"
        )
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    print(f"Plot saved to: {output_path}")
    plt.close()


if __name__ == "__main__":
    main()
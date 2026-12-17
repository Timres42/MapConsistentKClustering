#!/usr/bin/env python3
"""
Create a multi-row figure for several (dataset, k) combinations.

Each row corresponds to one (dataset, k) combination.
Each row contains three plots for b = 0.0, 0.1, and 0.5.

Example:
    python plot_all_datasets_all_k_values.py \
        --datasets wildfirejune uber4hmerged \
        --k_values 3 5 10 \
        --timesteps 50

This creates rows in this order:
    (wildfirejune, 3)
    (wildfirejune, 5)
    (wildfirejune, 10)
    (uber4hmerged, 3)
    (uber4hmerged, 5)
    (uber4hmerged, 10)

Pairwise mode:
    Pass --pairwise to instead pair --datasets and --k_values element-wise
    (row i = datasets[i] with k_values[i]). --datasets and --k_values must
    then have the same length.

    python plot_all_datasets_all_k_values.py \
        --pairwise \
        --datasets wildfirejune uber4hmerged \
        --k_values 5 10 \
        --timesteps 50

    This creates rows in this order:
        (wildfirejune, 5)
        (uber4hmerged, 10)

    --global_y_min / --global_y_max also accept either a single value
    (applied to every row) or one value per row, e.g.:
        --global_y_min 0.8 0.9   # row 0 uses 0.8, row 1 uses 0.9

--b_values selects the columns (default 0.0 0.1 0.5). --y_cap cuts the y-axis of each row at
the given value (one value, or one per row), so that single spikes do not flatten the
differences near 1; lines above it leave the panel.
"""

import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from result_files import budget_label, find_csv, method_names, reference_label

B_FRACTIONS: Tuple[float, ...] = (0.0, 0.1, 0.5)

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
NON_HIST_METHODS = ["form", "fid"]
METHODS_TO_NAMES = {"form": "FORM", "hist_form": "HIST FORM", "fid": "FID", "hist_fid": "HIST FID",
                    "opt_fid": "OPT FID", "opt_mc": "OPT MC"}

DATASET_NAMES = {
    "wildfire": "Wildfire",
    "uber": "Uber",
    "twitter": "Twitter",
    "online_retail": "OnlineRetail",
    "household_power": "PowerConsumption",
}

# The figure is drawn at the size it is printed (text width of the arxiv version), so that the
# font sizes are the printed sizes in pt.
FIG_WIDTH = 6.0  # inches
ROW_HEIGHT = 1.6  # inches per (dataset, k) row
LINE_WIDTH = 1.0
PRINT_STYLE = {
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

# Layout constants used both for subplots_adjust and for row-title placement.
# Keeping these as named constants (instead of calling subplots_adjust after
# the titles are placed) is what keeps the row titles aligned with their rows.
FIG_LEFT = 0.12  # reserve horizontal room for the rotated row labels
FIG_RIGHT = 0.91  # reserve room for the axis with the number of points
FIG_HSPACE = 0.6
FIG_WSPACE = 0.08
ROW_TITLE_OFFSET = 0.075  # horizontal gap between a row's left axis and its rotated label


def load_dataframes(
    results_dir: str,
    dataset: str,
    k: int,
    timesteps: int,
    heuristics: List[str],
    num_kernels: Optional[int] = None,
    opt: bool = False,
    b_values: Tuple[float, ...] = B_FRACTIONS,
) -> Dict[float, pd.DataFrame]:
    dataframes: Dict[float, pd.DataFrame] = {}

    for b in b_values:
        csv_path = find_csv(
            Path(results_dir) / dataset, dataset, k, timesteps, heuristics, b, num_kernels, opt
        )

        if csv_path is None:
            raise FileNotFoundError(
                f"Missing CSV for dataset={dataset}, k={k}, b={b}, opt={opt} in {results_dir}"
            )

        df = pd.read_csv(csv_path)

        if df.empty:
            raise ValueError(f"CSV is empty: {csv_path}")

        if "relative_cost_ratio" not in df.columns:
            raise ValueError(f"'relative_cost_ratio' column missing from: {csv_path}")

        dataframes[b] = df

    return dataframes


def compute_shared_y_limits(dataframes: Dict[float, pd.DataFrame]) -> Tuple[float, float]:
    """
    Compute y limits using only:
      - b != 0.0
      - the non-historical methods
    """
    values = []

    for b, df in dataframes.items():
        if b == 0.0:
            continue

        filtered = df[df["method"].isin(NON_HIST_METHODS)]
        ratios = filtered["relative_cost_ratio"].dropna()

        if not ratios.empty:
            values.append(ratios)

    if not values:
        raise ValueError("No valid relative_cost_ratio values found for b != 0.0 and the non-historical methods.")

    all_values = pd.concat(values, ignore_index=True)

    y_min = float(all_values.min())
    y_max = float(all_values.max())

    span = y_max - y_min
    padding = 0.05 * span if span > 0 else (0.05 * abs(y_max) if y_max != 0 else 0.05)

    return y_min - padding, y_max + padding


def plot_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    b: float,
    y_min: float,
    y_max: float,
    show_left_axis: bool = False,
    show_right_axis: bool = False,
) -> None:
    ax.axhline(
        y=1.0,
        color="black",
        linestyle=":",
        linewidth=LINE_WIDTH,
        alpha=0.7,
        label=reference_label(df),
    )

    for method in METHODS_TO_PLOT:
        method_data = df[df["method"] == method].sort_values("timestep")

        if method_data.empty:
            continue

        # BUG FIX: the method's display name must be passed as `label=`, not as
        # a positional argument. Positionally, matplotlib's `Axes.plot` treats
        # the third argument as a style/format string (e.g. "-o", "r--"), so
        # passing "FORM" / "HIST FORM" there is invalid and breaks the legend.
        ax.plot(
            method_data["timestep"],
            method_data["relative_cost_ratio"],
            label=method_names(METHODS_TO_NAMES, df)[method],
            color=PALETTE.get(method, "gray"),
            linestyle=LINESTYLES.get(method, "-"),
            linewidth=LINE_WIDTH,
            # FORM on top, so that it stays visible where it coincides with OPT MC.
            zorder=3 if method == "form" else 2,
        )

    ax.set_xlabel("Time step")
    ax.set_title(f"$b = {budget_label(b)}$")
    ax.set_ylim(y_min, y_max)
    ax.grid(True, alpha=0.3)

    if show_left_axis:
        ax.set_ylabel("Cost ratio")
    else:
        ax.tick_params(axis="y", left=False, labelleft=False)

    points_data = None

    for method in NON_HIST_METHODS:
        method_data = df[df["method"] == method].sort_values("timestep")

        if not method_data.empty and "num_points" in method_data.columns:
            points_data = method_data
            break

    if points_data is not None:
        ax_points = ax.twinx()

        ax_points.plot(
            points_data["timestep"],
            points_data["num_points"],
            label="Number of points",
            color="gray",
            linestyle=":",
            linewidth=LINE_WIDTH,
            alpha=0.7,
        )

        if show_right_axis:
            ax_points.set_ylabel("Points")
        else:
            ax_points.tick_params(axis="y", right=False, labelright=False)

        ax_points.grid(False)


def add_row_title(fig: plt.Figure, axes: "plt.Axes", row_idx: int, text: str,
                  offset: float = ROW_TITLE_OFFSET) -> None:
    """
    Place a title to the LEFT of a row of subplots, rotated 90 degrees
    (like a seaborn FacetGrid row label).

    Must be called AFTER fig.subplots_adjust(...) has been applied, since
    ax.get_position() reflects whatever layout is currently active. Calling
    this before subplots_adjust (as the original script did) bakes in stale
    axis positions, which is why the row titles ended up misaligned once the
    final hspace/top adjustment was applied.
    """
    left_bbox = axes[row_idx, 0].get_position()

    # Vertically center the label on the row's own y-span.
    row_title_y = (left_bbox.y0 + left_bbox.y1) / 2

    # Anchor x just to the left of the row's leftmost axis (which already
    # has y-axis tick labels / "Relative cost ratio" on it).
    row_title_x = left_bbox.x0 - offset

    fig.text(
        row_title_x,
        row_title_y,
        text,
        ha="center",
        va="center",
        rotation=90,
        fontsize=7.5,
    )


def build_combined_legend(fig: plt.Figure, axes, rows: int = 1) -> None:
    """
    Collect legend entries from BOTH the primary axis and the twin (num_points)
    axis of the top-left panel, de-duplicating by label. The original script
    only pulled handles from axes[0, 0], which misses the "Number of Datapoints"
    line living on the twinx axis.
    """
    handles, labels = axes[0, 0].get_legend_handles_labels()

    for child in axes[0, 0].figure.axes:
        if child is axes[0, 0]:
            continue
        # twinx axes share the same position as their parent; a cheap way to
        # find "the twin of axes[0,0]" is to check for matching bounding box.
        if child.bbox.bounds == axes[0, 0].bbox.bounds and child is not axes[0, 0]:
            extra_handles, extra_labels = child.get_legend_handles_labels()
            for h, l in zip(extra_handles, extra_labels):
                if l not in labels:
                    handles.append(h)
                    labels.append(l)
            break

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=-(-len(labels) // rows),
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
        handlelength=1.8,
        columnspacing=1.2,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create rows of three side-by-side relative-cost plots for multiple dataset/k combinations."
    )

    parser.add_argument(
        "--datasets",
        nargs="+",
        required=True,
        help="Dataset names. In pairwise mode, one per row; otherwise combined with every k value.",
    )
    parser.add_argument(
        "--k_values",
        nargs="+",
        required=True,
        type=int,
        help="k values. In pairwise mode, one per row (must match --datasets length); otherwise combined with every dataset.",
    )
    parser.add_argument(
        "--pairwise",
        action="store_true",
        help=(
            "Pair --datasets and --k_values element-wise instead of taking their cartesian "
            "product: row i uses datasets[i] with k_values[i]. Requires --datasets and "
            "--k_values to have the same length."
        ),
    )
    parser.add_argument("--timesteps", required=True, type=int)
    parser.add_argument("--num_kernels", default=None, type=int)
    parser.add_argument("--heuristic", nargs="+", default=["kmedianppwpost"],
                        help="Baselines in order of preference.")
    parser.add_argument("--opt", action="store_true",
                        help="Read the results of --opt runs and also show OPT FID and OPT MC.")
    parser.add_argument("--results_dir", default="results/propagation")
    parser.add_argument("--output_dir", default="plots/paper")
    parser.add_argument(
        "--global_y_min",
        type=float,
        nargs="+",
        default=[1.0],
        help="Either a single value applied to every row, or one value per row (must match the number of rows).",
    )
    parser.add_argument(
        "--global_y_max",
        type=float,
        nargs="+",
        default=[1.0],
        help="Either a single value applied to every row, or one value per row (must match the number of rows).",
    )
    parser.add_argument("--b_values", type=float, nargs="+", default=list(B_FRACTIONS),
                        help="Budgets shown as columns.")
    parser.add_argument(
        "--y_cap",
        type=float,
        nargs="+",
        default=None,
        help="Upper end of the y-axis: a single value for every row, or one value per row. "
             "Overrides the upper limit computed from the data and --global_y_max.",
    )

    args = parser.parse_args()

    if args.opt:
        METHODS_TO_PLOT[:] = ["hist_form", "form", "opt_mc", "hist_fid", "fid", "opt_fid"]
        NON_HIST_METHODS.extend(["opt_fid", "opt_mc"])

    if args.pairwise:
        if len(args.datasets) != len(args.k_values):
            parser.error(
                f"--pairwise requires --datasets and --k_values to have the same length "
                f"(got {len(args.datasets)} datasets and {len(args.k_values)} k values)."
            )
        # Element-wise pairing: row i is (datasets[i], k_values[i]).
        combinations: List[Tuple[str, int]] = list(zip(args.datasets, args.k_values))
    else:
        # Cartesian product in dataset-first order:
        # all k values for the first dataset, then all k values for the next dataset.
        combinations = [(dataset, k) for dataset in args.datasets for k in args.k_values]

    n_rows = len(combinations)

    def _resolve_per_row(values: List[float], name: str) -> List[float]:
        """Broadcast a single value to every row, or validate a per-row list."""
        if len(values) == 1:
            return values * n_rows
        if len(values) != n_rows:
            parser.error(
                f"--{name} must be either a single value or provide exactly one value per "
                f"row ({n_rows} rows), got {len(values)} values."
            )
        return values

    global_y_min_per_row = _resolve_per_row(args.global_y_min, "global_y_min")
    global_y_max_per_row = _resolve_per_row(args.global_y_max, "global_y_max")
    y_cap_per_row = _resolve_per_row(args.y_cap, "y_cap") if args.y_cap else [None] * n_rows
    b_values = tuple(args.b_values)
    n_cols = len(b_values)

    sns.set_theme(style="whitegrid")
    plt.rcParams.update(PRINT_STYLE)

    # Load all data first, so a missing/broken CSV fails fast before any plotting work.
    all_data = {
        (dataset, k): load_dataframes(
            args.results_dir,
            dataset,
            k,
            args.timesteps,
            args.heuristic,
            args.num_kernels,
            args.opt,
            b_values,
        )
        for dataset, k in combinations
    }

    # One row per (dataset, k), one column per b value.
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(FIG_WIDTH, ROW_HEIGHT * n_rows + 0.3),
                             squeeze=False)

    for row_idx, (dataset, k) in enumerate(combinations):
        dataframes = all_data[(dataset, k)]

        # Each row gets its own y-range.
        y_min, y_max = compute_shared_y_limits(dataframes)
        y_min = min(y_min, global_y_min_per_row[row_idx])
        y_max = max(y_max, global_y_max_per_row[row_idx])
        if y_cap_per_row[row_idx] is not None:
            y_max = y_cap_per_row[row_idx]

        for col_idx, b in enumerate(b_values):
            plot_panel(
                ax=axes[row_idx, col_idx],
                df=dataframes[b],
                b=b,
                y_min=y_min,
                y_max=y_max,
                show_left_axis=(col_idx == 0),
                show_right_axis=(col_idx == n_cols - 1),
            )

    # Apply the final layout BEFORE computing any row-title positions, so
    # get_position() reflects where the rows actually end up.
    # The legend sits above the panels in two lines.
    plt.subplots_adjust(top=0.97, bottom=0.03 + 0.1 / n_rows, left=FIG_LEFT, right=FIG_RIGHT,
                        hspace=FIG_HSPACE, wspace=FIG_WSPACE)

    for row_idx, (dataset, k) in enumerate(combinations):
        dataset_title = DATASET_NAMES.get(dataset, dataset)
        add_row_title(fig, axes, row_idx, f"{dataset_title}, $k = {k}$", ROW_TITLE_OFFSET)

    build_combined_legend(fig, axes, rows=2)

    os.makedirs(args.output_dir, exist_ok=True)

    combination_suffix = "_".join(f"{dataset}-k{k}" for dataset, k in combinations)
    b_suffix = "" if b_values == B_FRACTIONS else "_b" + "_".join(f"{b:g}" for b in b_values)
    output_path = Path(args.output_dir) / f"combined_{combination_suffix}_t{args.timesteps}{b_suffix}.png"

    plt.savefig(output_path, dpi=300, bbox_inches="tight")

    print(f"Plot saved to: {output_path}")
    plt.close()


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""Main results table of the paper: one column per budget b, one block of rows per claim, each
block computed in the setting that answers its claim.

  The budget pays off       separate instances, optimal baseline
  The effect of f           shared instances, optimal baseline
  Distance to the optimum   shared instances, kmedianppwpost baseline
  Running time              shared instances, kmedianppwpost baseline

Rows that need no exact solution show two values: over all heuristic runs (FORM and FID,
results in no_opt/ and opt/) and, in parentheses, over the runs with exact solutions (opt/)
only. Rows with OPT MC or OPT FID use the runs with exact solutions.

Timestep 1 (no history yet) is left out; ties use a relative tolerance of 1e-9.

python plots/scripts/results_table.py --root results --output results/results_table.tex
"""

import argparse
import re
from pathlib import Path

import pandas as pd

TOL = 1e-9
B_VALUES = [0.0, 0.01, 0.1, 0.5, 1.0]
KEY = ["dataset", "k", "b", "timestep"]
FILE_PATTERN = re.compile(r"_k(\d+)_kernels\d+_base-.+_b([\d.]+)(_opt)?\.csv$")
SETTING_NAMES = {
    "separate_optimal": "separate instances, optimal \\baseline",
    "shared_optimal": "shared instances, optimal \\baseline",
    "shared_kmedianppwpost": "shared instances, \\kmedianpp \\baseline",
}


def load(folder: Path) -> pd.DataFrame:
    """One row per (dataset, k, b, timestep > 1) with the costs and runtimes of all methods."""
    frames = []
    for path in sorted(folder.glob("*/*.csv")):
        match = FILE_PATTERN.search(path.name)
        if not match:
            continue
        frame = pd.read_csv(path)
        frame["k"], frame["b"] = int(match[1]), float(match[2])
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No result files in {folder}")
    df = pd.concat(frames, ignore_index=True)
    df = df[df.timestep > 1]
    cost = df.pivot_table(index=KEY, columns="method", values="result_cost")
    time = df.pivot_table(index=KEY, columns="method", values="execution_time").add_prefix("time_")
    w = cost.join(time)
    # With shared instances there is one historical clustering for all algorithms.
    if "hist_fid" not in w:
        w["hist_fid"] = w["hist_form"]
    # With the optimal baseline, the baseline is the optimal k-median and has no row of its own.
    w["reference"] = w["opt_kmedian"] if "opt_kmedian" in w else w["baseline_heuristic"]
    return w


def setting(root: Path, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(heuristic runs, runs with exact solutions) of one setting."""
    exact = load(root / f"paper_{name}" / "opt")
    no_opt = load(root / f"paper_{name}" / "no_opt")
    heuristic = pd.concat([no_opt, exact.loc[~exact.index.isin(no_opt.index), no_opt.columns]])
    return heuristic, exact.dropna(subset=["opt_mc", "opt_fid"])


lower = lambda a, b: (a < b * (1 - TOL)).mean()
higher = lambda a, b: (a > b * (1 + TOL)).mean()

# Each row: (label, statistic of a frame, format, uses heuristic runs). Statistics that need no
# exact solution are also evaluated on the heuristic runs and then shown with two values.
BLOCKS = [
    ("The budget pays off", "separate_optimal", [
        ("\\polyalgname cheaper than HIST", lambda w: lower(w.form, w.hist_form), "pct", True),
        ("\\fid cheaper than HIST", lambda w: lower(w.fid, w.hist_fid), "pct", True),
    ]),
    ("The effect of $\\map$", "shared_optimal", [
        ("Cost of \\polyalgname", lambda w: (w.form / w.reference).mean(), "cost", True),
        ("Cost of \\fid", lambda w: (w.fid / w.reference).mean(), "cost", True),
        ("Cost of \\OPTFID", lambda w: (w.opt_fid / w.reference).mean(), "cost", False),
        ("\\polyalgname cheaper than \\fid", lambda w: lower(w.form, w.fid), "pct", True),
        ("\\fid cheaper than \\polyalgname", lambda w: higher(w.form, w.fid), "pct", True),
    ]),
    ("Distance to the optimum", "shared_kmedianppwpost", [
        ("\\polyalgname/\\OPTMC, median", lambda w: (w.form / w.opt_mc).median(), "ratio", False),
        ("\\polyalgname/\\OPTMC, max.", lambda w: (w.form / w.opt_mc).max(), "ratio", False),
        ("Cost of \\polyalgname", lambda w: (w.form / w.reference).mean(), "cost", True),
        ("Cost of \\baseline", lambda w: (w.baseline_heuristic / w.reference).mean(), "cost", True),
        ("Cost of \\OPTMC", lambda w: (w.opt_mc / w.reference).mean(), "cost", False),
    ]),
    ("Running time", "shared_kmedianppwpost", [
        ("\\OPTMC/\\polyalgname, median",
         lambda w: (w.time_opt_mc / w.time_form).median(), "factor", False),
    ]),
]


def budget(b: float) -> str:
    """Budget b as a multiple of the number n of points, as in the paper: 0, 0.1n, n."""
    if b == 0:
        return "0"
    return "n" if b == 1 else f"{b:g}n"


def number(value: float, kind: str) -> str:
    if pd.isna(value):
        return "--"
    if kind == "pct":
        return f"{100 * value:.1f}"
    if kind == "ratio":
        return f"{value:.3f}"
    if kind == "cost":
        return f"{value:.2f}"
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"${mantissa} \\cdot 10^{{{int(exponent)}}}$"


def columns(w: pd.DataFrame) -> list[pd.DataFrame]:
    b = w.index.get_level_values("b")
    return [w[b == value] for value in B_VALUES]


def build(root: Path) -> tuple[list[str], list[str]]:
    """Lines of the tex table body and of a plain-text report."""
    data = {name: setting(root, name) for name in SETTING_NAMES}
    body, report = [], []
    for i, (title, name, rows) in enumerate(BLOCKS):
        heuristic, exact = data[name]
        if i:
            body.append("\\midrule")
        body.append(f"\\multicolumn{{{2 * len(B_VALUES) + 1}}}{{l}}{{\\emph{{{title}}} ({SETTING_NAMES[name]})}} \\\\")
        report.append(f"# {title} ({name})")
        for label, statistic, kind, two in rows:
            cells, plain = [], []
            for h, e in zip(columns(heuristic), columns(exact)):
                value = number(statistic(e), kind)
                # Two tex columns per b: the main value (right-aligned) and the value in
                # parentheses (left-aligned), so that the main values align.
                if two:
                    first = number(statistic(h), kind)
                    cells.append(f"{first} & ({value})")
                else:
                    cells.append(f"{value} &")
                plain.append(cells[-1].replace(" &", "").replace("$", "").replace("\\cdot ", "e").replace("10^{", "").replace("}", ""))
            body.append(f"\\quad {label} & " + " & ".join(cells) + " \\\\")
            report.append(f"{label}\t" + "\t".join(plain))
    sizes = {name: (len(h), len(e)) for name, (h, e) in data.items()}
    report.append(f"# timesteps (heuristic, exact): {sizes}")
    return body, report


def tex(body: list[str]) -> str:
    header = " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{$b = {budget(b)}$}}" for b in B_VALUES) + " \\\\"
    caption = (
        "Results per budget $b$. Each block uses the setting that answers its question. Costs are "
        "averaged over the time steps and given relative to the optimal $k$-median of the "
        "instance; shares are given in percent of the time steps. Where two values are given, the "
        "first is computed over all runs of \\polyalgname and \\fid, and the second, in "
        "parentheses, over the runs with exact solutions only; rows with \\OPTMC or "
        "\\OPTFID use the runs with exact solutions. Time step~1 is excluded."
    )
    lines = [
        "% Generated by plots/scripts/results_table.py; requires booktabs.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2pt}",
        "\\begin{tabular}{l" + "r@{\\,}l" * len(B_VALUES) + "}",
        "\\toprule",
        header,
        "\\midrule",
        *body,
        "\\bottomrule",
        "\\end{tabular}",
        f"\\caption{{{caption}}}",
        "\\label{tab:results}",
        "\\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("results"),
                        help="Folder with the four paper_<instances>_<baseline> results")
    parser.add_argument("--output", type=Path, required=True, help="tex table; a .txt report is written next to it")
    args = parser.parse_args()

    body, report = build(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(tex(body))
    args.output.with_suffix(".txt").write_text("\n".join(report) + "\n")
    print(f"Results table saved to: {args.output}")


if __name__ == "__main__":
    main()

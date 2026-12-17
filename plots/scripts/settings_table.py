"""Write the table with the main statistics of the four experimental settings (appendix of the paper).

The settings are the combinations of shared/separate instances and the k-median++/optimal baseline.
Each setting is read from <root>/paper_<instances>_<baseline> with the subdirectories no_opt
(heuristic grid), opt (runs with exact solvers) and wildfire_node_scaling. Time step 1 (no
historical clustering yet) is excluded; ties use a relative tolerance of 1e-9.

python plots/scripts/settings_table.py --root results --output results/settings_table.tex
"""
import argparse
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd

SETTINGS = ["shared_kmedianppwpost", "shared_optimal", "separate_kmedianppwpost", "separate_optimal"]
TOL = 1e-9
KEY = ["ds", "kk", "bb", "timestep"]
# Column (index into SETTINGS) whose value the paper text uses, printed in bold, per block.
BOLD = {"budget": 3, "effect": 1, "distance": 0, "runtime": 0}


def load(root: Path, sub: str) -> pd.DataFrame:
    rows = []
    for path in glob.glob(f"{root}/{sub}/*/*.csv"):
        m = re.search(r"/([a-z_]+)/\[\d+\]_.*_k(\d+)_.*_b([\d.]+)(_opt)?\.csv", path)
        d = pd.read_csv(path)
        d["ds"], d["kk"], d["bb"] = m[1], int(m[2]), float(m[3])
        rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    return d[d.timestep > 1]


def wide(d: pd.DataFrame) -> pd.DataFrame:
    w = d.pivot_table(index=KEY, columns="method", values="result_cost")
    t = d.pivot_table(index=KEY, columns="method", values="execution_time").add_prefix("t_")
    w = w.join(t)
    if "hist_fid" not in w:
        w["hist_fid"] = w["hist_form"]
    w["base"] = w["baseline_heuristic"]
    w["ref"] = w["opt_kmedian"] if "opt_kmedian" in w else w["base"]
    return w


def lt(a, b):
    return a < b * (1 - TOL)


def gt(a, b):
    return a > b * (1 + TOL)


def b_of(w):
    return w.index.get_level_values("bb")


def r2(columns, y):
    x = np.column_stack(columns + [np.ones(len(y))])
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    return 1 - ((y - x @ coef) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def runtime_fits(root: Path) -> dict:
    """R^2 of a*n*b + c*k*n*log n + d: per time step of the grid without exact solvers, and on the
    total runtimes of the wildfire node-scaling runs, per k."""
    grid = []
    for path in glob.glob(f"{root}/no_opt/*/*.csv"):
        d = pd.read_csv(path)
        grid.append(d[(d.method == "form") & (d.timestep > 1)])
    f = pd.concat(grid)
    n, b, k = (f[c].astype(float).values for c in ("num_points", "b_abs_available", "k"))
    out = {"grid": r2([n * b, k * n * np.log(n)], f.execution_time.values)}
    runs = []
    for path in glob.glob(f"{root}/wildfire_node_scaling/fraction_*/*.csv"):
        m = re.search(r"_k(\d+)_.*_b([\d.]+)\.csv", path)
        d = pd.read_csv(path)
        d = d[(d.method == "form") & (d.timestep > 1)]
        runs.append(dict(k=int(m[1]), t=d.execution_time.sum(),
                         nb=(d.num_points * d.b_abs_available).sum(),
                         knlogn=int(m[1]) * (d.num_points * np.log(d.num_points)).sum()))
    runs = pd.DataFrame(runs)
    for kk, q in runs.groupby("k"):
        out[kk] = r2([q.nb.values, q.knlogn.values], q.t.values)
    return out


def statistics(root: Path) -> dict:
    o_all, n_grid = wide(load(root, "opt")), wide(load(root, "no_opt"))
    h = pd.concat([n_grid, o_all.loc[~o_all.index.isin(n_grid.index)]])  # heuristic grid
    o = o_all.dropna(subset=["opt_mc", "opt_fid"])
    s = {}
    pos = h[b_of(h) > 0]
    s["worse"] = max(gt(h.form, h.hist_form).mean(), gt(h.fid, h.hist_fid).mean())
    s["form_hist"] = lt(pos.form, pos.hist_form).mean()
    s["fid_hist"] = lt(pos.fid, pos.hist_fid).mean()
    s["hist_base"] = (~gt(pos.hist_form, pos.base)).mean()
    zero = h[b_of(h) == 0]
    s["form_hist_b0"] = lt(zero.form, zero.hist_form).mean()
    x = h[b_of(h) < 1]
    s["form_fid"] = lt(x.form, x.fid).mean()
    s["fid_form"] = gt(x.form, x.fid).mean()
    m = h.assign(f=h.form / h.base, d=h.fid / h.base).groupby(level="bb")[["f", "d"]].mean()
    s["within_form"] = m.index[m.f <= 1.02].min()
    s["within_fid"] = m.index[m.d <= 1.02].min()
    g = o[b_of(o) == 0.1]
    for a in ("form", "fid", "opt_fid"):
        s[f"cost_{a}"] = (g[a] / g.ref).mean()
    s["base_ref"] = (o.base / o.ref).median()
    q = o.form / o.opt_mc
    s["q_median"], s["q_110"], s["q_120"], s["q_max"] = q.median(), (q <= 1.10).mean(), (q <= 1.20).mean(), q.max()
    s["q_max_half"] = q[b_of(o) >= 0.5].max()
    s["t_form_median"], s["t_form_max"] = h.t_form.median() * 1e3, h.t_form.max() * 1e3
    s["t_base_median"] = n_grid.t_baseline_heuristic.median() * 1e3
    s["t_factor"] = (o.t_opt_mc / o.t_form).median()
    fits = runtime_fits(root)
    s["r2_k5"], s["r2_k10"], s["r2_grid"] = fits[5], fits[10], fits["grid"]
    raw = load(root, "opt")
    s["time_limit"] = int(((raw.method == "opt_mc") & (raw.opt_optimal == 0)).sum())
    s["n_grid"], s["n_grid_no_opt"], s["n_opt"] = len(h), len(n_grid), len(o)
    return s


def pct(v):
    return "0\\%" if v == 0 else f"{100 * v:.1f}\\%"


def budget(b):
    return "$n$" if b == 1 else f"${b:g}n$"


def ms(v):
    return f"{v:.1f}" if v < 100 else f"{v:.0f}"


def sci(v):
    e = int(np.floor(np.log10(v)))
    return f"${v / 10 ** e:.1f} \\cdot 10^{e}$"


def bold(cell: str) -> str:
    if cell.startswith("$") and cell.endswith("$"):
        return f"$\\mathbf{{{cell[1:-1]}}}$"
    return f"\\textbf{{{cell}}}"


def row(label, values, block=None):
    cells = [bold(v) if block is not None and i == BOLD[block] else v for i, v in enumerate(values)]
    return f"\\quad {label} & " + " & ".join(cells) + " \\\\"


def table(stats: list[dict]) -> str:
    v = lambda key, fmt: [fmt(s[key]) for s in stats]
    f3 = lambda x: f"{x:.3f}"
    pf = "\\phantom{Smallest $b$ within 2\\% of baseline:}"
    pc = "\\phantom{Cost at $b = 0.1n$:}"
    pq = "\\phantom{{\\polyalgname} / \\OPTMC:}"
    pt = "\\phantom{\\polyalgname per time step:}"
    pr = "\\phantom{$R^2$ of the runtime fit:}"
    g, n_no, o = stats[0]["n_grid"], stats[0]["n_grid_no_opt"], stats[0]["n_opt"]
    lines = [
        "% Generated by plots/scripts/settings_table.py; requires booktabs.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        " & \\multicolumn{2}{c}{Shared instances} & \\multicolumn{2}{c}{Separate instances} \\\\",
        "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}",
        "\\baseline & \\kmedianpp & optimal & \\kmedianpp & optimal \\\\",
        "\\midrule",
        "\\multicolumn{5}{l}{\\emph{The budget pays off}} \\\\",
        row("\\polyalgname or \\fid worse than HIST$^\\ast$", v("worse", pct), "budget"),
        row("\\polyalgname better than HIST, $b > 0$$^\\ast$", v("form_hist", pct), "budget"),
        row("\\fid better than HIST, $b > 0$$^\\ast$", v("fid_hist", pct), "budget"),
        row("HIST $\\leq$ \\baseline, $b > 0$$^\\ast$", v("hist_base", pct), "budget"),
        "\\midrule",
        "\\multicolumn{5}{l}{\\emph{The effect of $\\map$}} \\\\",
        row("\\polyalgname better than HIST, $b = 0$$^\\ast$", v("form_hist_b0", pct), "effect"),
        row("\\polyalgname cheaper than \\fid, $b < n$$^\\ast$", v("form_fid", pct), "effect"),
        row("\\polyalgname more expensive than \\fid, $b < n$$^\\ast$", v("fid_form", pct), "effect"),
        row("Smallest $b$ within 2\\% of \\baseline: {\\polyalgname}$^\\ast$", v("within_form", budget), "effect"),
        row(f"{pf} {{\\fid}}$^\\ast$", v("within_fid", budget), "effect"),
        row("Cost at $b = 0.1n$: \\polyalgname", v("cost_form", f3), "effect"),
        row(f"{pc} \\fid", v("cost_fid", f3), "effect"),
        row(f"{pc} \\OPTFID", v("cost_opt_fid", f3), "effect"),
        "\\midrule",
        "\\multicolumn{5}{l}{\\emph{Distance to the optimum}} \\\\",
        row("{\\baseline} / optimal $k$-median, median", v("base_ref", f3), "distance"),
        row("{\\polyalgname} / \\OPTMC: median", v("q_median", f3), "distance"),
        row(f"{pq} at most 1.10", v("q_110", pct), "distance"),
        row(f"{pq} at most 1.20", v("q_120", pct), "distance"),
        row(f"{pq} maximum", v("q_max", f3), "distance"),
        row(f"{pq} maximum, $b \\geq 0.5n$", v("q_max_half", f3), "distance"),
        "\\midrule",
        "\\multicolumn{5}{l}{\\emph{Running time}} \\\\",
        row("\\polyalgname per time step: median (ms)$^\\ast$", v("t_form_median", lambda x: f"{x:.1f}"), "runtime"),
        row(f"{pt} maximum (ms)$^\\ast$", v("t_form_max", lambda x: f"{x:.0f}"), "runtime"),
        row("\\baseline per time step, median (ms)$^\\dagger$", v("t_base_median", ms), "runtime"),
        row("{\\OPTMC} / \\polyalgname per time step, median", v("t_factor", sci), "runtime"),
        row("$R^2$ of the runtime fit: \\wildfire, $k = 5$", v("r2_k5", f3), "runtime"),
        row(f"{pr} \\wildfire, $k = 10$", v("r2_k10", f3), "runtime"),
        row(f"{pr} per time step$^\\dagger$", v("r2_grid", f3), "runtime"),
        "\\midrule",
        "Exact solves at the time limit & " + " & ".join(str(s["time_limit"]) for s in stats) + " \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Main statistics of the four settings. Bold: the setting the text uses for the claim. "
        f"Rows marked $^\\ast$ use all {g} time steps of the heuristic runs, rows marked $^\\dagger$ "
        f"the {n_no} time steps of the heuristic runs without exact solvers, and the other rows the "
        f"{o} time steps with exact solutions (time step~1 excluded). Costs are relative to the "
        "optimal $k$-median of the instance and averaged over the time steps. ``Within 2\\% of "
        "\\baseline'': mean cost at most 1.02 times the cost of the \\baseline the algorithm "
        "receives. \\baseline per time step: running time of the clustering \\polyalgname and \\fid "
        "receive. $R^2$: fit of $a \\cdot n b + c \\cdot k n \\log n + d$ (see \\Cref{apx:runtime}), for \\wildfire to the total runtime of the \\wildfire runs "
        "with a growing number of points, which ran one at a time, and per time step to the "
        "per-time-step runtimes of the main runs, which ran in parallel.}",
        "\\label{tab:claims-settings}",
        "\\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=None, help="tex file (default: print)")
    args = parser.parse_args()
    stats = [statistics(args.root / f"paper_{s}") for s in SETTINGS]
    tex = table(stats)
    if args.output:
        args.output.write_text(tex, encoding="utf-8")
        print(f"Settings table saved to: {args.output}")
    else:
        print(tex)


if __name__ == "__main__":
    main()

# Map-Consistent k-Clustering

Code for the experiments of the paper *Map-Consistent k-Clustering* (Ameet Gadekar, Aristides
Gionis, Thibault Marette, Fabien Niessen). It contains

- **FORM** (FindOptimalRegretMapping), our (β+2)-approximation for Map-Consistent k-Median,
- **FID**, the heuristic with the identity mapping used for comparison,
- the exact solvers **OPT MC**, **OPT FID** and the optimal k-median (ILPs solved with Gurobi),
- the experiment pipeline on five temporal datasets and the scripts that produce all tables and
  figures of the experimental section and its appendix.

## Overview

The algorithms are implemented in C++ (`src/propagation.cpp`, `src/include/*.hpp`). Python loads
the datasets, slices them into time steps, calls the compiled binary and plots the results.

```
src/
  propagation.cpp            C++ entry point: runs all algorithms over the time steps, writes a CSV
  include/core.hpp           points, clusterings, distances
  include/heuristics.hpp     k-median++ with medoid post-processing (the k-median++ Baseline)
  include/knapsack.hpp       dynamic program for the Minimum-Cost Multiple-Choice Knapsack
  include/form.hpp           FORM
  include/fid.hpp            FID
  include/opt.hpp            OPT MC, OPT FID and the optimal k-median (Gurobi, optional)
  include/*.py               slicing of the datasets into time steps
  propagation_setup.py       Python driver for a single experiment
  wildfire_node_scaling.py   running-time experiment with a growing number of points
data/loader/                 one loader per dataset
plots/scripts/               figures and tables of the paper
run_experiments_plots_paper.sh   all experiments of the paper
tests/test_opt.cpp           checks the exact solvers against brute force on small instances
```

## Requirements

- A C++17 compiler (`make` uses the default `c++`; choose another one with `make CXX=g++`).
- Python 3 (tested with 3.14) and the packages in `requirements.txt`:
  ```bash
  python3 -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt
  ```
- **Optional: Gurobi** (version 10 or newer; free academic licenses are available) for the exact
  solvers and the optimal Baseline. The build uses Gurobi's C API. Set `GUROBI_HOME` to the
  platform directory of the installation (the one containing `include/` and `lib/`):
  ```bash
  export GUROBI_HOME=/Library/gurobi1300/macos_universal2   # macOS (adjust the version)
  export GUROBI_HOME=/opt/gurobi1300/linux64                 # Linux
  make            # prints "Built with Gurobi (...)"
  make test-opt   # optional: checks the exact solvers against brute force
  ```
  Gurobi also needs a valid license (`grbgetkey` or `GRB_LICENSE_FILE`). The license that comes
  with `pip install gurobipy` does not work for the C API. Without `GUROBI_HOME`, `make` builds
  without the exact solvers.

The Python scripts call `make` automatically when the binary is missing or out of date.

## Datasets

| Dataset | Source | How to get it |
|---|---|---|
| Wildfire | [1.88 Million US Wildfires](https://www.kaggle.com/datasets/rtatman/188-million-us-wildfires) (Kaggle) | place `FPA_FOD_20170508.sqlite` at `data/wildfire/FPA_FOD_20170508.sqlite` |
| Uber | [Uber Pickups in New York City](https://www.kaggle.com/datasets/fivethirtyeight/uber-pickups-in-new-york-city) (Kaggle) | place `uber-raw-data-apr14.csv` at `data/uber/uber-raw-data-apr14.csv` |
| Household Power | [UCI #235](https://doi.org/10.24432/C58K54) | downloaded automatically |
| Online Retail | [UCI #352](https://doi.org/10.24432/C5BW33) | downloaded automatically |
| Twitter | [UCI #1050](https://doi.org/10.24432/C5RS5J) | downloaded automatically |

The two Kaggle datasets need a (free) Kaggle account, so they have to be downloaded by hand. The
preprocessing of each dataset is described in Appendix D.1 of the paper and implemented in
`data/loader/`.

## Reproducing the tables and figures from our results

The raw results of all experiments of the paper (CSV files, about 9 MB compressed) are attached
to the release of this repository. With them, all tables and figures can be recreated in a few
minutes, without Gurobi and without rerunning the experiments:

```bash
curl -L -o results.tar.gz https://github.com/Timres42/MapConsistentKClustering/releases/download/v1.0/results.tar.gz
tar -xzf results.tar.gz        # creates results/paper_<instances>_<baseline>/
for instances in shared separate; do
  for baseline in kmedianppwpost optimal; do
    INSTANCES=$instances BASELINE=$baseline bash plots/scripts/run_plots_for_paper.sh
  done
done
```

The figures and tables of each setting are written to `plots/paper/<instances>_<baseline>/`, and the
two tables over all four settings to `plots/paper/`:

| File | In the paper |
|---|---|
| `plots/paper/results_table.tex` | Table 2 |
| `plots/paper/settings_table.tex` | Table 3 (appendix) |
| `shared_optimal/combined_wildfire-k10_online_retail-k10_t30_b0.01_0.1.png` | Figure 2 |
| `<setting>/stacked_<dataset>_k<k>_t30_b0.01_0.1_0.5.png` | appendix figures, per setting, dataset and k |
| `shared_kmedianppwpost/approx_factor_form.tex` | Table 4 (appendix) |
| `shared_kmedianppwpost/runtime_factor_form.tex`, `runtime_factor_fid.tex` | Tables 5 and 6 (appendix) |
| `shared_kmedianppwpost/runtime_form_<dataset>.png`, `runtime_form_wildfire_vs_n.png` | running-time figures (appendix) |

## Rerunning the experiments

```bash
for instances in shared separate; do
  for baseline in kmedianppwpost optimal; do
    INSTANCES=$instances BASELINE=$baseline bash run_experiments_plots_paper.sh
  done
done
```

This needs a Gurobi build. Most of the time goes into the exact solvers, each of which is stopped
after 30 minutes. The two variables select the setting of the paper (Section 6.1):

| Variable | Value | Setting |
|---|---|---|
| `INSTANCES` | `shared` (default) | only FORM propagates its centers, all algorithms solve FORM's instance |
| | `separate` | FORM and FID propagate their own centers and solve their own instances |
| `BASELINE` | `kmedianppwpost` (default) | FORM and FID receive the k-median++ Baseline |
| | `optimal` | FORM and FID receive the optimal k-median |

Each setting is written to `results/paper_<instances>_<baseline>/` (`no_opt/`, `opt/`,
`wildfire_node_scaling/`, logs in `logs/`). Finished runs are remembered in `.done/`, so the script
continues after an interruption. Further options as environment variables: `MAX_JOBS` (parallel
experiments), `OPT_THREADS` (Gurobi threads per solve), `OPT_TIME_LIMIT` (seconds per exact solve,
default 1800 as in the paper) and `TIMESTEPS` (default 30). Afterwards, create the tables and
figures as described above.

## Running a single experiment

```bash
python -m src.propagation_setup --dataset wildfire --k 5 --b_fraction 0.1 --timesteps 30 \
  --heuristic kmedianppwpost --instances shared --reference optimal --opt
```

Main options: `--dataset` (`wildfire`, `uber`, `household_power`, `online_retail`, `twitter`),
`--k`, `--b_fraction` (budget as a fraction of the points of a time step), `--timesteps`,
`--heuristic` (`kmedianppwpost` or `optimal`), `--instances` (`shared` or `separate`), `--opt`
(also run OPT MC and OPT FID, needs Gurobi), `--reference optimal` (normalize all costs to the
optimal k-median, needs Gurobi) and `--no_plot`. See `python -m src.propagation_setup --help` for
all options.

The run writes a CSV with one row per time step and method (`baseline_heuristic`, `hist_form`,
`form`, `fid`, `opt_mc`, `opt_fid`, `opt_kmedian`) with, among others, the columns `result_cost`,
`relative_cost_ratio` (cost relative to the reference), `b_abs_used` (relabeled points),
`execution_time` (seconds) and, for the exact solvers, `opt_optimal` and `opt_mip_gap`.

## License

The code is released under the MIT License (see `LICENSE`). The experimental results in
`results.tar.gz` (release v1.0) are released under the
[Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
The datasets are not part of this repository and remain under the terms of their sources.

## Citation

```bibtex
@misc{gadekar2027mapconsistent,
  title  = {Map-Consistent k-Clustering},
  author = {Gadekar, Ameet and Gionis, Aristides and Marette, Thibault and Niessen, Fabien},
  year   = {2027},
  note   = {arXiv:XXXX.XXXXX}
}
```

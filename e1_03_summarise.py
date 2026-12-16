"""Experiment 1, step 3: pull child runs from MLflow into tidy CSVs + a draft figure.

Centre statistic = MEDIAN over the 3 outer repeats (robust to a single repeat inflated by
background CPU load). Mean, SD, min and max are kept alongside for reference.

Outputs (results/exp1/):
  cells.csv      one row per child run (only written when pulling from MLflow)
  summary.csv    median, mean, SD, min, max over outer reps, per dataset x measure x n
  scaling.csv    log-log slope in n of median runtime, energy and net energy (empirical exponent)
  spikes.csv     repeats more than --spike (default 30 %) above both other repeats
  fig_exp1.png   median energy per ranking vs n (bars = min-max), one panel per dataset (draft)

  python e1_03_summarise.py               # pull from MLflow (latest parent run)
  python e1_03_summarise.py --from-cells  # re-summarise the existing cells.csv; no MLflow needed
"""
import os as _os, pathlib as _pl
_os.chdir(_pl.Path(__file__).resolve().parent)  # all paths in configs and defaults are relative to the repo root
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/exp1_energy.yaml")
ap.add_argument("--parent-run", help="MLflow parent run id (default: latest)")
ap.add_argument("--out", default="results/exp1")
ap.add_argument("--from-cells", action="store_true", help="read <out>/cells.csv instead of MLflow")
ap.add_argument("--spike", type=float, default=0.30, help="spike threshold (fraction above both other reps)")
args = ap.parse_args()

out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
keep = {"params.dataset": "dataset", "params.measure": "measure", "params.n": "n", "params.p": "p",
        "params.rep": "rep", "params.cpu_mode": "cpu_mode"}
mets = ["energy_per_ranking_j", "net_energy_per_ranking_j", "cpu_energy_per_ranking_j", "runtime_s",
        "peak_mem_mb", "emissions_g_per_ranking", "inner_reps"]

if args.from_cells:
    df = pd.read_csv(out / "cells.csv")
    pid = "(from cells.csv)"
else:
    import mlflow
    import yaml
    cfg = yaml.safe_load(open(args.config))
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    exp = mlflow.get_experiment_by_name(cfg["mlflow"]["experiment"])
    runs = mlflow.search_runs([exp.experiment_id], output_format="pandas")
    parents = runs[runs["tags.mlflow.parentRunId"].isna()].sort_values("start_time")
    pid = args.parent_run or parents.iloc[-1]["run_id"]
    df = runs[runs["tags.mlflow.parentRunId"] == pid].copy()
    mcols = [f"metrics.{m}" for m in mets if f"metrics.{m}" in df.columns]
    df = df[list(keep) + mcols].rename(columns=keep)
    df.columns = [c.replace("metrics.", "") for c in df.columns]
    df[["n", "p", "rep"]] = df[["n", "p", "rep"]].astype(int)
    df.sort_values(["dataset", "measure", "n", "rep"]).to_csv(out / "cells.csv", index=False)

mets = [m for m in mets if m in df.columns]
stat_mets = [m for m in mets if m != "inner_reps"]
keys = ["dataset", "measure", "n", "p"]

# ---- summary: median is the centre; mean/SD/min/max for reference ----
agg = df.groupby(keys)[stat_mets].agg(["median", "mean", "std", "min", "max"])
agg.columns = [f"{a}_{b}" for a, b in agg.columns]
agg = agg.join(df.groupby(keys).size().rename("n_reps")).reset_index()
agg.to_csv(out / "summary.csv", index=False)


# ---- scaling exponents from the medians ----
def slope(n, y):
    y = np.asarray(y, float)
    if np.isnan(y).any() or (y <= 0).any():
        return np.nan  # net energy can be <= 0 at tiny n; no log-log fit then
    return np.polyfit(np.log(np.asarray(n, float)), np.log(y), 1)[0]


rows = []
for (ds, m), g in agg.groupby(["dataset", "measure"]):
    if g["n"].nunique() >= 3:
        g = g.sort_values("n")
        row = {"dataset": ds, "measure": m, "n_min": int(g["n"].min()), "n_max": int(g["n"].max()),
               "runtime_exponent": slope(g["n"], g["runtime_s_median"]),
               "energy_exponent": slope(g["n"], g["energy_per_ranking_j_median"])}
        if "net_energy_per_ranking_j_median" in g:
            row["net_energy_exponent"] = slope(g["n"], g["net_energy_per_ranking_j_median"])
        rows.append(row)
scal = pd.DataFrame(rows)
scal.to_csv(out / "scaling.csv", index=False)

# ---- spikes: one repeat > (1 + spike) x both other repeats ----
sp = []
for (ds, m, n), g in df.groupby(["dataset", "measure", "n"]):
    if len(g) < 3:
        continue
    e, t, reps = g["energy_per_ranking_j"].to_numpy(), g["runtime_s"].to_numpy(), g["rep"].to_numpy()
    for i in range(len(g)):
        e_x = e[i] / np.delete(e, i).max() - 1
        if e_x > args.spike:
            sp.append({"dataset": ds, "measure": m, "n": int(n), "rep": int(reps[i]),
                       "energy_j": e[i], "energy_others": ", ".join(f"{v:.4g}" for v in np.delete(e, i)),
                       "energy_excess": e_x, "runtime_excess": t[i] / np.delete(t, i).max() - 1})
spikes = pd.DataFrame(sp, columns=["dataset", "measure", "n", "rep", "energy_j", "energy_others",
                                   "energy_excess", "runtime_excess"])
spikes.to_csv(out / "spikes.csv", index=False)

# ---- draft figure: median, bars = min-max ----
dsets = sorted(agg["dataset"].unique())
fig, axes = plt.subplots(1, len(dsets), figsize=(4 * len(dsets), 3.4), squeeze=False)
labels = {"xi": r"$\xi_n$", "dcor": "dCor (fast)", "dcor_naive": "dCor (naive)", "mi": "MI", "mic": "MIC"}
for ax, ds in zip(axes[0], dsets):
    for m, g in agg[agg["dataset"] == ds].groupby("measure"):
        g = g.sort_values("n")
        med = g["energy_per_ranking_j_median"]
        yerr = [med - g["energy_per_ranking_j_min"], g["energy_per_ranking_j_max"] - med]
        ax.errorbar(g["n"], med, yerr=yerr, marker="o", ms=4, capsize=2, label=labels.get(m, m))
    ax.set(xscale="log", yscale="log", title=ds, xlabel="sample size $n$")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
axes[0][0].set_ylabel("energy per ranking (J), median")
axes[0][-1].legend(frameon=False)
fig.tight_layout(); fig.savefig(out / "fig_exp1.png", dpi=200)

n_cells = df.groupby(["dataset", "measure", "n"]).ngroups
modes = df["cpu_mode"].unique().tolist() if "cpu_mode" in df else []
print(f"parent run {pid}: {len(df)} runs in {n_cells} cells; CodeCarbon CPU modes: {modes}")
print(f"cells with a spiking repeat (> {args.spike:.0%} above both others): "
      f"{spikes.groupby(['dataset', 'measure', 'n']).ngroups} of {n_cells}")
print(agg[["dataset", "measure", "n", "runtime_s_median", "energy_per_ranking_j_median", "peak_mem_mb_median"]]
      .to_string(index=False, float_format=lambda v: f"{v:.4g}"))
print(scal.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
if len(spikes):
    print(spikes.sort_values("energy_excess", ascending=False)
          .to_string(index=False, float_format=lambda v: f"{v:.3g}"))

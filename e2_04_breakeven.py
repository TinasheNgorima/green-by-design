"""Experiment 2 - break-even analysis: when does the agent's own energy pay for itself?

Run from the exp1_energy folder, in the exp1 environment, after e2_03_summarise.py:

    python e2_04_breakeven.py --exp1-cells results/exp1/cells.csv
    python e2_04_breakeven.py                       # no Exp 1 cells: point estimates, no fit intervals

Reads   results/exp2/summary/runs_clean.csv     (e2_03 output, robust net energy)
        results/exp2/summary/condition_c.csv    (e2_03 output; built-in Exp 1 values if missing)
        --exp1-cells: Exp 1 per-cell, per-repeat file (dataset, measure, n, repeat, net energy) for the
                      log-log scaling fits and their bootstrap; without it the net-energy exponents of
                      table_exp1.md are used, anchored at full n, and only the agent side is bootstrapped.
Writes  results/exp2/summary/
          breakeven_runs.csv   one row per main-arm run that submitted: overhead, chosen pipeline, K*, dE
          breakeven.csv        per model x condition x dataset (+ conditions pooled): medians, K*, dE
          breakeven_nstar.csv  n* (sample size at which K reuses break even) with bootstrap 95 % intervals
          breakeven_fits.csv   log-log fits E(n) = exp(a) n^b per dataset and measure
          fig_breakeven.png / .pdf   S(n) = E_MIC(n) - E_xi(n), log-log, with the agents' model-call energy
          breakeven.md         digest for the chapter

Definitions (all energies net of idle, J; condition C energies = one ranking at full n)
- Chosen pipeline E_choice: the condition C energy of what the agent submitted. Single measure -> that
  measure; own (custom) or mixed set -> sum over the measures it ranked with, since reproducing the set needs
  them; random features -> 0. Runs without a submission are excluded.
- Overhead O = think + max(do - E_choice, 0): the model's own calls plus any exploratory rankings beyond the
  pipeline that would be reused (e.g. Qwen ranking with MIC and then submitting xi).
- Reference workflows without an agent: "xi" (cheapest fixed pipeline), "mic" (an analyst who would have
  used MIC; the best case for the agent), "all4" (rank with all four measures and keep the best).
- Reusing the agent's decision K times costs O + K * E_choice; the reference costs K * E_ref.
  Realised saving per use S = E_ref - E_choice; break-even reuses K* = O / S (infinite if S <= 0).
  Single-use difference dE = total - E_ref (negative = agent cheaper).
- Best case (chat 13): K*_best = median(think) / (E_MIC - E_xi).
- n*: sample size at which K reuses of a MIC -> xi swap repay the model-call energy,
  K * (E_MIC(n) - E_xi(n)) = median(think). Estimated by log-log interpolation between the two measured Exp 1
  sizes that bracket it (no model of E(n) needed); bootstrap over repeats within cells and over agent runs.
  Where the target exceeds the gap at the largest measured n, only the bound n* > full n is reported.
  A log-log-fit extrapolation is kept as a sensitivity column; it is not used in the chapter, because the
  local MIC exponent rises with n (supercond: 1.69 overall, ~2.0 between 10,000 and 15,542), so a single fit
  under-predicts MIC at full n and would overstate n* beyond it.
"""
from __future__ import annotations
import os as _os, pathlib as _pl
_os.chdir(_pl.Path(__file__).resolve().parent)  # all paths in configs and defaults are relative to the repo root

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

DATASETS = ["tcga", "fredmd", "supercond"]
DATASET_LABEL = {"tcga": "Genomics (TCGA)", "fredmd": "Macroeconomics (FRED-MD)",
                 "supercond": "Materials (superconductivity)"}
MEASURES = ["xi", "dcor", "mi", "mic"]
MODEL_LABEL = {"llama": "Llama 3.1 8B", "qwen": "Qwen3.5 9B"}
REFS = ["xi", "mic", "all4"]

# Exp 1 measured run (22 Nov 2026), full n: net energy per ranking (J), median of 3 reps (table_exp1.md)
EXP1_NET_J = {
    ("tcga", "xi"): 28.8, ("tcga", "dcor"): 134.0, ("tcga", "mi"): 650.0, ("tcga", "mic"): 10160.0,
    ("fredmd", "xi"): 0.502, ("fredmd", "dcor"): 2.14, ("fredmd", "mi"): 11.7, ("fredmd", "mic"): 103.0,
    ("supercond", "xi"): 8.57, ("supercond", "dcor"): 39.2, ("supercond", "mi"): 138.0, ("supercond", "mic"): 11410.0,
}
# Net-energy exponents (slope of log median net energy on log n), table_exp1.md - fallback only
EXP1_EXPONENT = {
    ("tcga", "xi"): 1.01, ("tcga", "dcor"): 1.09, ("tcga", "mi"): 0.96, ("tcga", "mic"): 1.57,
    ("fredmd", "xi"): 0.81, ("fredmd", "dcor"): 0.86, ("fredmd", "mi"): 0.40, ("fredmd", "mic"): 1.71,
    ("supercond", "xi"): 1.07, ("supercond", "dcor"): 1.07, ("supercond", "mi"): 0.92, ("supercond", "mic"): 1.69,
}
N_FULL = {"tcga": 9310, "fredmd": 757, "supercond": 15542}
N_MIN = {"tcga": 500, "fredmd": 100, "supercond": 500}


# ----------------------------------------------------------------------------- helpers
def norm_measure(x) -> str:
    s = re.sub(r"[^a-z0-9]", "", str(x).lower())
    if "naive" in s:
        return "dcor_naive"
    for key, lab in (("chatterjee", "xi"), ("xi", "xi"), ("ξ", "xi"), ("distancecorr", "dcor"), ("dcor", "dcor"),
                     ("mutualinfo", "mi"), ("mic", "mic"), ("maximal", "mic"), ("mi", "mi")):
        if s.startswith(key) or s == key:
            return lab
    return s


def norm_dataset(x) -> str:
    s = re.sub(r"[^a-z0-9]", "", str(x).lower())
    if s.startswith("fred"):
        return "fredmd"
    if s.startswith("super"):
        return "supercond"
    if s.startswith("tcga"):
        return "tcga"
    return s


def parse_list(x) -> list[str]:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return []
    s = str(x).strip()
    try:
        v = json.loads(s)
        if isinstance(v, list):
            return [str(i) for i in v]
    except (ValueError, TypeError):
        pass
    return [t for t in re.split(r"[;,|\s]+", s.strip("[]")) if t]


def pick(cols, *cands):
    low = {c.lower(): c for c in cols}
    for c in cands:
        if c in low:
            return low[c]
    return None


def kj(x):
    return x / 1000.0


def fmt_k(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    if math.isinf(x):
        return "∞"
    return f"{x:.2g}" if x < 10 else f"{x:,.0f}"


def fmt_n(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    if math.isinf(x):
        return "unbounded"
    return f"{x:,.0f}" if x < 1e6 else f"{x:.2g}"


# ----------------------------------------------------------------------------- Exp 1 scaling
def load_cells(path: Path | None, energy_col: str | None):
    """Return per-repeat rows: dataset, measure, n, rep, e_j (net energy per ranking)."""
    if path is None:
        return None
    c = pd.read_csv(path)
    cols = list(c.columns)
    dcol = pick(cols, "dataset", "data", "domain")
    mcol = pick(cols, "measure", "method", "config", "measure_config")
    ncol = pick(cols, "n", "n_samples", "sample_size", "n_rows")
    rcol = pick(cols, "rep", "repeat", "rep_idx", "outer_rep", "repetition", "seed")
    ecol = energy_col or pick(cols, "net_j", "net_energy_j", "energy_net_j", "e_net_j", "net_energy",
                              "net_j_per_ranking", "net_energy_per_ranking_j")
    if not (dcol and mcol and ncol):
        raise SystemExit(f"{path}: need dataset, measure and n columns; found {cols}")
    if ecol is None:
        g = pick(cols, "energy_j", "gross_j", "energy_per_ranking_j")
        i = pick(cols, "idle_w", "idle_power_w", "idle_used_w")
        t = pick(cols, "time_s", "runtime_s", "seconds_per_ranking")
        if g and i and t:
            c["_e"] = c[g] - c[i] * c[t]
            ecol = "_e"
        else:
            raise SystemExit(f"{path}: no net-energy column found; pass --cells-energy-col. Columns: {cols}")
    out = pd.DataFrame({"dataset": c[dcol].map(norm_dataset), "measure": c[mcol].map(norm_measure),
                        "n": pd.to_numeric(c[ncol], errors="coerce"),
                        "rep": c[rcol] if rcol else 0, "e_j": pd.to_numeric(c[ecol], errors="coerce")})
    out = out[out["measure"].isin(MEASURES) & out["dataset"].isin(DATASETS)].dropna(subset=["n", "e_j"])
    print(f"  Exp 1 cells: {len(out)} rows from {path.name} (energy column '{ecol}', "
          f"repeat column '{rcol or 'none'}')")
    return out


def fit_loglog(n: np.ndarray, e: np.ndarray) -> tuple[float, float]:
    ok = (n > 0) & (e > 0)
    b, a = np.polyfit(np.log(n[ok]), np.log(e[ok]), 1)
    return a, b


def fits_from_cells(cells: pd.DataFrame, rng=None) -> dict:
    """{(ds, m): (a, b)}; with rng, resample repeats within each (ds, m, n) cell first."""
    fits = {}
    for (ds, m), g in cells.groupby(["dataset", "measure"]):
        ns, es = [], []
        for n, h in g.groupby("n"):
            v = h["e_j"].to_numpy()
            if rng is not None:
                v = rng.choice(v, size=len(v), replace=True)
            ns.append(n)
            es.append(np.median(v))
        if len(ns) >= 2:
            fits[(ds, m)] = fit_loglog(np.array(ns, float), np.array(es, float))
    return fits


def fits_fallback() -> dict:
    return {(ds, m): (math.log(EXP1_NET_J[(ds, m)]) - b * math.log(N_FULL[ds]), b)
            for (ds, m), b in EXP1_EXPONENT.items()}


def energy_at(fit, n):
    a, b = fit
    return np.exp(a + b * np.log(n))


def solve_nstar(fit_mic, fit_xi, target_j: float, k: float, n_lo=10.0, n_hi=1e8, grid=4000) -> float:
    """Smallest n with k * (E_mic(n) - E_xi(n)) >= target; inf if none up to n_hi."""
    n = np.exp(np.linspace(math.log(n_lo), math.log(n_hi), grid))
    g = k * (energy_at(fit_mic, n) - energy_at(fit_xi, n)) - target_j
    idx = np.flatnonzero(g >= 0)
    if not len(idx):
        return math.inf
    i = idx[0]
    if i == 0:
        return float(n[0])
    # log-linear interpolation between grid points i-1 and i
    x0, x1, y0, y1 = math.log(n[i - 1]), math.log(n[i]), g[i - 1], g[i]
    return float(math.exp(x0 + (0 - y0) * (x1 - x0) / (y1 - y0)))


# ----------------------------------------------------------------------------- agent side
def load_runs(summary: Path) -> pd.DataFrame:
    f = summary / "runs_clean.csv"
    if not f.is_file():
        raise SystemExit(f"{f} not found - run e2_03_summarise.py first")
    d = pd.read_csv(f)
    d["model"] = d["model"] if "model" in d.columns else d["model_key"]
    d["model"] = d["model"].astype(str)
    d["dataset"] = d["dataset"].map(norm_dataset)
    d["condition"] = d["condition"].astype(str).str.upper()
    d["any_submit"] = d["any_submit"].astype(str).str.lower().eq("true") if d["any_submit"].dtype == object \
        else d["any_submit"].astype(bool)
    for c in ("think_net_j", "do_net_j", "total_net_j"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    print(f"  runs: {len(d)} rows from {f.name}")
    return d


def load_c(summary: Path) -> dict:
    f = summary / "condition_c.csv"
    if f.is_file():
        c = pd.read_csv(f)
        out = {(norm_dataset(r["dataset"]), norm_measure(r["measure"])): float(r["net_j"]) for _, r in c.iterrows()}
        print(f"  condition C energies from {f.name}")
        return out
    print("  condition C energies: built-in Exp 1 values (condition_c.csv not found)")
    return dict(EXP1_NET_J)


def per_run(d: pd.DataFrame, C: dict) -> pd.DataFrame:
    h = d[(d["arm"] == "main") & d["any_submit"]].copy()
    e_choice, n_meas = [], []
    for _, r in h.iterrows():
        ds, ch = r["dataset"], str(r["choice"])
        called = [norm_measure(m) for m in parse_list(r.get("measures_called"))]
        called = sorted(set(called) & set(MEASURES))
        if ch in MEASURES:
            e = C[(ds, ch)]
        elif ch == "random":
            e = 0.0
        else:  # custom / mixed: reproducing the set needs every ranking it drew on
            e = sum(C[(ds, m)] for m in called) if called else np.nan
        e_choice.append(e)
        n_meas.append(len(called))
    h["e_choice_j"] = e_choice
    h["n_measures_ranked"] = n_meas
    h["overhead_j"] = h["think_net_j"] + np.maximum(h["do_net_j"] - h["e_choice_j"], 0)
    for ref in REFS:
        e_ref = h["dataset"].map(lambda ds: sum(C[(ds, m)] for m in MEASURES) if ref == "all4" else C[(ds, ref)])
        h[f"e_ref_{ref}_j"] = e_ref
        s = e_ref - h["e_choice_j"]
        h[f"saving_per_use_{ref}_j"] = s
        h[f"kstar_{ref}"] = np.where(s > 0, h["overhead_j"] / s.where(s > 0), np.inf)
        h[f"dE_single_{ref}_j"] = h["total_net_j"] - e_ref
    cols = ["run_id", "model", "condition", "dataset", "status", "choice", "n_measures_ranked", "think_net_j",
            "do_net_j", "total_net_j", "e_choice_j", "overhead_j"] + \
           [c for ref in REFS for c in (f"e_ref_{ref}_j", f"saving_per_use_{ref}_j", f"kstar_{ref}",
                                        f"dE_single_{ref}_j")]
    return h[cols]


def median_inf(v: pd.Series) -> float:
    v = v.dropna().to_numpy(float)
    return float(np.median(v)) if len(v) else np.nan   # np.median handles inf (median is inf if > half are inf)


def cell_table(r: pd.DataFrame, C: dict) -> pd.DataFrame:
    rows = []
    groups = [((m, c, ds), g) for (m, c, ds), g in r.groupby(["model", "condition", "dataset"])]
    groups += [((m, "A+B", ds), g) for (m, ds), g in r.groupby(["model", "dataset"])]
    for (model, cond, ds), g in groups:
        s_best = C[(ds, "mic")] - C[(ds, "xi")]
        row = dict(model=model, condition=cond, dataset=ds, n_runs=len(g),
                   think_kj=kj(g["think_net_j"].median()), overhead_kj=kj(g["overhead_j"].median()),
                   total_kj=kj(g["total_net_j"].median()), e_choice_kj=kj(g["e_choice_j"].median()),
                   s_best_kj=kj(s_best), kstar_best=g["think_net_j"].median() / s_best)
        for ref in REFS:
            row[f"kstar_{ref}_median"] = median_inf(g[f"kstar_{ref}"])
            row[f"share_never_{ref}"] = float(np.isinf(g[f"kstar_{ref}"]).mean())
            row[f"dE_single_{ref}_kj"] = kj(g[f"dE_single_{ref}_j"].median())
        rows.append(row)
    t = pd.DataFrame(rows)
    order = {"A": 0, "B": 1, "A+B": 2}
    return t.sort_values(["dataset", "model", "condition"], key=lambda s: s.map(order) if s.name == "condition"
                         else s.map({d: i for i, d in enumerate(DATASETS)}) if s.name == "dataset" else s)


def measured_gap(cells: pd.DataFrame, rng=None) -> dict:
    """{ds: (n array, E_MIC - E_xi array)} from per-n medians of the measured repeats; with rng, repeats are
    resampled with replacement within each (dataset, measure, n) cell first."""
    out = {}
    for ds, g in cells[cells["measure"].isin(["mic", "xi"])].groupby("dataset"):
        med = {}
        for (m, n), h in g.groupby(["measure", "n"]):
            v = h["e_j"].to_numpy()
            if rng is not None:
                v = rng.choice(v, size=len(v), replace=True)
            med[(m, n)] = np.median(v)
        ns = sorted({n for (_, n) in med if ("mic", n) in med and ("xi", n) in med})
        out[ds] = (np.array(ns, float), np.array([med[("mic", n)] - med[("xi", n)] for n in ns], float))
    return out


def interp_nstar(ns: np.ndarray, gap: np.ndarray, target_j: float) -> tuple[float, str]:
    """Sample size at which the measured gap reaches target_j, by log-log interpolation between the two
    measured sizes that bracket it. No extrapolation: beyond the largest measured n the result is the bound
    (n_max, 'above'); below the smallest, (n_min, 'below')."""
    if target_j <= gap[0]:
        return float(ns[0]), "below"
    hit = np.flatnonzero(gap >= target_j)
    if not len(hit):
        return float(ns[-1]), "above"
    i = hit[0]
    x0, x1 = math.log(ns[i - 1]), math.log(ns[i])
    y0, y1 = math.log(gap[i - 1]), math.log(gap[i])
    return float(math.exp(x0 + (math.log(target_j) - y0) * (x1 - x0) / (y1 - y0))), "interpolated"


def nstar_table(r: pd.DataFrame, cells, ks, boot: int, seed: int) -> tuple[pd.DataFrame, dict]:
    """n*: sample size at which K reuses of a MIC -> xi swap repay the median model-call energy,
    K * (E_MIC(n) - E_xi(n)) = median(think). Primary estimate: interpolation between measured Exp 1 sizes,
    bootstrap over repeats within cells and over agent runs; where the target lies beyond the largest measured
    n, only the bound n* > full n is reported (status 'above'). The log-log fit extrapolation is kept as a
    sensitivity column (nstar_extrapolated) and is not used in the chapter."""
    rng = np.random.default_rng(seed)
    fits0 = fits_from_cells(cells) if cells is not None else fits_fallback()
    if cells is not None:
        gap0 = measured_gap(cells)
        boot_gaps = [measured_gap(cells, rng) for _ in range(boot)]
        src = "interpolation between measured Exp 1 sizes (per-n medians of 3 repeats)"
    else:  # without per-n cells only the full-n point is measured: bounds only
        gap0 = {ds: (np.array([N_FULL[ds]], float),
                     np.array([EXP1_NET_J[(ds, "mic")] - EXP1_NET_J[(ds, "xi")]], float)) for ds in DATASETS}
        boot_gaps = [gap0] * boot
        src = "full-n point only (no Exp 1 cells): bounds only"
    groups = [((m, c, ds), g) for (m, c, ds), g in r.groupby(["model", "condition", "dataset"])]
    groups += [((m, "A+B", ds), g) for (m, ds), g in r.groupby(["model", "dataset"])]
    rows = []
    for (model, cond, ds), g in groups:
        think = g["think_net_j"].dropna().to_numpy(float)
        if ds not in gap0 or not len(think):
            continue
        ns, gp = gap0[ds]
        for k in ks:
            target = float(np.median(think)) / k
            point, status = interp_nstar(ns, gp, target)
            bs, bst = [], []
            for bg in boot_gaps:
                t_b = float(np.median(rng.choice(think, size=len(think), replace=True))) / k
                v, st = interp_nstar(bg[ds][0], bg[ds][1], t_b)
                bs.append(v if st == "interpolated" else (math.inf if st == "above" else 0.0))
                bst.append(st)
            bs = np.array(bs)
            lo, hi = np.quantile(bs, [0.025, 0.975], method="inverted_cdf")   # keeps inf (open interval)
            extrap = solve_nstar(fits0[(ds, "mic")], fits0[(ds, "xi")], float(np.median(think)), k) \
                if (ds, "mic") in fits0 and (ds, "xi") in fits0 else np.nan
            rows.append(dict(model=model, condition=cond, dataset=ds, K=k, think_median_kj=kj(np.median(think)),
                             status=status, nstar=point if status == "interpolated" else np.nan,
                             bound=("> " if status == "above" else "< " if status == "below" else "") +
                                   (f"{point:,.0f}" if status != "interpolated" else ""),
                             nstar_lo=lo, nstar_hi=hi, share_beyond_measured=float(np.mean([s == "above" for s in bst])),
                             n_min_measured=float(ns[0]), n_full=N_FULL[ds], nstar_extrapolated=extrap,
                             boot=boot, method=src))
    t = pd.DataFrame(rows)
    if len(t):
        t = t.sort_values(["dataset", "model", "condition", "K"],
                          key=lambda c: c.map({d: i for i, d in enumerate(DATASETS)}) if c.name == "dataset"
                          else c.map({"A": 0, "B": 1, "A+B": 2}) if c.name == "condition" else c)
    return t, fits0


# ----------------------------------------------------------------------------- figure
def figure(cells, fits, r: pd.DataFrame, ks, out: Path):
    """Measured gap E_MIC - E_xi per Exp 1 size (no fitted or extrapolated curve), the agents' median
    model-call energy, Qwen's energy / K, and interpolated break-even points."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.4,
                         "ytick.minor.width": 0.4, "legend.frameon": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(119 / 25.4, 2.35), constrained_layout=True)
    think = r[r["condition"].isin(["A", "B"])].groupby(["dataset", "model"])["think_net_j"].median()
    gaps = measured_gap(cells) if cells is not None else {
        ds: (np.array([N_FULL[ds]], float), np.array([EXP1_NET_J[(ds, "mic")] - EXP1_NET_J[(ds, "xi")]], float))
        for ds in DATASETS}
    styles = {"llama": dict(color="0.45", ls=(0, (4, 2)), lw=0.9), "qwen": dict(color="0", ls=(0, (6, 2, 1, 2)), lw=0.9)}
    k_extra = [k for k in ks if k != 1]
    for ax, ds, letter in zip(axes, DATASETS, "abc"):
        ns, gp = gaps[ds]
        x_lo, x_hi = ns[0] / 1.6, ns[-1] * 1.6
        ax.plot(ns, gp / 1000, "-o", color="0", lw=1.1, ms=3, mfc="white", mec="0", mew=0.7,
                label="$E_\\mathrm{MIC} - E_{\\xi}$, measured")
        for model in ("llama", "qwen"):
            e = think.get((ds, model), np.nan)
            if e != e:
                continue
            ax.axhline(e / 1000, **styles[model], label=f"{MODEL_LABEL[model]}: model calls")
            n_b, st = interp_nstar(ns, gp, e)
            if st == "interpolated":
                ax.plot([n_b], [e / 1000], marker="x", ms=5, mew=1.0, color="0", ls="none",
                        label="break-even (interpolated)" if model == "llama" else None)
            if model == "qwen":
                for j, k in enumerate(k_extra):
                    ax.axhline(e / 1000 / k, color="0.55", lw=0.6, ls=(0, (1, 1.5)),
                               label="Qwen3.5 9B ÷ K (K reuses)" if j == 0 else None)
                    el = think.get((ds, "llama"), np.nan)
                    top = j == 0
                    y = e / 1000 / k * 1.12 if top else min(e / k, el if el == el else e / k) / 1000 * 0.85
                    ax.text(x_lo * 1.08, y, f"÷ {k}", fontsize=5.5, color="0.3", ha="left",
                            va="bottom" if top else "top")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(x_lo, x_hi)
        ax.set_xlabel("Sample size $n$")
        ax.set_title(f"$\\bf{{{letter}}}$  {DATASET_LABEL[ds].split(' (')[0]}", loc="left", fontsize=7)
        ax.tick_params(which="both", direction="out", length=2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Energy (kJ)")
    h, l = [], []
    for ax in axes:   # union of legend entries (the break-even marker may not appear in every panel)
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    fig.legend(h, l, loc="outside lower center", ncol=3, fontsize=6, handlelength=2.6, columnspacing=1.2)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_breakeven.{ext}", dpi=600 if ext == "png" else None)
    plt.close(fig)


# ----------------------------------------------------------------------------- digest
def digest(cells_t: pd.DataFrame, ns: pd.DataFrame, fit_src: str, ks) -> str:
    L = ["# Break-even digest (e2_04_breakeven.py)", "",
         f"n*: {fit_src}. Energies net of idle; condition C = one ranking at full n.", "",
         "## Per cell (main arm, runs with a submission)", "",
         "| Dataset | Model | Cond. | n | Model calls (kJ) | Overhead (kJ) | K*best (MIC→ξₙ) | "
         "K* vs MIC (realised) | never vs MIC | K* vs all four | never vs all four | ΔE single use vs ξₙ (kJ) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in cells_t.iterrows():
        L.append(f"| {r['dataset']} | {r['model']} | {r['condition']} | {r['n_runs']} | {r['think_kj']:.1f} | "
                 f"{r['overhead_kj']:.1f} | {fmt_k(r['kstar_best'])} | {fmt_k(r['kstar_mic_median'])} | "
                 f"{r['share_never_mic']:.0%} | {fmt_k(r['kstar_all4_median'])} | {r['share_never_all4']:.0%} | "
                 f"{r['dE_single_xi_kj']:+.1f} |")
    L += ["", "## n* — sample size at which K reuses of a MIC→ξₙ swap repay the model-call energy", "",
          "| Dataset | Model | Cond. | K | n* | 95 % interval | measured range | share beyond range | "
          "extrapolated (sensitivity only) |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in ns.iterrows():
        nst = fmt_n(r['nstar']) if r['status'] == "interpolated" else r['bound']
        ci = f"{fmt_n(r['nstar_lo'])}–{fmt_n(r['nstar_hi'])}" if r['status'] == "interpolated" else "–"
        L.append(f"| {r['dataset']} | {r['model']} | {r['condition']} | {r['K']} | {nst} | {ci} | "
                 f"{r['n_min_measured']:,.0f}–{r['n_full']:,} | {r['share_beyond_measured']:.0%} | "
                 f"{fmt_n(r['nstar_extrapolated'])} |")
    L += ["", "K* = reuses of the agent's decision needed before its overhead is repaid; ∞ = the chosen pipeline is "
          "not cheaper than the reference, so no number of reuses repays it. n* is interpolated between measured sizes; "
          "'> n' means the break-even lies beyond the largest measured size (a bound, not an estimate). The extrapolated "
          "column uses log-log fits and is a sensitivity check only."]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", default="results/exp2/summary")
    ap.add_argument("--exp1-cells", default=None, help="Exp 1 per-repeat cells file, e.g. results/exp1/cells.csv")
    ap.add_argument("--cells-energy-col", default=None, help="net-energy column in the cells file, if not detected")
    ap.add_argument("--k", nargs="+", type=float, default=[1, 5, 10], help="reuse counts for n*")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--no-figure", action="store_true")
    a = ap.parse_args()

    summary = Path(a.summary)
    print("Reading")
    d = load_runs(summary)
    C = load_c(summary)
    cells = load_cells(Path(a.exp1_cells), a.cells_energy_col) if a.exp1_cells else None
    ks = [int(k) if float(k).is_integer() else k for k in a.k]

    r = per_run(d, C)
    t = cell_table(r, C)
    ns, fits = nstar_table(r, cells, ks, a.boot, a.seed)
    fit_src = ns["method"].iloc[0] if len(ns) else "-"
    fr = pd.DataFrame([dict(dataset=ds, measure=m, a=fa, b=fb, e_full_j=float(energy_at((fa, fb), N_FULL[ds])))
                       for (ds, m), (fa, fb) in sorted(fits.items())])

    r.to_csv(summary / "breakeven_runs.csv", index=False)
    t.to_csv(summary / "breakeven.csv", index=False)
    ns.to_csv(summary / "breakeven_nstar.csv", index=False)
    fr.to_csv(summary / "breakeven_fits.csv", index=False)
    (summary / "breakeven.md").write_text(digest(t, ns, fit_src, ks), encoding="utf-8")
    if not a.no_figure:
        figure(cells, fits, r, ks, summary)
    print(f"\nWrote breakeven_runs.csv, breakeven.csv, breakeven_nstar.csv, breakeven_fits.csv, breakeven.md"
          f"{'' if a.no_figure else ', fig_breakeven.png/.pdf'} to {summary}")
    print(f"n*: {fit_src}")
    print("\nExponents (net energy vs n): " + ", ".join(f"{ds} {m} {b:.2f}" for (ds, m), (_, b) in sorted(fits.items())
                                                        if m in ("xi", "mic")))
    def ak(v):  # console digest stays ASCII (cp1252 consoles, Tee-Object), as in e2_03
        return fmt_k(v).replace("∞", "inf").replace("–", "-")

    print("\nK* (conditions pooled): best case MIC->xi | realised vs MIC (share never) | vs all four (share never)")
    for _, x in t[t["condition"] == "A+B"].iterrows():
        print(f"  {x['dataset']:9} {x['model']:6} think {x['think_kj']:6.1f} kJ  K*best {ak(x['kstar_best']):>6}  "
              f"vs MIC {ak(x['kstar_mic_median']):>6} ({x['share_never_mic']:.0%})  "
              f"vs all4 {ak(x['kstar_all4_median']):>6} ({x['share_never_all4']:.0%})")
    print("\nn* for K = 1 (conditions pooled), 95 % interval")
    for _, x in ns[(ns["condition"] == "A+B") & (ns["K"] == ks[0])].iterrows():
        if x["status"] == "interpolated":
            print(f"  {x['dataset']:9} {x['model']:6} n* {fmt_n(x['nstar']):>10}  [{fmt_n(x['nstar_lo'])}, "
                  f"{fmt_n(x['nstar_hi'])}]  (measured {x['n_min_measured']:,.0f}-{x['n_full']:,})")
        else:
            print(f"  {x['dataset']:9} {x['model']:6} n* {x['bound']:>10}  (beyond the measured range; "
                  f"extrapolation would give {fmt_n(x['nstar_extrapolated'])})")


if __name__ == "__main__":
    main()

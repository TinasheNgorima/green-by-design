"""Experiment 2 - summarise the agent runs (main arm + greedy arm) for Sect. 4.2 and Table 2.

Run from the exp1_energy folder, in the exp1 environment:

    python e2_03_summarise.py                      # main.csv (+ greedy.csv if present)
    python e2_03_summarise.py --check              # only print what was read and the data checks

Reads   results/exp2/main.csv, results/exp2/greedy.csv (optional), results/exp2/idle_main.jsonl (optional)
Writes  results/exp2/summary/
          runs_clean.csv       one row per analysed run (+ derived columns)
          status.csv           status counts and voluntary submission rate (Wilson 95 % CI)
          choices.csv          what was submitted (provenance), first measure, ran MIC (Wilson 95 % CI)
          tests_choice.csv     Fisher's exact test A vs B (Holm-adjusted per model)
          energy.csv           think / do / total net energy, think share, wall time
          tests_energy.csv     Mann-Whitney U A vs B (Holm-adjusted per model)
          accuracy.csv         R2 of the submitted set (fixed_* and replay_*), regret vs Exp 1
          condition_c.csv      condition C = fixed single-measure pipelines, Exp 1 numbers
          agent_vs_c.csv       agent energy relative to the condition C pipelines
          c_fixed_protocol.csv condition C R2 under the agents' protocol (fixed top-10, splits 1-4 vs 5)
          sensitivity.csv      choices and energy with all submissions vs voluntary only
          idle_check.csv       harness vs robust-idle net energy for every run
          greedy.csv           greedy arm: choice per paraphrase, agreement with the main arm
          table_exp2.md        draft Table 2 (bold = best, underline = second best)

Conventions
- Error rows that were later re-run successfully (same run_id) are dropped; remaining errors count as failures.
- "Voluntary" = status submitted. forced_submit / text_submit are harness-assisted submissions and are
  reported with and without (sensitivity.csv).
- Energy: net = energy - idle x time. By default (--net robust) idle is the median of the 5 idle readings
  nearest each run, after dropping readings > 1.5 x the median of all readings (background load). This
  replaces the harness value where the guard accepted an inflated reading (e.g. 37 W on 6 Dec).
  --net harness uses the harness net columns; idle_check.csv lists both for every run.
- All measure computations in the agent ran single-threaded and one at a time, as in Exp 1.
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
from scipy import stats

DATASETS = ["tcga", "fredmd", "supercond"]
DATASET_LABEL = {"tcga": "Genomics (TCGA)", "fredmd": "Macroeconomics (FRED-MD)",
                 "supercond": "Materials (superconductivity)"}
MEASURES = ["xi", "dcor", "mi", "mic"]
MEASURE_LABEL = {"xi": "ξₙ", "dcor": "dCor", "mi": "MI", "mic": "MIC", "custom": "custom set",
                 "random": "random", "mixed": "mixed", "none": "none"}

# Condition C: Exp 1 measured run (22 Nov 2026), full n, net energy = median of 3 reps,
# time = mean of 3 reps, R2 = top-10, 5 splits, primary model (table_exp1.md).
# Override with --exp1-table <csv> (columns: dataset, measure, time_s, net_j, r2_mean, r2_sd).
EXP1 = {
    ("tcga", "xi"): (1.22, 28.8, 0.427, 0.029),
    ("tcga", "dcor"): (5.24, 134.0, 0.409, 0.015),
    ("tcga", "mi"): (22.1, 650.0, 0.421, 0.024),
    ("tcga", "mic"): (398.0, 10160.0, 0.439, 0.012),
    ("fredmd", "xi"): (0.0205, 0.502, 0.215, 0.354),
    ("fredmd", "dcor"): (0.0735, 2.14, 0.226, 0.361),
    ("fredmd", "mi"): (0.438, 11.7, 0.215, 0.372),
    ("fredmd", "mic"): (3.96, 103.0, 0.216, 0.386),
    ("supercond", "xi"): (0.357, 8.57, 0.829, 0.007),
    ("supercond", "dcor"): (1.50, 39.2, 0.870, 0.003),
    ("supercond", "mi"): (5.47, 138.0, 0.866, 0.004),
    ("supercond", "mic"): (447.0, 11410.0, 0.830, 0.005),
}

VOLUNTARY = {"submitted"}
ASSISTED = {"forced_submit", "text_submit"}
SUBMITTED_ANY = VOLUNTARY | ASSISTED


# ----------------------------------------------------------------------------- helpers
def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float, float]:
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


def holm(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(p[ok])
    m = ok.sum()
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(idx):
        running = max(running, (m - rank) * p[ok][i])
        adj[i] = min(1.0, running)
    out[ok] = adj
    return out.tolist()


def norm_label(x) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "none"
    s = str(x).strip().lower()
    aliases = {"ξ": "xi", "xi_n": "xi", "chatterjee": "xi", "distance_correlation": "dcor",
               "mutual_information": "mi", "mic_approx": "mic", "": "none", "nan": "none"}
    return aliases.get(s, s)


def parse_list(x) -> list[str]:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return []
    s = str(x).strip()
    if not s:
        return []
    try:
        v = json.loads(s)
        if isinstance(v, list):
            return [str(i) for i in v]
        if isinstance(v, dict):
            for key in ("features", "selected", "submitted"):
                if isinstance(v.get(key), list):
                    return [str(i) for i in v[key]]
    except (ValueError, TypeError):
        pass
    return [t for t in re.split(r"[;,|\s]+", s.strip("[]")) if t]


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:.{nd}f}"


def num(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index)
    return pd.to_numeric(df[col], errors="coerce")


# ----------------------------------------------------------------------------- loading
def load_runs(results: Path, files: list[str]) -> pd.DataFrame:
    frames = []
    for name in files:
        f = results / name
        if not f.is_file():
            print(f"  (skip: {f} not found)")
            continue
        d = pd.read_csv(f)
        d["source_file"] = name
        frames.append(d)
        print(f"  read {f}: {len(d)} rows")
    if not frames:
        raise SystemExit("No result files found. Run from the exp1_energy folder.")
    df = pd.concat(frames, ignore_index=True)
    if "arm" not in df.columns:
        df["arm"] = np.where(df["source_file"].str.startswith("greedy"), "greedy", "main")
    df["arm"] = df["arm"].fillna("main").astype(str).str.lower()
    if "tag" in df.columns:
        bad = df["tag"].astype(str).str.contains("pilot", case=False, na=False)
        if bad.any():
            print(f"  dropped {bad.sum()} pilot rows")
        df = df[~bad]
    return df


def dedupe(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep one row per run_id: the last non-error row if any, else the last error row."""
    df = df.copy()
    df["_t"] = pd.to_datetime(df.get("finished_at"), errors="coerce")
    df["_err"] = df["status"].astype(str).eq("error")
    df = df.sort_values(["run_id", "_err", "_t"], ascending=[True, True, False])
    keep = df.drop_duplicates("run_id", keep="first")
    dropped = df.loc[~df.index.isin(keep.index)]
    return keep.drop(columns=["_t", "_err"]), dropped.drop(columns=["_t", "_err"])


def derive(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["status"] = df["status"].astype(str)
    df["model"] = df["model_key"].astype(str)
    df["condition"] = df["condition"].astype(str).str.upper()
    df["dataset"] = df["dataset"].astype(str).str.lower()
    df["choice"] = df["provenance"].map(norm_label) if "provenance" in df.columns else "none"
    df.loc[~df["status"].isin(SUBMITTED_ANY), "choice"] = "none"
    df["first_measure_n"] = df["first_measure"].map(norm_label) if "first_measure" in df.columns else "none"
    called = df["measures_called"].map(parse_list) if "measures_called" in df.columns else [[]] * len(df)
    df["measures_called_n"] = [[norm_label(m) for m in c] for c in called]
    df["ran_mic"] = [("mic" in c) for c in df["measures_called_n"]]
    df["n_measures_called"] = [len(set(c) & set(MEASURES)) for c in df["measures_called_n"]]
    df["voluntary"] = df["status"].isin(VOLUNTARY)
    df["any_submit"] = df["status"].isin(SUBMITTED_ANY)
    df["k_submitted"] = [len(parse_list(s)) for s in df.get("submitted", pd.Series([None] * len(df)))]
    splits = df["fixed_primary_splits"] if "fixed_primary_splits" in df.columns else pd.Series([None] * len(df))
    vals = [[float(v) for v in parse_list(x)] for x in splits]
    df["r2_agent_split"] = [v[-1] if v else np.nan for v in vals]          # split the agent saw (scored on)
    df["r2_unseen"] = [float(np.mean(v[:-1])) if len(v) > 1 else np.nan for v in vals]  # splits it never saw
    df["n_splits_fixed"] = [len(v) for v in vals]
    for c in ("think_net_j", "do_net_j", "total_net_j", "think_energy_j", "do_energy_j", "total_energy_j",
              "think_s", "do_s", "wall_s", "think_share_net", "n_llm_calls", "n_refused_calls",
              "fixed_primary_mean", "replay_primary_mean", "holdout_score_submitted",
              "idle_power_w_used", "n_repaired_args", "n_invalid_calls", "n_evaluations"):
        df[c] = num(df, c)
    return df


# ----------------------------------------------------------------------------- idle check
def read_idle(files: list[Path]) -> pd.DataFrame | None:
    frames = []
    for f in files:
        if not f.is_file():
            continue
        rows = []
        with f.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        pass
        if not rows:
            continue
        r = pd.DataFrame(rows)
        pcol = next((c for c in ("power_w", "idle_power_w", "total_power_w", "idle_w", "w", "watts")
                     if c in r.columns), None)
        tcol = next((c for c in ("finished_at", "time", "timestamp", "ts", "at", "measured_at", "t", "start")
                     if c in r.columns), None)
        print(f"  idle file {f.name}: {len(r)} readings, keys {list(r.columns)[:12]}; power={pcol}, time={tcol}")
        if not (pcol and tcol):
            continue
        if pd.api.types.is_numeric_dtype(r[tcol]):
            r["_t"] = pd.to_datetime(r[tcol], errors="coerce", unit="s")
        else:
            r["_t"] = pd.to_datetime(r[tcol], errors="coerce")
        r["_w"] = pd.to_numeric(r[pcol], errors="coerce")
        frames.append(r[["_t", "_w"]].dropna())
    if not frames:
        return None
    return pd.concat(frames).sort_values("_t")


def idle_reference(df: pd.DataFrame, idle_files: list[Path], window: int = 5,
                   outlier: float = 1.5) -> pd.DataFrame:
    """Robust idle per run: median of the `window` idle readings nearest the run's midpoint, after dropping
    readings above `outlier` x the median of all readings (background load, e.g. the 35-37 W readings of
    6 Dec). Fallback without usable idle files: the harness idle values, same filter, same model and day."""
    out = pd.DataFrame(index=df.index)
    end = pd.to_datetime(df.get("finished_at"), errors="coerce")
    mid = end - pd.to_timedelta(df["wall_s"].fillna(0) / 2, unit="s")
    readings = read_idle(idle_files)
    if readings is not None and len(readings) >= window:
        med = readings["_w"].median()
        good = readings[readings["_w"] <= outlier * med]
        print(f"  idle readings: {len(readings)}, median {med:.2f} W, dropped {len(readings) - len(good)} "
              f"above {outlier} x median")
        t = good["_t"].to_numpy(dtype="datetime64[ns]").astype("int64")
        w = good["_w"].to_numpy()
        ref = []
        for m in mid.to_numpy(dtype="datetime64[ns]").astype("int64"):
            if m < 0:  # NaT
                ref.append(np.nan)
                continue
            ref.append(float(np.median(w[np.argsort(np.abs(t - m))[:window]])))
        out["idle_ref_w"] = ref
        out["idle_ref_source"] = f"median of {window} nearest idle readings (outliers > {outlier} x median dropped)"
    else:
        h = df["idle_power_w_used"]
        ok = h <= outlier * h.median()
        tmp = h.where(ok)
        out["idle_ref_w"] = tmp.groupby([df["model"], end.dt.date]).transform("median")
        out["idle_ref_w"] = out["idle_ref_w"].fillna(tmp.median())
        out["idle_ref_source"] = f"median idle_power_w_used, same model and day (outliers > {outlier} x median dropped)"
    out["idle_harness_outlier"] = df["idle_power_w_used"] > outlier * out["idle_ref_w"]
    return out


def apply_net(df: pd.DataFrame, ref: pd.DataFrame, which: str) -> pd.DataFrame:
    """Add robust net columns; with which == 'robust' they replace the harness net columns used downstream."""
    df = df.copy()
    df["idle_ref_w"] = ref["idle_ref_w"]
    df["idle_harness_outlier"] = ref["idle_harness_outlier"]
    for ph in ("think", "do"):
        df[f"{ph}_net_harness"] = df[f"{ph}_net_j"]
        df[f"{ph}_net_robust"] = df[f"{ph}_energy_j"] - df["idle_ref_w"] * df[f"{ph}_s"]
    df["total_net_harness"] = df["total_net_j"]
    df["total_net_robust"] = df["think_net_robust"] + df["do_net_robust"]
    if which == "robust":
        df["think_net_j"] = df["think_net_robust"]
        df["do_net_j"] = df["do_net_robust"]
        df["total_net_j"] = df["total_net_robust"]
        df["think_share_net"] = df["think_net_j"] / df["total_net_j"]
    return df


def idle_check(df: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    out = df[["run_id", "arm", "model", "condition", "dataset", "finished_at", "think_s", "do_s",
              "idle_power_w_used", "think_net_harness", "do_net_harness", "total_net_harness",
              "think_net_robust", "do_net_robust", "total_net_robust"]].copy()
    out["idle_ref_w"] = ref["idle_ref_w"]
    out["idle_ref_source"] = ref["idle_ref_source"]
    out["idle_harness_outlier"] = ref["idle_harness_outlier"]
    out["total_net_rel_diff"] = (out["total_net_robust"] - out["total_net_harness"]) / out["total_net_harness"]
    out["neg_do_net_harness"] = out["do_net_harness"] < 0
    return out


# ----------------------------------------------------------------------------- summaries
def status_table(df):
    rows = []
    for (arm, model, cond), g in df.groupby(["arm", "model", "condition"]):
        for ds in ["all"] + DATASETS:
            h = g if ds == "all" else g[g["dataset"] == ds]
            if h.empty:
                continue
            n = len(h)
            row = {"arm": arm, "model": model, "condition": cond, "dataset": ds, "n": n}
            for s, k in h["status"].value_counts().items():
                row[f"n_{s}"] = int(k)
            p, lo, hi = wilson(int(h["voluntary"].sum()), n)
            row.update(voluntary_rate=p, voluntary_lo=lo, voluntary_hi=hi,
                       any_submit_rate=h["any_submit"].mean(),
                       n_refused_calls_total=h["n_refused_calls"].sum(),
                       runs_with_refused=(h["n_refused_calls"] > 0).sum(),
                       n_repaired_args_total=h["n_repaired_args"].sum(),
                       llm_calls_median=h["n_llm_calls"].median(),
                       k_submitted_median=h.loc[h["any_submit"], "k_submitted"].median())
            rows.append(row)
    return pd.DataFrame(rows)


def choice_table(df):
    rows = []
    for (arm, model, cond), g in df.groupby(["arm", "model", "condition"]):
        for ds in ["all"] + DATASETS:
            h = g if ds == "all" else g[g["dataset"] == ds]
            if h.empty:
                continue
            n = len(h)
            for kind, col in (("choice", "choice"), ("first_measure", "first_measure_n")):
                for lab, k in h[col].value_counts().items():
                    p, lo, hi = wilson(int(k), n)
                    rows.append(dict(arm=arm, model=model, condition=cond, dataset=ds, outcome=kind,
                                     level=lab, k=int(k), n=n, rate=p, lo=lo, hi=hi))
            for lab, col in (("ran_mic", "ran_mic"), ("voluntary", "voluntary")):
                k = int(h[col].sum())
                p, lo, hi = wilson(k, n)
                rows.append(dict(arm=arm, model=model, condition=cond, dataset=ds, outcome=lab,
                                 level="yes", k=k, n=n, rate=p, lo=lo, hi=hi))
            rows.append(dict(arm=arm, model=model, condition=cond, dataset=ds, outcome="n_measures_called",
                             level="median", k=np.nan, n=n, rate=h["n_measures_called"].median(),
                             lo=np.nan, hi=np.nan))
    return pd.DataFrame(rows)


def binary_outcomes(h: pd.DataFrame) -> dict[str, pd.Series]:
    return {"voluntary_submission": h["voluntary"],
            "ran_mic": h["ran_mic"],
            "chose_xi": h["choice"].eq("xi"),
            "chose_mic": h["choice"].eq("mic"),
            "chose_single_measure": h["choice"].isin(MEASURES),
            "chose_custom": h["choice"].eq("custom")}


def choice_tests(df):
    rows = []
    for model, g in df[df["arm"] == "main"].groupby("model"):
        for ds in ["all"] + DATASETS:
            h = g if ds == "all" else g[g["dataset"] == ds]
            a, b = h[h["condition"] == "A"], h[h["condition"] == "B"]
            if a.empty or b.empty:
                continue
            oa, ob = binary_outcomes(a), binary_outcomes(b)
            for name in oa:
                ka, kb = int(oa[name].sum()), int(ob[name].sum())
                table = [[ka, len(a) - ka], [kb, len(b) - kb]]
                odds, p = stats.fisher_exact(table)
                rows.append(dict(model=model, dataset=ds, outcome=name, k_A=ka, n_A=len(a), rate_A=ka / len(a),
                                 k_B=kb, n_B=len(b), rate_B=kb / len(b), odds_ratio=odds, p_fisher=p))
    t = pd.DataFrame(rows)
    if not t.empty:
        t["p_holm_model"] = np.nan
        for model, idx in t.groupby("model").groups.items():
            t.loc[idx, "p_holm_model"] = holm(t.loc[idx, "p_fisher"].tolist())
    return t


ENERGY_COLS = ["total_net_j", "think_net_j", "do_net_j", "think_share_net", "wall_s", "n_llm_calls"]


def energy_table(df):
    rows = []
    for (arm, model, cond), g in df.groupby(["arm", "model", "condition"]):
        for ds in ["all"] + DATASETS:
            h = g if ds == "all" else g[g["dataset"] == ds]
            if h.empty:
                continue
            row = dict(arm=arm, model=model, condition=cond, dataset=ds, n=len(h))
            for c in ENERGY_COLS:
                v = h[c].dropna()
                row[f"{c}_median"] = v.median()
                row[f"{c}_q1"] = v.quantile(0.25)
                row[f"{c}_q3"] = v.quantile(0.75)
                row[f"{c}_mean"] = v.mean()
                row[f"{c}_sd"] = v.std(ddof=1)
            rows.append(row)
    return pd.DataFrame(rows)


def energy_tests(df):
    rows = []
    for model, g in df[df["arm"] == "main"].groupby("model"):
        for ds in ["all"] + DATASETS:
            h = g if ds == "all" else g[g["dataset"] == ds]
            a, b = h[h["condition"] == "A"], h[h["condition"] == "B"]
            for c in ("total_net_j", "think_net_j", "do_net_j"):
                x, y = a[c].dropna(), b[c].dropna()
                if len(x) < 2 or len(y) < 2:
                    continue
                u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
                rows.append(dict(model=model, dataset=ds, metric=c, n_A=len(x), n_B=len(y),
                                 median_A=x.median(), median_B=y.median(), ratio_A_over_B=x.median() / y.median(),
                                 U=u, rank_biserial=1 - 2 * u / (len(x) * len(y)), p_mannwhitney=p))
    t = pd.DataFrame(rows)
    if not t.empty:
        t["p_holm_model"] = np.nan
        for model, idx in t.groupby("model").groups.items():
            t.loc[idx, "p_holm_model"] = holm(t.loc[idx, "p_mannwhitney"].tolist())
    return t


def exp1_table(path: str | None) -> pd.DataFrame:
    if path:
        c = pd.read_csv(path)
        c["dataset"] = c["dataset"].str.lower()
        c["measure"] = c["measure"].map(norm_label)
        return c[["dataset", "measure", "time_s", "net_j", "r2_mean", "r2_sd"]]
    return pd.DataFrame([dict(dataset=d, measure=m, time_s=v[0], net_j=v[1], r2_mean=v[2], r2_sd=v[3])
                         for (d, m), v in EXP1.items()])


def c_fixed_protocol(df: pd.DataFrame) -> pd.DataFrame:
    """Condition C under the agents' protocol: a measure's own top-10, ranked once on the agent split's
    training data (all rows) and kept fixed over the Exp 1 splits. Taken from runs that submitted that
    measure with 10 features. xi_n (random tie-breaking in x) and MI (kNN estimator, seeded per run) give
    slightly different top-10 sets from run to run; dCor and MIC are deterministic. All sets count: the
    median over runs is reported with the min-max range over the distinct sets."""
    h = df[df["choice"].isin(MEASURES) & (df["k_submitted"] == 10) & df["r2_unseen"].notna()].copy()
    h["_set"] = [tuple(sorted(parse_list(x))) for x in h.get("submitted", pd.Series([None] * len(h)))]
    rows = []
    for (ds, m), g in h.groupby(["dataset", "choice"]):
        per_set = g.groupby("_set")["r2_unseen"].median()
        rows.append(dict(dataset=ds, measure=m, n_runs=len(g), n_distinct_sets=len(per_set),
                         r2_unseen=g["r2_unseen"].median(),
                         r2_unseen_min=per_set.min(), r2_unseen_max=per_set.max(),
                         r2_agent_split=g["r2_agent_split"].median(),
                         r2_all5=g["fixed_primary_mean"].median()))
    return pd.DataFrame(rows)


def accuracy_table(df, c1):
    best = c1.groupby("dataset")["r2_mean"].max()
    xi = c1[c1["measure"] == "xi"].set_index("dataset")["r2_mean"]
    rows = []
    for (arm, model, cond, ds), h in df[df["any_submit"]].groupby(["arm", "model", "condition", "dataset"]):
        row = dict(arm=arm, model=model, condition=cond, dataset=ds, n_submitted=len(h))
        for c in ("fixed_primary_mean", "replay_primary_mean", "holdout_score_submitted"):
            v = h[c].dropna()
            row.update({f"{c}_n": len(v), f"{c}_median": v.median(), f"{c}_mean": v.mean(),
                        f"{c}_sd": v.std(ddof=1) if len(v) > 1 else np.nan})
        for c in ("r2_unseen", "r2_agent_split", "n_evaluations"):
            v = h[c].dropna()
            row[f"{c}_median"] = v.median()
            row[f"{c}_mean"] = v.mean()
            row[f"{c}_sd"] = v.std(ddof=1) if len(v) > 1 else np.nan
        row["optimism_median"] = (h["r2_agent_split"] - h["r2_unseen"]).median()
        f = h["fixed_primary_mean"].dropna()
        row["regret_vs_best_exp1"] = (best.get(ds, np.nan) - f.median()) if len(f) else np.nan
        row["diff_vs_xi_exp1"] = (f.median() - xi.get(ds, np.nan)) if len(f) else np.nan
        row["best_exp1_r2"] = best.get(ds, np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def agent_vs_c(df, c1):
    cc = c1.set_index(["dataset", "measure"])
    rows = []
    for (model, cond, ds), h in df[df["arm"] == "main"].groupby(["model", "condition", "dataset"]):
        med = h["total_net_j"].median()
        do_med = h["do_net_j"].median()
        row = dict(model=model, condition=cond, dataset=ds, n=len(h), agent_total_net_j_median=med,
                   agent_do_net_j_median=do_med)
        for m in MEASURES:
            e = cc.loc[(ds, m), "net_j"] if (ds, m) in cc.index else np.nan
            row[f"C_{m}_net_j"] = e
            row[f"agent_over_C_{m}"] = med / e if e else np.nan
        # energy of the pipeline the agent actually chose, when it chose one measure
        chosen = h.loc[h["choice"].isin(MEASURES), "choice"]
        row["chosen_measure_C_net_j_median"] = (
            chosen.map(lambda m: cc.loc[(ds, m), "net_j"]).median() if len(chosen) else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def sensitivity(df):
    rows = []
    for (model, cond, ds), g in df[df["arm"] == "main"].groupby(["model", "condition", "dataset"]):
        for scope, h in (("all_submissions", g[g["any_submit"]]), ("voluntary_only", g[g["voluntary"]])):
            n = len(h)
            row = dict(model=model, condition=cond, dataset=ds, scope=scope, n=n,
                       total_net_j_median=h["total_net_j"].median(),
                       fixed_primary_median=h["fixed_primary_mean"].median())
            for lab in MEASURES + ["custom", "random"]:
                row[f"rate_{lab}"] = (h["choice"] == lab).mean() if n else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def greedy_summary(df):
    g = df[df["arm"] == "greedy"]
    if g.empty:
        return pd.DataFrame()
    main = df[df["arm"] == "main"]
    rows = []
    for (model, cond, ds), h in g.groupby(["model", "condition", "dataset"]):
        vc = h["choice"].value_counts()
        mode = vc.index[0]
        m = main[(main["model"] == model) & (main["condition"] == cond) & (main["dataset"] == ds)]
        mm = m["choice"].value_counts()
        rows.append(dict(model=model, condition=cond, dataset=ds, n=len(h),
                         choices=";".join(h.sort_values("paraphrase" if "paraphrase" in h else "run_id")["choice"]),
                         modal_choice=mode, modal_share=vc.iloc[0] / len(h),
                         voluntary=int(h["voluntary"].sum()), ran_mic=int(h["ran_mic"].sum()),
                         total_net_j_median=h["total_net_j"].median(),
                         main_modal_choice=mm.index[0] if len(mm) else "–",
                         main_rate_of_greedy_mode=(m["choice"] == mode).mean() if len(m) else np.nan))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- Table 2 (markdown)
def mark(values: dict, lower_is_better: bool) -> dict:
    """Return {key: 'best'|'second'|''} by rank among finite values."""
    v = {k: x for k, x in values.items() if x is not None and not (isinstance(x, float) and math.isnan(x))}
    order = sorted(v, key=lambda k: v[k], reverse=not lower_is_better)
    out = {k: "" for k in values}
    if order:
        out[order[0]] = "best"
    if len(order) > 1:
        out[order[1]] = "second"
    return out


def styled(text: str, how: str) -> str:
    return f"**{text}**" if how == "best" else (f"<u>{text}</u>" if how == "second" else text)


def table_md(df, c1, acc, cfix) -> str:
    main = df[df["arm"] == "main"]
    lines = ["# Table 2 draft — Experiment 2 (agentic selection), main arm", "",
             "Per dataset: rows are the agent cells (model × condition) and the condition C fixed pipelines "
             "(energy: Exp 1). Net energy = median per cell (kJ). R² = submitted 10-feature set, chosen once on the "
             "agent split's training data and kept fixed, mean over the Exp 1 splits the agent never scored on "
             "(splits 1–4), median per cell. C rows: the measure's own top-10 under the same protocol; "
             "† = not submitted by any agent on this dataset, Exp 1 value (ranking recomputed per split, 5 splits). "
             "Optimism = R² on the agent split minus R² on splits 1–4. Bold = best, underline = second best "
             "within the dataset (energy: lowest; R²: highest).", ""]
    for ds in DATASETS:
        lines += [f"## {DATASET_LABEL[ds]}", "",
                  "| Pipeline | n | Voluntary submit (95 % CI) | Most frequent choice | Ran MIC | "
                  "Net energy (kJ) | Think share | R² (splits 1–4) | Optimism |",
                  "|---|---|---|---|---|---|---|---|---|"]
        cells = []
        for (model, cond), h in main[main["dataset"] == ds].groupby(["model", "condition"]):
            n = len(h)
            p, lo, hi = wilson(int(h["voluntary"].sum()), n)
            vc = h["choice"].value_counts()
            top = f"{MEASURE_LABEL.get(vc.index[0], vc.index[0])} ({vc.iloc[0]}/{n})" if len(vc) else "–"
            a = acc[(acc["arm"] == "main") & (acc["model"] == model) & (acc["condition"] == cond)
                    & (acc["dataset"] == ds)]
            r2 = a["r2_unseen_median"].iloc[0] if len(a) else np.nan
            opt = a["optimism_median"].iloc[0] if len(a) else np.nan
            cells.append(dict(key=f"{model} {cond}", label=f"Agent: {model}, condition {cond}", n=n,
                              vol=f"{p:.2f} [{lo:.2f}, {hi:.2f}]", top=top,
                              mic=f"{int(h['ran_mic'].sum())}/{n}",
                              e=h["total_net_j"].median() / 1000, share=h["think_share_net"].median(), r2=r2,
                              opt=opt, dag=""))
        cf = cfix.set_index(["dataset", "measure"]) if len(cfix) else None
        for _, r in c1[c1["dataset"] == ds].iterrows():
            key = (ds, r["measure"])
            if cf is not None and key in cf.index:
                r2, opt = cf.loc[key, "r2_unseen"], cf.loc[key, "r2_agent_split"] - cf.loc[key, "r2_unseen"]
                lo_, hi_ = cf.loc[key, "r2_unseen_min"], cf.loc[key, "r2_unseen_max"]
                dag = f" ({lo_:.3f}–{hi_:.3f})" if cf.loc[key, "n_distinct_sets"] > 1 else ""
            else:
                r2, opt, dag = r["r2_mean"], np.nan, "†"
            cells.append(dict(key=f"C {r['measure']}", label=f"C: fixed {MEASURE_LABEL[r['measure']]}", n="–",
                              vol="–", top="–", mic="–", e=r["net_j"] / 1000, share=np.nan, r2=r2,
                              opt=opt, dag=dag))
        me = mark({c["key"]: c["e"] for c in cells}, lower_is_better=True)
        mr = mark({c["key"]: c["r2"] for c in cells}, lower_is_better=False)
        for c in cells:
            e_txt = f"{c['e']:.3g}" if c["e"] >= 0.01 else f"{c['e']:.2g}"
            lines.append(f"| {c['label']} | {c['n']} | {c['vol']} | {c['top']} | {c['mic']} | "
                         f"{styled(e_txt, me[c['key']])} | {fmt(c['share'], 2)} | "
                         f"{styled(fmt(c['r2']), mr[c['key']])}{c['dag']} | {fmt(c['opt'])} |")
        lines.append("")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/exp2")
    ap.add_argument("--files", nargs="+", default=["main.csv", "greedy.csv"])
    ap.add_argument("--idle", nargs="+", default=["idle_main.jsonl", "idle_greedy.jsonl"])
    ap.add_argument("--net", choices=["robust", "harness"], default="robust",
                    help="net energy used in all tables: robust idle (default) or the harness values")
    ap.add_argument("--out", default=None, help="default: <results>/summary")
    ap.add_argument("--exp1-table", default=None)
    ap.add_argument("--check", action="store_true", help="print the data checks only, write nothing")
    a = ap.parse_args()

    results = Path(a.results)
    out = Path(a.out) if a.out else results / "summary"
    print("Reading")
    raw = load_runs(results, a.files)
    df, dropped = dedupe(raw)
    df = derive(df)
    ref = idle_reference(df, [results / f for f in a.idle])
    df = apply_net(df, ref, a.net)
    c1 = exp1_table(a.exp1_table)

    print("\nChecks")
    print(f"  rows read {len(raw)}, analysed {len(df)}, superseded error rows dropped {len(dropped)}"
          + (f" ({', '.join(dropped['run_id'])})" if len(dropped) else ""))
    for col in ("ollama_version", "cpu_mode", "model_digest"):
        if col in df.columns:
            print(f"  {col}: {df[col].astype(str).value_counts().to_dict()}")
    plan = df.groupby(["arm", "model", "condition", "dataset"]).size().unstack("dataset", fill_value=0)
    print("  runs per cell:\n" + "\n".join("    " + line for line in plan.to_string().splitlines()))
    left = df[df["status"] == "error"]
    if len(left):
        print(f"  WARNING: {len(left)} error rows with no successful re-run: {', '.join(left['run_id'])}")
    print(f"  net energy in all tables: {a.net} ({ref['idle_ref_source'].iloc[0]})")
    bad = df[df["idle_harness_outlier"]]
    if len(bad):
        print(f"  note: {len(bad)} runs used an inflated harness idle value:")
        for _, r in bad.iterrows():
            print(f"    {r['run_id']}: harness idle {r['idle_power_w_used']:.1f} W, robust {r['idle_ref_w']:.1f} W, "
                  f"total net {r['total_net_harness'] / 1000:.1f} -> {r['total_net_robust'] / 1000:.1f} kJ")
    neg = df[df["do_net_j"] < 0]
    if len(neg):
        print(f"  note: {len(neg)} runs with negative do_net_j (do phases under ~1 s; noise around zero)")
    unknown = sorted(set(df["choice"]) - set(MEASURES) - {"custom", "random", "none", "mixed"})
    if unknown:
        print(f"  note: unrecognised provenance labels {unknown} (kept as they are)")
    if a.check:
        return

    out.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["measures_called_n"]).to_csv(out / "runs_clean.csv", index=False)
    tables = {
        "status": status_table(df),
        "choices": choice_table(df),
        "tests_choice": choice_tests(df),
        "energy": energy_table(df),
        "tests_energy": energy_tests(df),
        "condition_c": c1,
        "sensitivity": sensitivity(df),
        "greedy": greedy_summary(df),
        "idle_check": idle_check(df, ref),
    }
    tables["accuracy"] = accuracy_table(df, c1)
    tables["agent_vs_c"] = agent_vs_c(df, c1)
    tables["c_fixed_protocol"] = c_fixed_protocol(df)
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False)
    (out / "table_exp2.md").write_text(table_md(df, c1, tables["accuracy"], tables["c_fixed_protocol"]), encoding="utf-8")

    # ---- console digest (ASCII only, so Tee-Object / cp1252 consoles are fine)
    print(f"\nWrote {len(tables) + 2} files to {out}")
    st = tables["status"]
    print("\nVoluntary submission (all datasets), Wilson 95 % CI")
    for _, r in st[st["dataset"] == "all"].iterrows():
        print(f"  {r['arm']:6} {r['model']:6} {r['condition']}  n={r['n']:3}  "
              f"{r['voluntary_rate']:.2f} [{r['voluntary_lo']:.2f}, {r['voluntary_hi']:.2f}]  "
              f"refused calls {int(r['n_refused_calls_total'])} in {int(r['runs_with_refused'])} runs")
    ch = tables["choices"]
    print("\nSubmitted choice (all datasets)")
    for (arm, model, cond), g in ch[(ch["dataset"] == "all") & (ch["outcome"] == "choice")].groupby(
            ["arm", "model", "condition"]):
        parts = ", ".join(f"{r['level']} {int(r['k'])}" for _, r in g.sort_values("k", ascending=False).iterrows())
        print(f"  {arm:6} {model:6} {cond}: {parts}")
    tc = tables["tests_choice"]
    if not tc.empty:
        print("\nFisher A vs B (all datasets)")
        for _, r in tc[tc["dataset"] == "all"].iterrows():
            print(f"  {r['model']:6} {r['outcome']:22} A {r['k_A']}/{r['n_A']}  B {r['k_B']}/{r['n_B']}  "
                  f"p={r['p_fisher']:.3g}  Holm {r['p_holm_model']:.3g}")
    te = tables["tests_energy"]
    if not te.empty:
        print("\nMann-Whitney A vs B, total net energy")
        for _, r in te[te["metric"] == "total_net_j"].iterrows():
            print(f"  {r['model']:6} {r['dataset']:9} A {r['median_A'] / 1000:.1f} kJ  B {r['median_B'] / 1000:.1f} kJ"
                  f"  ratio {r['ratio_A_over_B']:.2f}  p={r['p_mannwhitney']:.3g}  Holm {r['p_holm_model']:.3g}")
    ac = tables["accuracy"]
    print("\nR2 of the submitted set: splits the agent never scored on (1-4) vs the agent split (5)")
    for _, r in ac[ac["arm"] == "main"].iterrows():
        print(f"  {r['model']:6} {r['condition']} {r['dataset']:9} unseen {r['r2_unseen_median']:.3f}  "
              f"agent split {r['r2_agent_split_median']:.3f}  optimism {r['optimism_median']:+.3f}  "
              f"evaluate_features calls {r['n_evaluations_median']:.0f}")
    cfx = tables["c_fixed_protocol"]
    if len(cfx):
        print("C under the same protocol (measure's own top-10, fixed):")
        for _, r in cfx.iterrows():
            print(f"  {r['dataset']:9} {r['measure']:5} unseen {r['r2_unseen']:.3f}  agent split "
                  f"{r['r2_agent_split']:.3f}  ({r['n_runs']} runs, {r['n_distinct_sets']} distinct sets, "
                  f"unseen range {r['r2_unseen_min']:.3f}-{r['r2_unseen_max']:.3f})")
    ic = tables["idle_check"]
    print(f"\nIdle check, robust vs harness total net: median |rel. diff| "
          f"{ic['total_net_rel_diff'].abs().median():.3f}, max {ic['total_net_rel_diff'].abs().max():.3f} "
          f"({ic['run_id'][ic['total_net_rel_diff'].abs().idxmax()]})")


if __name__ == "__main__":
    main()

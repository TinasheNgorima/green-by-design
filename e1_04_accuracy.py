"""Experiment 1, step 4: downstream accuracy and selection stability (for Fig. 2).

For each dataset and each split: rank the features on the TRAINING rows only,
keep the top k, fit one fixed model (HistGradientBoosting, sklearn defaults) and
score it on the test rows. Nothing here is energy-metered; energy per ranking
comes from e1_02 and is joined in for the draft Fig. 2.

  - Two models on the same rankings: 'hgb' (gradient boosting, sklearn defaults) and 'ridge'
    (standardised ridge, alpha by internal CV). accuracy.primary_model picks the one shown in
    Fig. 2 per dataset; the other is a robustness check.
  - Regression targets: R^2.  Classification targets: balanced accuracy.
  - Datasets listed under accuracy.time_ordered use expanding-window splits
    (train = past, test = the following block), so no future rows leak into
    training. Rows must be in date order in the processed .npz.
  - Other datasets use repeated random 80/20 splits (stratified for classification).
  - Baselines: all features (no selection) and k random features.
  - Stability: mean pairwise Jaccard index of the top-k sets across splits.

Outputs (results/exp1/):
  accuracy_splits.csv    one row per dataset x split x method x k
  accuracy_summary.csv   mean and SD over splits, plus stability
  fig2_energy_accuracy.png   draft Fig. 2 (needs summary.csv from e1_03)

  python e1_04_accuracy.py
  python e1_04_accuracy.py --datasets fredmd --measures xi dcor --n-splits 2   # quick test
"""
from __future__ import annotations
import os as _os, pathlib as _pl
_os.chdir(_pl.Path(__file__).resolve().parent)  # all paths in configs and defaults are relative to the repo root

import argparse
import itertools
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from exp1.data import load_dates, load_prepared
from exp1.measures import build_scorer, rank_features


# --------------------------------------------------------------------------- splits
def make_splits(n: int, y: np.ndarray, task: str, time_ordered: bool, n_splits: int,
                test_size: float, seed: int):
    from sklearn.model_selection import ShuffleSplit, StratifiedShuffleSplit, TimeSeriesSplit

    if time_ordered:
        tss = TimeSeriesSplit(n_splits=n_splits, test_size=max(1, int(round(test_size * n / 2))))
        return list(tss.split(np.zeros(n)))
    if task == "classification":
        ss = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=seed)
        return list(ss.split(np.zeros(n), y))
    ss = ShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=seed)
    return list(ss.split(np.zeros(n)))


# --------------------------------------------------------------------------- model
def make_model(name: str, task: str, kw: dict, seed: int):
    """'hgb': histogram gradient boosting (sklearn defaults); 'ridge': standardised ridge with
    alpha chosen by internal CV (regression) or L2 logistic regression (classification)."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if name == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        cls = HistGradientBoostingClassifier if task == "classification" else HistGradientBoostingRegressor
        return cls(random_state=seed, **kw)
    if name == "ridge":
        if task == "classification":
            from sklearn.linear_model import LogisticRegression
            return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, **kw))
        from sklearn.linear_model import RidgeCV
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13), **kw))
    raise ValueError(f"unknown model {name!r}")


def fit_score(Xtr, ytr, Xte, yte, task: str, model: str, model_kw: dict, seed: int) -> float:
    from sklearn.metrics import balanced_accuracy_score, r2_score

    m = make_model(model, task, model_kw, seed).fit(Xtr, ytr)
    if task == "classification":
        return float(balanced_accuracy_score(yte, m.predict(Xte)))
    return float(r2_score(yte, m.predict(Xte)))


def _job(args):
    """One (dataset, split, method) job: rank on train, then score every k."""
    warnings.filterwarnings("ignore")
    (ds, split_id, method, X, y, task, tr, te, ks, mparams, models, seed) = args
    rng = np.random.default_rng(seed)
    p = X.shape[1]
    rows = []
    t0 = time.perf_counter()
    if method == "all_features":
        order = np.arange(p)
        ks_here = [p]
    elif method == "random_k":
        order = rng.permutation(p)
        ks_here = ks
    else:
        scorer = build_scorer(method, mparams, task == "classification")
        scores = rank_features(X[tr], y[tr], scorer, rng)
        scores = np.nan_to_num(scores, nan=-np.inf)
        order = np.argsort(-scores, kind="stable")
        ks_here = ks
    rank_s = time.perf_counter() - t0
    for (k, (model, model_kw)) in itertools.product(ks_here, models.items()):
        cols = np.sort(order[:k])
        score = fit_score(X[np.ix_(tr, cols)], y[tr], X[np.ix_(te, cols)], y[te], task, model,
                          model_kw or {}, seed)
        rows.append({"dataset": ds, "split": split_id, "method": method, "k": int(k), "model": model,
                     "score": score, "metric": "balanced_accuracy" if task == "classification" else "r2",
                     "n_train": len(tr), "n_test": len(te), "p": p,
                     "ranking_wall_s": rank_s, "selected": ";".join(map(str, cols.tolist()))})
    return rows


def jaccard_stability(sets: list[set]) -> float:
    if len(sets) < 2:
        return float("nan")
    vals = [len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2) if a | b]
    return float(np.mean(vals)) if vals else float("nan")


# --------------------------------------------------------------------------- Fig. 2 draft
LABELS = {"xi": r"$\xi_n$", "dcor": "dCor", "mi": "MI", "mic": "MIC"}
# reference categorical palette, fixed order (slots 1-4); markers carry identity in greyscale print
STYLE = {"xi": ("#2a78d6", "o"), "dcor": ("#eb6834", "s"), "mi": ("#1baf7a", "^"), "mic": ("#eda100", "D")}


def draft_fig2(acc: pd.DataFrame, energy_csv: Path, out: Path, k: int, primary: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    en = pd.read_csv(energy_csv)
    dsets = [d for d in sorted(acc["dataset"].unique()) if d in set(en["dataset"])]
    if not dsets:
        print("  no overlap between accuracy and energy datasets; Fig. 2 skipped")
        return
    fig, axes = plt.subplots(1, len(dsets), figsize=(3.6 * len(dsets), 3.2), squeeze=False)
    for ax, letter, ds in zip(axes[0], "abcdefgh", dsets):
        pm = primary.get(ds, primary.get("default", "hgb"))
        acc_ds = acc[(acc["dataset"] == ds) & (acc["model"] == pm)]
        a = acc_ds[acc_ds["k"] == k].set_index("method")
        e = en[en["dataset"] == ds]
        pts = []
        for m in [m for m in STYLE if m in a.index]:
            em = e[e["measure"] == m]
            if em.empty:
                continue
            row = em.loc[em["n"].idxmax()]  # energy at the largest n measured
            pts.append((m, row["energy_per_ranking_j_mean"], a.loc[m, "score_mean"], a.loc[m, "score_std"]))
        for m, ej, s, sd in pts:
            c, mk = STYLE[m]
            ax.errorbar(ej, s, yerr=sd, fmt=mk, color=c, ms=8, capsize=2, lw=1.5,
                        mec="white", mew=1.5, label=LABELS[m], zorder=3)
        # Pareto front: lower energy and higher score are both better
        front, best = [], -np.inf
        for m, ej, s, _ in sorted(pts, key=lambda t: t[1]):
            if s > best:
                front.append((ej, s)); best = s
        if len(front) > 1:
            fx, fy = zip(*front)
            ax.step(fx, fy, where="post", color="#555555", lw=1, ls="--", zorder=2)
        if "all_features" in acc_ds["method"].values:
            ref = acc_ds[acc_ds["method"] == "all_features"]["score_mean"].iloc[0]
            ax.axhline(ref, color="#999999", lw=1, ls=":", zorder=1)
        ax.set_xscale("log")
        ax.set_title(f"{letter}  {ds} ({pm})", loc="left", fontsize=10)
        ax.set_xlabel("energy per ranking (J, log scale)")
        ax.grid(alpha=0.25, lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    metric = acc["metric"].iloc[0]
    axes[0][0].set_ylabel(f"test {'$R^2$' if metric == 'r2' else 'balanced accuracy'} (top {k})")
    axes[0][-1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    print(f"  draft Fig. 2 -> {out}  (dashed: Pareto front; dotted: all features)")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp1_energy.yaml")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--measures", nargs="*")
    ap.add_argument("--n-splits", type=int)
    ap.add_argument("--max-features", type=int, help="cap p (for quick tests only)")
    ap.add_argument("--out", default="results/exp1")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    acfg, rt = cfg["accuracy"], cfg["runtime"]
    datasets = args.datasets or list(cfg["data"]["datasets"])
    measures = args.measures or acfg["measures"]
    n_splits = args.n_splits or acfg["n_splits"]
    methods = measures + list(acfg.get("baselines") or [])
    models = acfg.get("models") or {"hgb": {}}
    primary = acfg.get("primary_model") or {"default": "hgb"}
    seed0 = rt["base_seed"]

    jobs = []
    for ds in datasets:
        path = f"{cfg['data']['processed_dir']}/{ds}.npz"
        X, y, names, task = load_prepared(path)
        if args.max_features:
            X = X[:, : args.max_features]
        time_ordered = ds in (acfg.get("time_ordered") or [])
        if time_ordered:
            dates = load_dates(path)
            if dates is None:
                print(f"  WARNING [{ds}]: no row dates in the processed file, so date order is ASSUMED. "
                      f"Check that the KsaaiP2 file keeps rows in time order (see README).")
            else:
                order = np.argsort(pd.to_datetime(dates).values, kind="stable")
                if not np.array_equal(order, np.arange(len(order))):
                    print(f"  [{ds}]: rows were not in date order; sorted by date")
                X, y = X[order], y[order]
                print(f"  [{ds}]: time-ordered splits over {dates[order][0]} ... {dates[order][-1]}")
        cap = (acfg.get("max_n") or {}).get(ds)
        if cap and X.shape[0] > cap and not time_ordered:
            idx = np.sort(np.random.default_rng(seed0).choice(X.shape[0], cap, replace=False))
            X, y = X[idx], y[idx]
        X, y = np.ascontiguousarray(X), np.ascontiguousarray(y)
        ks = sorted({min(k, X.shape[1]) for k in acfg["top_k"]})
        splits = make_splits(X.shape[0], y, task, time_ordered, n_splits, acfg["test_size"], seed0)
        print(f"[{ds}] n={X.shape[0]} p={X.shape[1]} task={task} "
              f"splits={'time-ordered' if time_ordered else 'random'} x{len(splits)}  k={ks}")
        for (i, (tr, te)), m in itertools.product(enumerate(splits), methods):
            jobs.append((ds, i, m, X, y, task, tr, te, ks, cfg["measures"].get(m, {}), models,
                         seed0 + 1000 * i))

    n_jobs = int(acfg.get("n_jobs", 1))
    t0 = time.perf_counter()
    if n_jobs > 1:
        from joblib import Parallel, delayed
        results = Parallel(n_jobs=n_jobs, verbose=5)(delayed(_job)(j) for j in jobs)
    else:
        results = []
        for i, j in enumerate(jobs, 1):
            results.append(_job(j))
            sc = "  ".join(f"{r['model']}={r['score']:.3f}" for r in results[-1] if r["k"] == results[-1][0]["k"])
            r = results[-1][0]
            print(f"  [{i}/{len(jobs)}] {r['dataset']:9s} split {r['split']}  {r['method']:12s} "
                  f"k={r['k']}: {sc}  rank {r['ranking_wall_s']:.1f} s", flush=True)
    df = pd.DataFrame([r for rows in results for r in rows])

    # summary + stability
    g = df.groupby(["dataset", "model", "method", "k", "metric"])
    summ = g["score"].agg(score_mean="mean", score_std="std", n_splits="count").reset_index()
    summ["primary"] = [primary.get(d, primary.get("default", "hgb")) == md
                       for d, md in zip(summ["dataset"], summ["model"])]
    summ["stability_jaccard"] = [
        jaccard_stability([set(s.split(";")) for s in df.loc[idx, "selected"]]) if m not in ("all_features",) else np.nan
        for (ds, _mdl, m, k, _), idx in g.groups.items()
    ]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "accuracy_splits.csv", index=False)
    summ.to_csv(out / "accuracy_summary.csv", index=False)
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"done in {time.perf_counter() - t0:.0f} s -> {out}/accuracy_*.csv")

    if (out / "summary.csv").is_file():
        draft_fig2(summ, out / "summary.csv", out / "fig2_energy_accuracy.png", k=min(acfg["top_k"]),
                   primary=primary)
    else:
        print("  results/exp1/summary.csv not found (run e1_03 first); Fig. 2 skipped")

    if not args.no_mlflow:
        import mlflow
        mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
        mlflow.set_experiment(acfg.get("experiment", "exp1_accuracy"))
        with mlflow.start_run(run_name=f"exp1_acc_{time.strftime('%Y%m%d_%H%M')}"):
            mlflow.log_artifact(args.config, "config")
            mlflow.log_params({"datasets": ",".join(datasets), "methods": ",".join(methods),
                               "n_splits": n_splits, "top_k": ",".join(map(str, acfg["top_k"])),
                               "test_size": acfg["test_size"], "models": ",".join(models),
                               "primary_model": str(primary)})
            for _, r in summ.iterrows():
                key = f"{r['dataset']}_{r['model']}_{r['method']}_k{r['k']}"
                mlflow.log_metric(f"{key}_score_mean", r["score_mean"])
                if pd.notna(r["stability_jaccard"]):
                    mlflow.log_metric(f"{key}_jaccard", r["stability_jaccard"])
            for f in ("accuracy_splits.csv", "accuracy_summary.csv", "fig2_energy_accuracy.png"):
                if (out / f).is_file():
                    mlflow.log_artifact(str(out / f), "accuracy")


if __name__ == "__main__":
    main()

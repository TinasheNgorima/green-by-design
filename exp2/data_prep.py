"""Datasets and splits for Exp 2, prepared exactly as e1_04_accuracy.main() prepares them.

Same processed .npz, same date sort for time-ordered datasets, same optional max_n cap,
same make_splits() call and seed, so split i here is split i in accuracy_splits.csv.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from exp1.data import load_dates, load_prepared


@dataclass
class Prepared:
    name: str
    X: np.ndarray
    y: np.ndarray
    names: list[str]
    task: str
    time_ordered: bool
    splits: list            # list of (train_idx, test_idx), identical to e1_04
    primary_model: str
    secondary_model: str | None
    models: dict            # model name -> kwargs, from the Exp 1 accuracy config


def prepare(cfg1: dict, ds: str, quiet: bool = False) -> Prepared:
    from e1_04_accuracy import make_splits     # the Exp 1 function itself

    acfg, rt = cfg1["accuracy"], cfg1["runtime"]
    seed0 = rt["base_seed"]
    path = f"{cfg1['data']['processed_dir']}/{ds}.npz"
    X, y, names, task = load_prepared(path)
    time_ordered = ds in (acfg.get("time_ordered") or [])
    if time_ordered:
        dates = load_dates(path)
        if dates is None:
            if not quiet:
                print(f"  WARNING [{ds}]: no row dates in the processed file, so date order is ASSUMED")
        else:
            order = np.argsort(pd.to_datetime(dates).values, kind="stable")
            X, y = X[order], y[order]
    cap = (acfg.get("max_n") or {}).get(ds)
    if cap and X.shape[0] > cap and not time_ordered:
        idx = np.sort(np.random.default_rng(seed0).choice(X.shape[0], cap, replace=False))
        X, y = X[idx], y[idx]
    X, y = np.ascontiguousarray(X), np.ascontiguousarray(y)
    splits = make_splits(X.shape[0], y, task, time_ordered, acfg["n_splits"], acfg["test_size"], seed0)
    models = acfg.get("models") or {"hgb": {}}
    primary = acfg.get("primary_model") or {"default": "hgb"}
    pm = primary.get(ds, primary.get("default", "hgb"))
    others = [m for m in models if m != pm]
    return Prepared(ds, X, y, [str(n) for n in names], task, time_ordered, splits, pm,
                    others[0] if others else None, models)


def split_seed(cfg1: dict, i: int) -> int:
    """Model seed e1_04 uses for split i."""
    return cfg1["runtime"]["base_seed"] + 1000 * i

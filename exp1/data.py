"""Load the three domain datasets into (X, y, feature_names, task).

Since 16 Nov 2026, Experiment 1 reads the same processed data as the KsaaiP2
pipeline (ksaai_scalability/data/processed), so both studies use identical inputs:
  - FRED-MD:            fred_md.npz             (2026-03 vintage, target INDPRO, tcode 5)
  - Superconductivity:  superconductivity.npz   (Matasov & Krasavina deduplicated, n = 15,542,
                                                 81 features, `material` removed, target Tc)
  - TCGA:               tcga_ksaai.npz, exported once from tcga.zarr by
                        export_tcga_for_exp1.py (non-circular "hk" target)
The original raw-file loaders are kept below for reference.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
#  Loader for KsaaiP2 processed .npz files                                    #
# --------------------------------------------------------------------------- #
_NAME_KEYS = ("names", "feature_names", "columns", "features", "feature_cols")


def load_npz(path: str, x_key: str = "X", y_key: str = "y", task: str = "regression", **_):
    """Read X, y (and feature names if present) from a KsaaiP2 processed .npz."""
    with np.load(path, allow_pickle=True) as d:
        keys = list(d.files)
        if x_key not in keys or y_key not in keys:
            raise KeyError(
                f"{path}: expected keys '{x_key}' and '{y_key}', found {keys}. "
                f"Set x_key / y_key under this dataset's args in configs/exp1_energy.yaml."
            )
        X = np.asarray(d[x_key], dtype=float)
        y = np.asarray(d[y_key], dtype=float).ravel()
        names = None
        for k in _NAME_KEYS:
            if k in keys:
                names = [str(s) for s in np.asarray(d[k]).ravel()]
                break
    if X.ndim != 2 or X.shape[0] != y.shape[0]:
        raise ValueError(f"{path}: X {X.shape} and y {y.shape} do not match")
    if names is None or len(names) != X.shape[1]:
        names = [f"x{i}" for i in range(X.shape[1])]
    n_bad = int((~np.isfinite(X)).sum() + (~np.isfinite(y)).sum())
    if n_bad:
        raise ValueError(f"{path}: {n_bad} non-finite values in X or y")
    print(f"  [{Path(path).name}] keys={keys}  X={X.shape}  y={y.shape}")
    return X, y, names, task


# --------------------------------------------------------------------------- #
#  Original raw-file loaders (kept for reference)                             #
# --------------------------------------------------------------------------- #
def _fredmd_transform(s: pd.Series, code: int) -> pd.Series:
    """McCracken & Ng (2016) transformation codes 1-7."""
    if code == 1:
        return s
    if code == 2:
        return s.diff()
    if code == 3:
        return s.diff().diff()
    if code == 4:
        return np.log(s)
    if code == 5:
        return np.log(s).diff()
    if code == 6:
        return np.log(s).diff().diff()
    if code == 7:
        return (s / s.shift(1) - 1.0).diff()
    raise ValueError(code)


def load_fredmd(path: str, target: str, max_nan_frac: float = 0.05, **_):
    """Raw FRED-MD CSV -> stationary series via the McCracken & Ng (2016) tcodes.

    Applies each series' transformation code (row 1 of the CSV) to features AND
    target (INDPRO: tcode 5, log-difference), drops the first two months lost to
    differencing, drops series with > max_nan_frac missing, then drops remaining
    incomplete months. Returns row dates (YYYY-MM-DD) as a 5th element so the
    time-ordered splits in e1_04 can verify the order.
    """
    raw = pd.read_csv(path)
    tcodes = raw.iloc[0, 1:].astype(float).astype(int)
    df = raw.iloc[1:].copy()
    dates = pd.to_datetime(df["sasdate"], format="%m/%d/%Y", errors="coerce")
    if dates.isna().all():                                  # some vintages use ISO dates
        dates = pd.to_datetime(df["sasdate"], errors="coerce")
    df["sasdate"] = dates
    df = df.dropna(subset=["sasdate"]).set_index("sasdate").sort_index().astype(float)
    df = pd.DataFrame({c: _fredmd_transform(df[c], tcodes[c]) for c in df.columns}).iloc[2:]
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.loc[:, df.isna().mean() <= max_nan_frac].dropna()
    if target not in df.columns:
        raise KeyError(f"target {target!r} dropped or missing after transformation")
    y = df.pop(target).to_numpy()
    out_dates = df.index.strftime("%Y-%m-%d").to_numpy()
    return df.to_numpy(), y, list(df.columns), "regression", out_dates


def load_supercond(path: str, target: str = "critical_temp", drop=("material",), **_):
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in drop if c in df.columns])   # chemical formula is not a feature
    y = df.pop(target).to_numpy(dtype=float)
    return df.to_numpy(dtype=float), y, list(df.columns), "regression"


def load_tcga(data_path: str, labels_path: str, top_var_features: int | None = None, **_):
    X = pd.read_csv(data_path, index_col=0)
    lab = pd.read_csv(labels_path, index_col=0).loc[X.index, "Class"]
    X = X.loc[:, X.var() > 0]
    if top_var_features:
        X = X[X.var().sort_values(ascending=False).index[:top_var_features]]
    classes = sorted(lab.unique())
    y = lab.map({c: i for i, c in enumerate(classes)}).to_numpy()
    return X.to_numpy(dtype=float), y, list(X.columns), "classification"


LOADERS = {"npz": load_npz, "fredmd": load_fredmd, "supercond": load_supercond, "tcga": load_tcga}


# --------------------------------------------------------------------------- #
#  Provenance                                                                 #
# --------------------------------------------------------------------------- #
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _provenance(name: str, spec: dict, X: np.ndarray) -> dict:
    src = spec["args"].get("path") or spec["args"].get("data_path")
    prov = {
        "dataset": name,
        "loader": spec["loader"],
        "source_file": str(src),
        "source_sha256": _sha256(Path(src)) if src and Path(src).is_file() else None,
        "n": int(X.shape[0]),
        "p": int(X.shape[1]),
    }
    extra = spec.get("provenance") or {}
    cj = extra.get("checksums_json")
    if cj and Path(cj).is_file():
        allsums = json.loads(Path(cj).read_text())
        keys = extra.get("raw_keys") or []
        prov["raw_sha256"] = {k: allsums.get(k) for k in keys}
    prov.update({k: v for k, v in extra.items() if k not in ("checksums_json", "raw_keys")})
    return prov


_DATE_KEYS = ("dates", "date", "sasdate", "time", "index", "t")


def _source_dates(spec: dict, n: int):
    """Row dates from a KsaaiP2 .npz, if it stores them (needed for time-ordered splits)."""
    if spec["loader"] != "npz":
        return None
    with np.load(spec["args"]["path"], allow_pickle=True) as d:
        for k in _DATE_KEYS:
            if k in d.files and np.asarray(d[k]).ravel().shape[0] == n:
                return np.asarray(d[k]).ravel().astype(str)
    return None


def prepare(name: str, spec: dict, out_dir: str) -> Path:
    res = LOADERS[spec["loader"]](**spec["args"])
    X, y, names, task = res[:4]
    excl = [c for c in (spec.get("exclude") or [])]
    if excl:
        missing = [c for c in excl if c not in names]
        keep = [i for i, c in enumerate(names) if c not in set(excl)]
        X, names = X[:, keep], [names[i] for i in keep]
        print(f"  [{name}] excluded {len(excl) - len(missing)} features by config"
              + (f" (not present: {missing})" if missing else ""))
    out = Path(out_dir) / f"{name}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    extra = {}
    dates = res[4] if len(res) > 4 else _source_dates(spec, X.shape[0])
    if dates is not None:
        dates = np.asarray(dates).astype(str)   # fixed-width strings: loadable without pickle
        extra["dates"] = dates
        print(f"  [{name}] row dates found: {dates[0]} ... {dates[-1]}")
    np.savez_compressed(out, X=X, y=y, names=np.array(names), task=task, **extra)
    prov = _provenance(name, spec, X)
    if excl:
        prov["excluded_features"] = excl
    (Path(out_dir) / f"{name}.provenance.json").write_text(json.dumps(prov, indent=2))
    print(f"  [{name}] n={prov['n']}  p={prov['p']}  -> {out}")
    return out


def load_prepared(path: str):
    d = np.load(path, allow_pickle=False)
    return d["X"], d["y"], list(d["names"]), str(d["task"])


def load_dates(path: str):
    """Row dates saved by prepare(), or None if the source file had none."""
    d = np.load(path, allow_pickle=False)
    return d["dates"] if "dates" in d.files else None

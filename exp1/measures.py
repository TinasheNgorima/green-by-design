"""Dependence measures used to rank features against a target.

Each scorer has signature  score(x, y, rng) -> float  where x is one feature
(1-D float array), y is the target (1-D; integer codes for classification)
and rng is a numpy Generator (used only where the estimator is random).

If your 00-04 pipeline already has its own estimators, point the config at
them instead (measures.<name>.callable: "package.module:function") so that the
energy numbers belong to exactly the code used in the papers.
"""
from __future__ import annotations

import importlib
from typing import Callable

import numpy as np


# --------------------------------------------------------------------------- xi_n
def chatterjee_xi(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> float:
    """Chatterjee's xi_n(X -> Y), general formula that handles ties in y.

    Ties in x are broken uniformly at random (Chatterjee 2021, Sec. 1).
    O(n log n).
    """
    n = x.shape[0]
    # sort by x, random tie-break via lexsort on a random key
    order = np.lexsort((rng.random(n), x))
    y_sorted = y[order]
    # r_i = #{j : y_j <= y_(i)},  l_i = #{j : y_j >= y_(i)}
    ys = np.sort(y)
    r = np.searchsorted(ys, y_sorted, side="right")
    l = n - np.searchsorted(ys, y_sorted, side="left")
    num = n * np.abs(np.diff(r)).sum()
    den = 2.0 * (l * (n - l)).sum()
    return float(1.0 - num / den) if den > 0 else 0.0


# --------------------------------------------------------------------------- dCor
def make_dcor(method: str = "mergesort", classification: bool = False) -> Callable:
    import dcor

    def _dc(x, y, rng):
        if classification:
            # one-hot target; the fast 1-D algorithms do not apply -> naive O(n^2)
            k = int(y.max()) + 1
            Y = np.eye(k)[y.astype(int)]
            return float(dcor.distance_correlation(x.reshape(-1, 1), Y, method="naive"))
        return float(dcor.distance_correlation(x, y.astype(float), method=method))

    return _dc


# --------------------------------------------------------------------------- MI
def make_mi(n_neighbors: int = 3, classification: bool = False) -> Callable:
    from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

    f = mutual_info_classif if classification else mutual_info_regression

    def _mi(x, y, rng):
        seed = int(rng.integers(0, 2**31 - 1))
        return float(f(x.reshape(-1, 1), y, n_neighbors=n_neighbors, random_state=seed)[0])

    return _mi


# --------------------------------------------------------------------------- MIC
def make_mic(alpha: float = 0.6, c: float = 15, est: str = "mic_approx") -> Callable:
    from minepy import MINE

    mine = MINE(alpha=alpha, c=c, est=est)

    def _mic(x, y, rng):
        mine.compute_score(x.astype(float), y.astype(float))
        return float(mine.mic())

    return _mic


# --------------------------------------------------------------------------- factory
def _load_callable(path: str) -> Callable:
    mod, fn = path.split(":")
    return getattr(importlib.import_module(mod), fn)


def build_scorer(name: str, params: dict, classification: bool) -> Callable:
    params = dict(params or {})
    params.pop("max_n", None)  # grid-level cap, not an estimator parameter
    if "callable" in params:  # user's own implementation
        f = _load_callable(params.pop("callable"))
        return lambda x, y, rng: float(f(x, y, **params))
    if name == "xi":
        return chatterjee_xi
    if name == "dcor":
        return make_dcor(params.get("method", "mergesort"), classification)
    if name == "dcor_naive":
        # same statistic as "dcor", computed with the textbook O(n^2) distance-matrix
        # algorithm: isolates the energy cost of the implementation, not the measure
        return make_dcor("naive", classification)
    if name == "mi":
        return make_mi(params.get("n_neighbors", 3), classification)
    if name == "mic":
        return make_mic(params.get("alpha", 0.6), params.get("c", 15), params.get("est", "mic_approx"))
    raise ValueError(f"unknown measure {name!r}")


def rank_features(X: np.ndarray, y: np.ndarray, scorer: Callable, rng) -> np.ndarray:
    """Score every column of X against y; return scores (higher = more dependent)."""
    return np.array([scorer(X[:, j], y, rng) for j in range(X.shape[1])])

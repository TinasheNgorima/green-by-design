"""Shared set-up for e2_01 and e2_02: configs, thread pinning, request options, warm-up."""
from __future__ import annotations

import os

import yaml

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")


def load_configs(path: str) -> tuple[dict, dict]:
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    cfg1 = yaml.safe_load(open(cfg["exp1_config"], encoding="utf-8"))
    return cfg, cfg1


def pin_threads(cfg1: dict) -> int:
    """Same BLAS/OpenMP thread count as Exp 1, set before numpy is imported. Ollama is a separate
    process and uses num_thread from the request options instead."""
    t = int(cfg1["runtime"].get("threads", 1))
    for v in THREAD_VARS:
        os.environ[v] = str(t)
    return t


def request_options(cfg: dict, model_key: str, arm: str, seed: int) -> dict:
    """Every sampling and runner option, sent explicitly on every request."""
    opts = dict(cfg["models"][model_key]["options"])
    opts.update(cfg["common_options"])
    opts.update(cfg["arms"][arm].get("option_overrides") or {})
    opts["seed"] = int(seed)
    return opts


def warm_up(data: dict, scorers: dict, quiet: bool = False) -> None:
    """Unmetered: imports, numba JIT (dcor) and model-fitting imports are paid before any run."""
    import time

    import numpy as np

    from e1_04_accuracy import fit_score
    from exp1.measures import rank_features

    rng = np.random.default_rng(0)
    for ds, d in data.items():
        t0 = time.perf_counter()
        sl = np.arange(min(200, d.X.shape[0]))
        for m, f in scorers[ds].items():
            rank_features(d.X[sl][:, :2], d.y[sl], f, rng)
        for m in d.models:
            fit_score(d.X[sl][:, :3], d.y[sl], d.X[sl][:, :3], d.y[sl], d.task, m, d.models.get(m) or {}, 0)
        if not quiet:
            print(f"  warm-up {ds}: {time.perf_counter() - t0:.1f} s")

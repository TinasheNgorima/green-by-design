"""Measure energy, runtime and peak memory of one feature ranking.

Every measurement runs in a fresh child process (spawn) so that peak memory is
not polluted by earlier cells and imports are paid before the meter starts.
"""
from __future__ import annotations

import os
import threading
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np

# CodeCarbon CPU modes that read a hardware counter (anything else is an estimate)
MEASURED_CPU_MODES = {"intel_rapl", "intel_power_gadget", "apple_powermetrics", "amd_rapl", "rapl", "windows_emi"}


class PeakRSS:
    """Samples the process RSS in a background thread; returns the peak in MB."""

    def __init__(self, interval: float = 0.005):
        import psutil

        self._p = psutil.Process()
        self.interval = interval
        self.peak = self._p.memory_info().rss
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self._p.memory_info().rss)
            time.sleep(self.interval)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self.peak = max(self.peak, self._p.memory_info().rss)


def _tracker(cc: dict):
    from codecarbon import OfflineEmissionsTracker

    return OfflineEmissionsTracker(
        country_iso_code=cc.get("country_iso_code", "OMN"),
        measure_power_secs=cc.get("measure_power_secs", 1),
        tracking_mode=cc.get("tracking_mode", "machine"),
        save_to_file=False,
        log_level=cc.get("log_level", "error"),
        allow_multiple_runs=True,
    )


def _cpu_mode(tracker) -> str:
    for h in getattr(tracker, "_hardware", []):
        if type(h).__name__ == "CPU":
            return str(getattr(h, "_mode", "unknown"))
    return "unknown"


def _emissions_dict(tracker, duration: float) -> dict:
    d = tracker.final_emissions_data
    kwh_to_j = 3.6e6
    return {
        "energy_j": d.energy_consumed * kwh_to_j,
        "cpu_energy_j": d.cpu_energy * kwh_to_j,
        "ram_energy_j": d.ram_energy * kwh_to_j,
        "gpu_energy_j": d.gpu_energy * kwh_to_j,
        "emissions_g": d.emissions * 1e3,
        "wall_s": duration,
        "cpu_mode": _cpu_mode(tracker),
        "cpu_model": d.cpu_model,
    }


# --------------------------------------------------------------------------- child jobs
def _idle_job(cc: dict, seconds: float) -> dict:
    t = _tracker(cc)
    t.start()
    t0 = time.perf_counter()
    time.sleep(seconds)
    dur = time.perf_counter() - t0
    t.stop()
    out = _emissions_dict(t, dur)
    out["idle_power_w"] = out["energy_j"] / dur
    out["idle_cpu_power_w"] = out["cpu_energy_j"] / dur
    return out


def _cell_job(job: dict) -> dict:
    warnings.filterwarnings("ignore")
    import psutil

    from exp1.data import load_prepared
    from exp1.measures import build_scorer, rank_features

    X, y, names, task = load_prepared(job["data_path"])
    rng = np.random.default_rng(job["seed"])
    n = min(job["n"], X.shape[0])
    idx = rng.choice(X.shape[0], size=n, replace=False)
    p = job.get("max_features") or X.shape[1]
    Xs, ys = np.ascontiguousarray(X[idx, :p]), np.ascontiguousarray(y[idx])
    names = names[:p]
    del X, y

    scorer = build_scorer(job["measure"], job["measure_params"], task == "classification")
    # warm-up on a tiny slice: imports, lazy init and caches are paid before metering
    rank_features(Xs[: min(n, 50), :2], ys[: min(n, 50)], scorer, rng)

    tracker = _tracker(job["codecarbon"])
    tracker.start()  # meter start-up allocations happen before the memory baseline
    rss_before = psutil.Process().memory_info().rss
    reps, scores = 0, None
    with PeakRSS() as mem:
        t0 = time.perf_counter()
        while True:
            scores = rank_features(Xs, ys, scorer, rng)
            reps += 1
            if time.perf_counter() - t0 >= job["min_duration_s"] or reps >= job["max_inner_reps"]:
                break
        dur = time.perf_counter() - t0
    tracker.stop()

    out = _emissions_dict(tracker, dur)
    out.update(
        inner_reps=reps,
        runtime_s=dur / reps,  # per ranking
        energy_per_ranking_j=out["energy_j"] / reps,
        cpu_energy_per_ranking_j=out["cpu_energy_j"] / reps,
        peak_mem_mb=(mem.peak - rss_before) / 2**20,
        peak_rss_mb=mem.peak / 2**20,
        n_used=n,
        p=Xs.shape[1],
        scores=scores.tolist(),
        names=names,
    )
    return out


# --------------------------------------------------------------------------- parent API
def _pool(threads: int):
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[v] = str(threads)
    return ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))


def measure_idle(cc: dict, seconds: float, threads: int = 1) -> dict:
    with _pool(threads) as ex:
        return ex.submit(_idle_job, cc, seconds).result()


def measure_cell(job: dict, threads: int = 1) -> dict:
    with _pool(threads) as ex:
        return ex.submit(_cell_job, job).result()

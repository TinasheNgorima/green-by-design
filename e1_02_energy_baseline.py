"""Experiment 1, step 2: energy baseline.

4 measures x 3 datasets x increasing n x outer_reps. One MLflow parent run per
invocation, one nested child run per cell. Metrics per ranking: energy (total,
CPU, net of idle), runtime, peak memory. Rankings are saved for later stability
analysis.

  python e1_02_energy_baseline.py                       # full grid
  python e1_02_energy_baseline.py --datasets fredmd --measures xi dcor --reps 1
"""
import os as _os, pathlib as _pl
_os.chdir(_pl.Path(__file__).resolve().parent)  # all paths in configs and defaults are relative to the repo root
import argparse
import hashlib
import itertools
import json
import platform
import random
import subprocess
import sys
import time
from importlib.metadata import version

import mlflow
import yaml

from exp1.energy import MEASURED_CPU_MODES, measure_cell, measure_idle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp1_energy.yaml")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--measures", nargs="*")
    ap.add_argument("--reps", type=int)
    ap.add_argument("--max-features", type=int, help="cap p (for quick tests only)")
    ap.add_argument("--max-n", type=int, help="drop sample sizes above this (for quick tests only)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    rt, cc = cfg["runtime"], cfg["codecarbon"]
    datasets = args.datasets or list(cfg["data"]["datasets"])
    measures = args.measures or list(cfg["measures"])
    reps = args.reps or rt["outer_reps"]

    cells = []
    for ds in datasets:
        sizes = [n for n in cfg["data"]["datasets"][ds]["sample_sizes"] if not args.max_n or n <= args.max_n]
        for m, n, r in itertools.product(measures, sizes, range(reps)):
            cap = (cfg["measures"][m] or {}).get("max_n")  # e.g. naive dCor: O(n^2) memory
            if cap and n > cap:
                continue
            cells.append((ds, m, n, r))
    if rt.get("shuffle_cells", True):
        random.Random(rt["base_seed"]).shuffle(cells)


    def git_commit():
        try:
            return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return "none"


    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    cfg_bytes = open(args.config, "rb").read()

    with mlflow.start_run(run_name=f"exp1_{time.strftime('%Y%m%d_%H%M')}") as parent:
        mlflow.log_artifact(args.config, "config")
        mlflow.log_params({
            "config_sha1": hashlib.sha1(cfg_bytes).hexdigest()[:12], "git_commit": git_commit(),
            "datasets": ",".join(datasets), "measures": ",".join(measures), "outer_reps": reps,
            "threads": rt["threads"], "min_duration_s": rt["min_duration_s"], "n_cells": len(cells),
            "max_features_override": args.max_features or "none", "python": sys.version.split()[0],
            "platform": platform.platform(),
            **{f"v_{p}": version(p) for p in ("numpy", "scikit-learn", "dcor", "minepy", "codecarbon", "mlflow")},
        })

        idle = measure_idle(cc, rt["idle_seconds"], rt["threads"])
        idle_t = time.time()
        idle_every = float(rt.get("idle_every_s", 600))
        mlflow.log_metrics({"idle_power_w": idle["idle_power_w"], "idle_cpu_power_w": idle["idle_cpu_power_w"]}, step=0)
        mlflow.log_params({"cpu_mode": idle["cpu_mode"], "cpu_model": idle["cpu_model"],
                           "energy_is_measured": idle["cpu_mode"] in MEASURED_CPU_MODES})
        print(f"idle {idle['idle_power_w']:.2f} W (cpu mode: {idle['cpu_mode']}); {len(cells)} cells")

        for i, (ds, m, n, r) in enumerate(cells, 1):
            seed = rt["base_seed"] + 1000 * r + n
            job = dict(data_path=f"{cfg['data']['processed_dir']}/{ds}.npz", measure=m,
                       measure_params=cfg["measures"][m], n=n, seed=seed, max_features=args.max_features,
                       min_duration_s=rt["min_duration_s"], max_inner_reps=rt["max_inner_reps"], codecarbon=cc)
            if time.time() - idle_t > idle_every:
                idle = measure_idle(cc, rt["idle_seconds"], rt["threads"])
                idle_t = time.time()
                mlflow.log_metrics({"idle_power_w": idle["idle_power_w"],
                                    "idle_cpu_power_w": idle["idle_cpu_power_w"]}, step=i)
                print(f"  idle re-measured: {idle['idle_power_w']:.2f} W", flush=True)
            res = measure_cell(job, rt["threads"])
            net = res["energy_per_ranking_j"] - idle["idle_power_w"] * res["runtime_s"]
            net_cpu = res["cpu_energy_per_ranking_j"] - idle["idle_cpu_power_w"] * res["runtime_s"]
            with mlflow.start_run(run_name=f"{ds}_{m}_n{n}_r{r}", nested=True):
                mlflow.log_params({"dataset": ds, "measure": m, "n": res["n_used"], "p": res["p"], "rep": r,
                                   "seed": seed, "cpu_mode": res["cpu_mode"]})
                mlflow.log_metrics({
                    "energy_per_ranking_j": res["energy_per_ranking_j"], "net_energy_per_ranking_j": net,
                    "cpu_energy_per_ranking_j": res["cpu_energy_per_ranking_j"], "net_cpu_energy_per_ranking_j": net_cpu,
                    "runtime_s": res["runtime_s"], "peak_mem_mb": res["peak_mem_mb"], "peak_rss_mb": res["peak_rss_mb"],
                    "inner_reps": res["inner_reps"], "emissions_g_per_ranking": res["emissions_g"] / res["inner_reps"],
                    "idle_power_w_used": idle["idle_power_w"], "idle_cpu_power_w_used": idle["idle_cpu_power_w"],
                })
                mlflow.log_dict({"names": res["names"], "scores": res["scores"]}, "ranking.json")
            print(f"[{i}/{len(cells)}] {ds:9s} {m:4s} n={res['n_used']:6d} r={r}  "
                  f"{res['runtime_s']:.4f} s  {res['energy_per_ranking_j']:.3f} J  {res['peak_mem_mb']:.1f} MB",
                  flush=True)

    print(f"done: parent run {parent.info.run_id}")


if __name__ == "__main__":
    main()

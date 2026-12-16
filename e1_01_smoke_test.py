"""Experiment 1, step 1: smoke test.

One xi_n ranking on a small subset, logged to MLflow with its CodeCarbon
energy reading. If this passes, the measurement chain works.
"""
import os as _os, pathlib as _pl
_os.chdir(_pl.Path(__file__).resolve().parent)  # all paths in configs and defaults are relative to the repo root
import argparse
import json
import platform
import sys

import mlflow
import yaml

from exp1.energy import MEASURED_CPU_MODES, measure_cell, measure_idle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp1_energy.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    s, rt, cc = cfg["smoke"], cfg["runtime"], cfg["codecarbon"]

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"] + "_smoke")

    job = dict(
        data_path=f"{cfg['data']['processed_dir']}/{s['dataset']}.npz",
        measure=s["measure"], measure_params=cfg["measures"][s["measure"]],
        n=s["n"], max_features=s["max_features"], seed=rt["base_seed"],
        min_duration_s=rt["min_duration_s"], max_inner_reps=rt["max_inner_reps"], codecarbon=cc,
    )

    with mlflow.start_run(run_name="smoke_xi") as run:
        idle = measure_idle(cc, seconds=5, threads=rt["threads"])
        r = measure_cell(job, threads=rt["threads"])
        net = r["energy_per_ranking_j"] - idle["idle_power_w"] * r["runtime_s"]

        mlflow.log_params({"dataset": s["dataset"], "measure": s["measure"], "n": r["n_used"], "p": r["p"],
                           "cpu_mode": r["cpu_mode"], "cpu_model": r["cpu_model"], "python": sys.version.split()[0],
                           "platform": platform.platform()})
        mlflow.log_metrics({"energy_per_ranking_j": r["energy_per_ranking_j"], "net_energy_per_ranking_j": net,
                            "cpu_energy_per_ranking_j": r["cpu_energy_per_ranking_j"], "runtime_s": r["runtime_s"],
                            "peak_mem_mb": r["peak_mem_mb"], "inner_reps": r["inner_reps"],
                            "idle_power_w": idle["idle_power_w"], "emissions_g_total": r["emissions_g"]})
        top = sorted(zip(r["names"], r["scores"]), key=lambda t: -t[1])[:10]
        mlflow.log_dict({"top10": top}, "ranking_top10.json")

    print(json.dumps({k: r[k] for k in ("cpu_mode", "n_used", "p", "inner_reps", "runtime_s",
                                        "energy_per_ranking_j", "peak_mem_mb")}, indent=2, default=str))
    print(f"idle power {idle['idle_power_w']:.2f} W   net energy/ranking {net:.4f} J")
    print("top-5 by xi_n:", [f"{n}={v:.3f}" for n, v in top[:5]])
    print(f"MLflow run {run.info.run_id} in experiment '{cfg['mlflow']['experiment']}_smoke'")
    if r["cpu_mode"] not in MEASURED_CPU_MODES:
        print(f"\nWARNING: CodeCarbon CPU mode is '{r['cpu_mode']}', i.e. an ESTIMATE, not a hardware reading.\n"
              "On Linux make /sys/class/powercap/intel-rapl readable (see README) before running Experiment 1.")
    else:
        print("\nOK: CPU energy comes from a hardware counter.")


if __name__ == "__main__":
    main()

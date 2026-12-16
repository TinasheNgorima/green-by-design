"""Experiment 1, step 0: turn the raw datasets into data/processed/<name>.npz."""
import os as _os, pathlib as _pl
_os.chdir(_pl.Path(__file__).resolve().parent)  # all paths in configs and defaults are relative to the repo root
import argparse

import numpy as np
import yaml

from exp1.data import load_prepared, prepare

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/exp1_energy.yaml")
args = ap.parse_args()
cfg = yaml.safe_load(open(args.config))

for name, spec in cfg["data"]["datasets"].items():
    out = prepare(name, spec, cfg["data"]["processed_dir"])
    X, y, names, task = load_prepared(str(out))
    extra = f", {len(np.unique(y))} classes" if task == "classification" else ""
    print(f"{name:10s} n={X.shape[0]:6d}  p={X.shape[1]:6d}  task={task}{extra}  -> {out}")

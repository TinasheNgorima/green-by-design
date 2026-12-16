# Experiment 1: energy baseline

Energy, runtime and peak memory of one full feature ranking: 4 measures (ξₙ, distance
correlation, mutual information, MIC) × 3 datasets (TCGA, FRED-MD, Superconductivity) ×
increasing n × 3 outer repetitions. A textbook O(n²) distance correlation (`dcor_naive`, capped
at n = 5,000) is measured alongside the O(n log n) algorithm for comparison. All settings are in
`configs/exp1_energy.yaml`.

## Run order (from the repository root, in the `exp1` environment)

```bash
python tools/fetch_inputs.py              # data/inputs/ (downloaded and checked)
python e1_00_prepare_data.py              # data/inputs -> data/processed/*.npz
python e1_01_smoke_test.py                # one metered xi_n ranking (~20 s); prints the CPU energy mode
python e1_02_energy_baseline.py           # full grid, 3 outer reps (hours, one core)
python e1_03_summarise.py                 # results/exp1/{cells,summary,scaling,spikes}.csv
python e1_04_accuracy.py                  # downstream R² and ranking stability (not metered)
python e1_05_figures.py                   # Table 1 and the Exp 1 figures
mlflow ui --backend-store-uri sqlite:///mlflow.db    # optional: browse the runs
```

Partial run: `python e1_02_energy_baseline.py --datasets fredmd --measures xi dcor --reps 1`.
Never run plain `dvc repro`: `exp1_energy` is marked `always_changed` and would re-measure
everything.

## Energy readings: measured, not estimated

`e1_01` prints CodeCarbon's CPU mode, and every MLflow parent run logs `cpu_mode` and
`energy_is_measured`. The chapter's runs used `windows_emi`: CPU energy read from the Windows
Energy Meter Interface, which exposes the processor's RAPL counters. On Linux the same counters
are read as `intel_rapl` / `amd_rapl` (make `/sys/class/powercap/intel-rapl` readable first).
Modes `cpu_load` and `constant` are estimates (TDP × load) and should not be used for this
experiment. RAM energy is always estimated by CodeCarbon.

Close other programs, keep the machine on mains power, and leave it idle during a run.

## Measurement protocol

- Each cell runs in a fresh spawned process, with BLAS/OpenMP fixed to 1 thread. Imports and a
  warm-up ranking on a small slice happen before the meter starts.
- A ranking is repeated until the meter has run at least `min_duration_s` (5 s), up to
  `max_inner_reps`. Energy and runtime are divided by the number of repeats, because a single
  ranking can take milliseconds, far below CodeCarbon's 1 s sampling interval.
- Idle power is measured for `idle_seconds` (60 s) at the start and re-measured every
  `idle_every_s` (600 s). `net_energy_per_ranking_j` = energy − idle power × runtime. Gross and
  net values are both reported.
- Peak memory is the peak RSS above the pre-ranking baseline, sampled every 5 ms; allocations
  shorter than that can be missed.
- Cells run in a seeded random order, so drift over the session is not confounded with n.
- Each child run saves its ranking (scores per feature) as `ranking.json` in MLflow.

## Notes

- Distance correlation uses the O(n log n) mergesort algorithm for the regression targets used
  here; `dcor_naive` gives the same statistic with the O(n²) algorithm.
- Mutual information calls scikit-learn once per feature; its per-call overhead dominates at
  small n, which flattens its curve there.
- FRED-MD is built from the raw CSV with the McCracken & Ng transformation codes applied to
  every series (INDPRO included, code 5); INDPRO's own components are excluded as features, and
  rows keep their dates for the time-ordered (expanding-window) splits in `e1_04`.
- MLflow 3.x does not accept the old `./mlruns` folder store, hence `sqlite:///mlflow.db`.
- minepy 1.2.6 has ready-built Windows packages on conda-forge only up to Python 3.10, which is
  why the environment uses Python 3.10.

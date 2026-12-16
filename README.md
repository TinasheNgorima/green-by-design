# Green by Design: Energy-Aware Feature Selection in LLM-Driven Data Science Agents

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25285413.svg)](https://doi.org/10.5281/zenodo.25285413)

Code, results and agent transcripts for the book chapter

> Ngorima T. *Green by Design: Energy-Aware Feature Selection in LLM-Driven Data Science Agents.*
> In: Basiouni A, Shaalan K (eds) *Generative and Agentic AI for Sustainable Digital Transformation:
> Foundations, Technologies, and Future Directions.* Springer (Track 5: Sustainable and Green AI; submitted).

The chapter asks how much energy feature selection costs, and whether an LLM agent that does
feature selection spends that energy wisely. It has two experiments:

- **Experiment 1: energy baseline.** The energy, runtime and peak memory of one full feature ranking
  with four dependence measures (Chatterjee's ξₙ, distance correlation, mutual information and MIC)
  on three datasets (TCGA gene expression, FRED-MD macroeconomics, superconductivity) at
  increasing sample size *n*, plus the downstream accuracy of each ranking.
- **Experiment 2: LLM agent.** Two locally hosted open-weight models (Qwen3.5 9B and Llama 3.1 8B,
  via Ollama) select features with tool calls, without guidance (A) or with cost-aware guidance
  from Experiment 1 (B), compared with fixed single-measure pipelines (C). The agent's own
  inference energy is metered alongside the computation it triggers.

## Repository layout

```
configs/            experiment settings (exp1_energy.yaml, exp2_agent.yaml)
exp1/               Experiment 1 package: data loading, dependence measures, energy metering
exp2/               Experiment 2 package: agent loop, tools, prompts, Ollama client, meter
e1_0*.py, e2_0*.py  the pipeline steps, in run order (see the table below)
export_figures.py   Fig. 1 and Fig. 2 in Springer formats (PDF, EPS, 1200 dpi PNG/TIFF)
results/            every result used in the chapter, including all 240 agent transcripts
data/               no data, only README.md (sources, licences) and inputs.lock.json (hashes)
tools/              fetch_inputs.py (gets and checks the data), check_portability.py,
                    provenance/ (the script that made the TCGA matrix, kept as a record)
docs/               detailed design and measurement notes for each experiment
dvc.yaml            the same pipeline as DVC stages
```

## Quick start

```bash
# 1. Environment (Python 3.10; minepy needs conda-forge on Windows)
conda env create -f environment-exp1.yml        # exact Windows environment used for the chapter
conda activate exp1
#    on other systems: conda create -n exp1 -c conda-forge python=3.10 minepy=1.2.6 numpy=1.26.4
#                      then pip install -r requirements-exp1.txt

# 2. Data: download the three inputs and check them against the chapter's fingerprints
python tools/fetch_inputs.py

# 3. Rebuild the chapter's tables and figures from the stored results (minutes, no re-measuring)
python e1_05_figures.py                              # Table 1, Exp 1 figures
python e2_03_summarise.py                            # Table 2 and the Exp 2 statistics
python e2_04_breakeven.py --exp1-cells results/exp1/cells.csv   # break-even analysis
python export_figures.py                             # Fig. 1 and Fig. 2 for Springer
```

Scripts can be run from any folder: every path in the configs and script defaults is relative to
the repository root. Steps 3 reproduce the stored tables and summaries exactly (checked on
Windows and Linux; only line endings and the last floating-point digit can differ).

## Pipeline: script → output → chapter

| Step | Script | Writes | Used in |
|---|---|---|---|
| Prepare data | `e1_00_prepare_data.py` | `data/processed/*.npz` | inputs to both experiments |
| Smoke test | `e1_01_smoke_test.py` | one metered ranking | check only |
| Energy baseline | `e1_02_energy_baseline.py` | MLflow runs (hours of metered computation) | Exp 1 |
| Summarise Exp 1 | `e1_03_summarise.py` | `results/exp1/cells.csv`, `summary.csv`, `scaling.csv`, `spikes.csv` | Exp 1 results |
| Accuracy | `e1_04_accuracy.py` | `results/exp1/accuracy_splits.csv`, `accuracy_summary.csv` | Exp 1 results |
| Exp 1 figures | `e1_05_figures.py` | `results/exp1/table_exp1.*`, `fig2_energy_accuracy.*`, `fig_scaling.*` | Table 1, Fig. 1 |
| Model check | `e2_01_check_models.py` | `results/exp2/preflight.json` | Exp 2 setup |
| Agent runs | `e2_02_agent_runs.py` | `results/exp2/main.*`, `greedy.*`, `idle_*.jsonl`, `transcripts/` | Exp 2 |
| Summarise Exp 2 | `e2_03_summarise.py` | `results/exp2/summary/` (choices, energy, tests, `table_exp2.md`) | Table 2, Exp 2 results |
| Break-even | `e2_04_breakeven.py` | `results/exp2/summary/breakeven*` | Fig. 2 |
| Springer figures | `export_figures.py` | `results/figures_springer/Fig1.*`, `Fig2.*` | Figs. 1–2 |

`e1_02` and `e2_02` are the metered experiments. Re-running them produces new energy readings
that depend on the machine; the stored results are the ones reported in the chapter.
`e1_02` and `e1_03` log to MLflow (`sqlite:///mlflow.db`, created on first use and not part of
the repository); every number the chapter uses from MLflow is exported to `results/exp1/`.

## What was used

| | |
|---|---|
| Machine | Intel Core i7-10700 (8 cores, 16 threads, 2.9 GHz), 16 GB RAM, no GPU used |
| OS | Windows 11 26H2 (build 26300) |
| Energy | CodeCarbon 3.3.2, `tracking_mode: machine`; CPU energy read from the Windows Energy Meter Interface (RAPL counters); RAM energy estimated by CodeCarbon; idle power measured and subtracted |
| Python | 3.10.22 (conda-forge); full lock file `environment-exp1.yml`, pip list `requirements-exp1-windows.txt` |
| Key packages | minepy 1.2.6, numpy 1.26.4, scikit-learn 1.7.2, dcor 0.7, scipy 1.15.3, mlflow 3.18.0 |
| LLM server | Ollama 0.40.17 (pinned: the scripts stop if the server version differs) |
| Models | `qwen3.5:9b` (digest `56671c2ab938`, Q4_K_M) and `llama3.1:8b` (digest `46e0c10c039e`), CPU only, 8 threads, context 16,384 |

Sampling options, prompts, tool schemas and the full design are in `configs/exp2_agent.yaml`,
`exp2/prompts.py` and `docs/experiment2.md`. Each agent run's transcript (every prompt,
response, tool call and phase energy) is in `results/exp2/transcripts/`.

## Data

The repository contains no data. `tools/fetch_inputs.py` downloads FRED-MD (2026-03 vintage) and
the deduplicated superconductivity data from their public sources, downloads the chapter's TCGA
matrix from its Zenodo data record, and checks every file against `data/inputs.lock.json`.
Sources, licences and processing are listed in [`data/README.md`](data/README.md).
The inputs are the same as those of the KsaaiP2 benchmarking pipeline
([github.com/TinasheNgorima/ksaai_scalability](https://github.com/TinasheNgorima/ksaai_scalability),
doi:10.5281/zenodo.20051407).

## Other results kept for the record

`results/archive/` holds the Experiment 1 dry run (19 Nov 2026) and the three Experiment 2
pilots (23 Nov 2026). They informed the final settings, as described in `docs/experiment2.md`,
and are not used in the chapter's analysis.

## Before publishing a new version

```bash
python tools/check_portability.py   # fails on any data file, machine path or oversized file
```

## Citation and licence

Please cite the chapter and this repository (see [`CITATION.cff`](CITATION.cff); GitHub shows a
"Cite this repository" button). The code is released under the MIT licence (`LICENSE`). The data
keep their own terms (see `data/README.md`).

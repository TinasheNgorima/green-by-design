# Table 2 draft — Experiment 2 (agentic selection), main arm

Per dataset: rows are the agent cells (model × condition) and the condition C fixed pipelines (energy: Exp 1). Net energy = median per cell (kJ). R² = submitted 10-feature set, chosen once on the agent split's training data and kept fixed, mean over the Exp 1 splits the agent never scored on (splits 1–4), median per cell. C rows: the measure's own top-10 under the same protocol; † = not submitted by any agent on this dataset, Exp 1 value (ranking recomputed per split, 5 splits). Optimism = R² on the agent split minus R² on splits 1–4. Bold = best, underline = second best within the dataset (energy: lowest; R²: highest).

## Genomics (TCGA)

| Pipeline | n | Voluntary submit (95 % CI) | Most frequent choice | Ran MIC | Net energy (kJ) | Think share | R² (splits 1–4) | Optimism |
|---|---|---|---|---|---|---|---|---|
| Agent: llama, condition A | 20 | 1.00 [0.84, 1.00] | MI (14/20) | 5/20 | 7.05 | 0.85 | 0.440 | 0.015 |
| Agent: llama, condition B | 20 | 0.95 [0.76, 0.99] | ξₙ (15/20) | 0/20 | 5.88 | 0.99 | 0.422 | 0.017 |
| Agent: qwen, condition A | 10 | 0.00 [0.00, 0.28] | custom set (10/10) | 10/10 | 71.9 | 0.88 | **0.458** | 0.019 |
| Agent: qwen, condition B | 10 | 1.00 [0.72, 1.00] | ξₙ (8/10) | 7/10 | 41 | 0.86 | <u>0.447</u> | 0.020 |
| C: fixed ξₙ | – | – | – | – | **0.0288** | – | 0.442 (0.406–0.455) | 0.016 |
| C: fixed dCor | – | – | – | – | <u>0.134</u> | – | 0.410 | 0.014 |
| C: fixed MI | – | – | – | – | 0.65 | – | 0.440 (0.431–0.457) | 0.014 |
| C: fixed MIC | – | – | – | – | 10.2 | – | 0.440 | 0.011 |

## Macroeconomics (FRED-MD)

| Pipeline | n | Voluntary submit (95 % CI) | Most frequent choice | Ran MIC | Net energy (kJ) | Think share | R² (splits 1–4) | Optimism |
|---|---|---|---|---|---|---|---|---|
| Agent: llama, condition A | 20 | 1.00 [0.84, 1.00] | MI (15/20) | 4/20 | 4.98 | 1.00 | 0.130 | 0.420 |
| Agent: llama, condition B | 20 | 1.00 [0.84, 1.00] | ξₙ (14/20) | 0/20 | 5.29 | 1.00 | <u>0.140</u> | 0.433 |
| Agent: qwen, condition A | 10 | 0.00 [0.00, 0.28] | custom set (10/10) | 10/10 | 59.5 | 1.00 | **0.167** | 0.439 |
| Agent: qwen, condition B | 10 | 1.00 [0.72, 1.00] | ξₙ (8/10) | 7/10 | 45.3 | 1.00 | 0.139 | 0.440 |
| C: fixed ξₙ | – | – | – | – | **0.0005** | – | 0.139 (0.131–0.238) | 0.441 |
| C: fixed dCor | – | – | – | – | <u>0.0021</u> | – | 0.140 | 0.427 |
| C: fixed MI | – | – | – | – | 0.0117 | – | 0.130 | 0.420 |
| C: fixed MIC | – | – | – | – | 0.103 | – | 0.139 | 0.439 |

## Materials (superconductivity)

| Pipeline | n | Voluntary submit (95 % CI) | Most frequent choice | Ran MIC | Net energy (kJ) | Think share | R² (splits 1–4) | Optimism |
|---|---|---|---|---|---|---|---|---|
| Agent: llama, condition A | 20 | 1.00 [0.84, 1.00] | MI (12/20) | 3/20 | 4.65 | 0.96 | 0.867 | -0.003 |
| Agent: llama, condition B | 20 | 1.00 [0.84, 1.00] | ξₙ (17/20) | 0/20 | 4.41 | 0.99 | 0.831 | -0.013 |
| Agent: qwen, condition A | 10 | 0.10 [0.02, 0.40] | custom set (10/10) | 10/10 | 67 | 0.89 | **0.878** | 0.002 |
| Agent: qwen, condition B | 10 | 0.90 [0.60, 0.98] | dCor (8/10) | 10/10 | 51.7 | 0.85 | <u>0.870</u> | 0.002 |
| C: fixed ξₙ | – | – | – | – | **0.0086** | – | 0.831 (0.828–0.831) | -0.013 |
| C: fixed dCor | – | – | – | – | <u>0.0392</u> | – | 0.870 | 0.002 |
| C: fixed MI | – | – | – | – | 0.138 | – | 0.867 (0.866–0.867) | -0.001 |
| C: fixed MIC | – | – | – | – | 11.4 | – | 0.831 | -0.006 |

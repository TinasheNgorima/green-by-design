| Dataset | Measure | n | Energy (J) | × ξₙ (net E) | Time (s) | Exp. t | Exp. E | Peak MB | R² top-10 | Jaccard |
|---|---|---|---|---|---|---|---|---|---|---|
| Genomics (TCGA) | ξₙ | 9,310 | **44.7** | 1 | **1.21** | 1.05 | 1.03 | 0.746 | <u>0.427</u> ± 0.029 | 0.70 |
| Genomics (TCGA) | dCor | 9,310 | <u>212</u> | 4.65 | <u>5.24</u> | 1.09 | 1.10 | 1.36 | 0.409 ± 0.015 | **0.89** |
| Genomics (TCGA) | MI | 9,310 | 950 | 22.6 | 22.2 | 0.92 | 0.95 | 2.68 | 0.421 ± 0.024 | 0.68 |
| Genomics (TCGA) | MIC | 9,310 | 1.55e+04 | 353 | 398 | 1.57 | 1.56 | 15.2 | **0.439** ± 0.012 | <u>0.83</u> |
| Genomics (TCGA) | dCor (naive) | 5,000 | 1.29e+04 | 591 | 344 | 2.14 | 2.08 | 573 | – | – |
| Macroeconomics (FRED-MD) | ξₙ | 757 | **0.767** | 1 | **0.0199** | 0.79 | 0.80 | 0.105 | 0.215 ± 0.354 | 0.53 |
| Macroeconomics (FRED-MD) | dCor | 757 | <u>3.06</u> | 4.25 | <u>0.073</u> | 0.84 | 0.85 | 0.0977 | **0.226** ± 0.361 | **0.82** |
| Macroeconomics (FRED-MD) | MI | 757 | 17.3 | 23.4 | 0.435 | 0.37 | 0.38 | 0.734 | 0.215 ± 0.372 | 0.60 |
| Macroeconomics (FRED-MD) | MIC | 757 | 155 | 205 | 3.92 | 1.71 | 1.70 | 1.64 | <u>0.216</u> ± 0.386 | <u>0.79</u> |
| Macroeconomics (FRED-MD) | dCor (naive) | 757 | 52.2 | 71.1 | 1.18 | 2.02 | 2.05 | 13.6 | – | – |
| Materials (superconductivity) | ξₙ | 15,542 | **13.3** | 1 | **0.357** | 1.06 | 1.06 | 0.547 | 0.829 ± 0.007 | **1.00** |
| Materials (superconductivity) | dCor | 15,542 | <u>59</u> | 4.57 | <u>1.5</u> | 1.09 | 1.07 | 1.7 | **0.870** ± 0.003 | **1.00** |
| Materials (superconductivity) | MI | 15,542 | 210 | 16.1 | 5.36 | 0.92 | 0.92 | 3.73 | <u>0.866</u> ± 0.004 | <u>0.87</u> |
| Materials (superconductivity) | MIC | 15,542 | 1.7e+04 | 1.33e+03 | 447 | 1.68 | 1.68 | 39.5 | 0.830 ± 0.005 | <u>0.87</u> |
| Materials (superconductivity) | dCor (naive) | 5,000 | 1.84e+03 | 500 | 47 | 2.10 | 2.09 | 573 | – | – |

Cost columns: median of the outer repeats at the largest n per measure (naive dCor at its own largest n, ratio to ξₙ at that n). R² is mean ± SD over the evaluation repeats (e1_04).

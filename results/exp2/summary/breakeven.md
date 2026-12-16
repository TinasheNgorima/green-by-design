# Break-even digest (e2_04_breakeven.py)

n*: interpolation between measured Exp 1 sizes (per-n medians of 3 repeats). Energies net of idle; condition C = one ranking at full n.

## Per cell (main arm, runs with a submission)

| Dataset | Model | Cond. | n | Model calls (kJ) | Overhead (kJ) | K*best (MIC→ξₙ) | K* vs MIC (realised) | never vs MIC | K* vs all four | never vs all four | ΔE single use vs ξₙ (kJ) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tcga | llama | A | 20 | 5.4 | 5.8 | 0.54 | 0.69 | 20% | 0.63 | 0% | +7.0 |
| tcga | llama | B | 19 | 5.6 | 5.6 | 0.55 | 0.56 | 0% | 0.52 | 0% | +5.6 |
| tcga | llama | A+B | 39 | 5.6 | 5.8 | 0.55 | 0.61 | 10% | 0.57 | 0% | +6.3 |
| tcga | qwen | A | 10 | 62.2 | 62.3 | 6.1 | ∞ | 100% | ∞ | 100% | +71.8 |
| tcga | qwen | B | 10 | 33.1 | 41.0 | 3.3 | 4 | 0% | 3.7 | 0% | +41.0 |
| tcga | qwen | A+B | 20 | 54.5 | 58.6 | 5.4 | ∞ | 50% | ∞ | 50% | +62.8 |
| fredmd | llama | A | 20 | 4.9 | 4.9 | 48 | 55 | 20% | 48 | 0% | +5.0 |
| fredmd | llama | B | 20 | 5.3 | 5.3 | 52 | 52 | 0% | 45 | 0% | +5.3 |
| fredmd | llama | A+B | 40 | 5.0 | 5.1 | 49 | 53 | 10% | 46 | 0% | +5.1 |
| fredmd | qwen | A | 10 | 59.4 | 59.4 | 579 | ∞ | 100% | ∞ | 100% | +59.5 |
| fredmd | qwen | B | 10 | 45.1 | 45.3 | 440 | 468 | 20% | 411 | 0% | +45.3 |
| fredmd | qwen | A+B | 20 | 53.2 | 53.2 | 519 | ∞ | 60% | ∞ | 50% | +53.3 |
| supercond | llama | A | 20 | 4.4 | 4.4 | 0.38 | 0.4 | 15% | 0.39 | 0% | +4.6 |
| supercond | llama | B | 20 | 4.4 | 4.4 | 0.38 | 0.39 | 0% | 0.38 | 0% | +4.4 |
| supercond | llama | A+B | 40 | 4.4 | 4.4 | 0.38 | 0.39 | 8% | 0.39 | 0% | +4.5 |
| supercond | qwen | A | 10 | 59.1 | 59.1 | 5.2 | ∞ | 100% | ∞ | 100% | +67.0 |
| supercond | qwen | B | 10 | 44.2 | 51.7 | 3.9 | 4.5 | 0% | 4.5 | 0% | +51.7 |
| supercond | qwen | A+B | 20 | 55.3 | 57.7 | 4.8 | ∞ | 50% | ∞ | 50% | +62.8 |

## n* — sample size at which K reuses of a MIC→ξₙ swap repay the model-call energy

| Dataset | Model | Cond. | K | n* | 95 % interval | measured range | share beyond range | extrapolated (sensitivity only) |
|---|---|---|---|---|---|---|---|---|
| tcga | llama | A | 1 | 5,951 | 4,362–6,816 | 500–9,310 | 0% | 5,984 |
| tcga | llama | A | 5 | 2,092 | 2,003–2,329 | 500–9,310 | 0% | 2,151 |
| tcga | llama | A | 10 | 1,330 | 1,282–1,499 | 500–9,310 | 0% | 1,385 |
| tcga | llama | B | 1 | 6,102 | 4,331–6,713 | 500–9,310 | 0% | 6,120 |
| tcga | llama | B | 5 | 2,140 | 1,984–2,320 | 500–9,310 | 0% | 2,200 |
| tcga | llama | B | 10 | 1,361 | 1,251–1,475 | 500–9,310 | 0% | 1,416 |
| tcga | llama | A+B | 1 | 6,095 | 4,404–6,630 | 500–9,310 | 0% | 6,113 |
| tcga | llama | A+B | 5 | 2,138 | 2,028–2,283 | 500–9,310 | 0% | 2,197 |
| tcga | llama | A+B | 10 | 1,360 | 1,291–1,460 | 500–9,310 | 0% | 1,415 |
| tcga | qwen | A | 1 | > 9,310 | – | 500–9,310 | 100% | 28,265 |
| tcga | qwen | A | 5 | > 9,310 | – | 500–9,310 | 100% | 10,150 |
| tcga | qwen | A | 10 | 6,566 | 4,590–6,982 | 500–9,310 | 0% | 6,531 |
| tcga | qwen | B | 1 | > 9,310 | – | 500–9,310 | 100% | 18,923 |
| tcga | qwen | B | 5 | 6,868 | 4,539–unbounded | 500–9,310 | 5% | 6,796 |
| tcga | qwen | B | 10 | 4,263 | 3,271–5,832 | 500–9,310 | 0% | 4,374 |
| tcga | qwen | A+B | 1 | > 9,310 | – | 500–9,310 | 100% | 25,976 |
| tcga | qwen | A+B | 5 | > 9,310 | – | 500–9,310 | 87% | 9,328 |
| tcga | qwen | A+B | 10 | 5,971 | 4,097–6,494 | 500–9,310 | 0% | 6,002 |
| fredmd | llama | A | 1 | > 757 | – | 100–757 | 100% | 6,943 |
| fredmd | llama | A | 5 | > 757 | – | 100–757 | 100% | 2,706 |
| fredmd | llama | A | 10 | > 757 | – | 100–757 | 100% | 1,803 |
| fredmd | llama | B | 1 | > 757 | – | 100–757 | 100% | 7,282 |
| fredmd | llama | B | 5 | > 757 | – | 100–757 | 100% | 2,838 |
| fredmd | llama | B | 10 | > 757 | – | 100–757 | 100% | 1,891 |
| fredmd | llama | A+B | 1 | > 757 | – | 100–757 | 100% | 7,085 |
| fredmd | llama | A+B | 5 | > 757 | – | 100–757 | 100% | 2,761 |
| fredmd | llama | A+B | 10 | > 757 | – | 100–757 | 100% | 1,840 |
| fredmd | qwen | A | 1 | > 757 | – | 100–757 | 100% | 30,022 |
| fredmd | qwen | A | 5 | > 757 | – | 100–757 | 100% | 11,696 |
| fredmd | qwen | A | 10 | > 757 | – | 100–757 | 100% | 7,793 |
| fredmd | qwen | B | 1 | > 757 | – | 100–757 | 100% | 25,557 |
| fredmd | qwen | B | 5 | > 757 | – | 100–757 | 100% | 9,956 |
| fredmd | qwen | B | 10 | > 757 | – | 100–757 | 100% | 6,634 |
| fredmd | qwen | A+B | 1 | > 757 | – | 100–757 | 100% | 28,137 |
| fredmd | qwen | A+B | 5 | > 757 | – | 100–757 | 100% | 10,961 |
| fredmd | qwen | A+B | 10 | > 757 | – | 100–757 | 100% | 7,304 |
| supercond | llama | A | 1 | 9,720 | 9,126–9,943 | 500–15,542 | 0% | 9,551 |
| supercond | llama | A | 5 | 4,001 | 3,740–4,151 | 500–15,542 | 0% | 3,683 |
| supercond | llama | A | 10 | 2,570 | 2,376–2,725 | 500–15,542 | 0% | 2,443 |
| supercond | llama | B | 1 | 9,740 | 9,497–10,174 | 500–15,542 | 0% | 9,574 |
| supercond | llama | B | 5 | 4,011 | 3,916–4,247 | 500–15,542 | 0% | 3,692 |
| supercond | llama | B | 10 | 2,577 | 2,478–2,784 | 500–15,542 | 0% | 2,449 |
| supercond | llama | A+B | 1 | 9,720 | 9,466–9,955 | 500–15,542 | 0% | 9,551 |
| supercond | llama | A+B | 5 | 4,001 | 3,876–4,138 | 500–15,542 | 0% | 3,683 |
| supercond | llama | A+B | 10 | 2,570 | 2,478–2,719 | 500–15,542 | 0% | 2,443 |
| supercond | qwen | A | 1 | > 15,542 | – | 500–15,542 | 100% | 44,681 |
| supercond | qwen | A | 5 | > 15,542 | – | 500–15,542 | 98% | 17,223 |
| supercond | qwen | A | 10 | 11,286 | 11,068–13,113 | 500–15,542 | 0% | 11,424 |
| supercond | qwen | B | 1 | > 15,542 | – | 500–15,542 | 100% | 37,632 |
| supercond | qwen | B | 5 | 13,733 | 11,703–15,012 | 500–15,542 | 0% | 14,506 |
| supercond | qwen | B | 10 | 9,784 | 8,234–10,595 | 500–15,542 | 0% | 9,622 |
| supercond | qwen | A+B | 1 | > 15,542 | – | 500–15,542 | 100% | 42,953 |
| supercond | qwen | A+B | 5 | 15,309 | 13,707–unbounded | 500–15,542 | 35% | 16,557 |
| supercond | qwen | A+B | 10 | 10,926 | 9,766–11,309 | 500–15,542 | 0% | 10,982 |

K* = reuses of the agent's decision needed before its overhead is repaid; ∞ = the chosen pipeline is not cheaper than the reference, so no number of reuses repays it. n* is interpolated between measured sizes; '> n' means the break-even lies beyond the largest measured size (a bound, not an estimate). The extrapolated column uses log-log fits and is a sensitivity check only.

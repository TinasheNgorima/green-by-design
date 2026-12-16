# Data

This repository contains no data. Rebuild the three inputs with:

```bash
python tools/fetch_inputs.py
```

The script downloads each input below, checks it against the SHA-256 values in
`inputs.lock.json`, and writes it to `data/inputs/` (ignored by git). FRED-MD and
Superconductivity are rebuilt from their public sources; the TCGA matrix is downloaded
as published. Each input is then checked against a fingerprint of the file used in the
chapter. If you already have `fred_md.csv` and `sc_mean.csv`, pass their folder with `--raw-dir`.

| Input | Source | Licence / terms | Processing |
|---|---|---|---|
| `fred_md.csv` | FRED-MD, 2026-03 vintage (McCracken & Ng, 2016), Federal Reserve Bank of St. Louis | FRED Services Terms of Use; redistribution needs the Bank's permission, so the file is downloaded, not shipped | none; Exp 1 applies the McCracken & Ng transformation codes |
| `superconductivity.npz` | `sc_mean.csv` from Matasov & Krasavina (2020), github.com/matasovav/DATA_SC (commit 034bbb8), deduplicated from Hamidieh (2018), UCI ML Repository, doi:10.24432/C53P47 | UCI original: CC BY 4.0; the deduplicated file has no stated licence, so it is downloaded, not shipped | 81 features, `material` (chemical formula) removed, target `critical_temp`; n = 15,542 |
| `tcga_ksaai.npz` | TCGA PanCanAtlas EB++AdjustPANCAN IlluminaHiSeq RNASeqV2 gene expression, via the UCSC Xena hub (NCI Genomic Data Commons open-access data); the 9,310 × 500 matrix used in the chapter is published as-is in its Zenodo data record | open access under the NIH Genomic Data Sharing Policy: acknowledge the source, do not attempt to identify participants | exported from the KsaaiP2 Zarr store of the source file (float32 values): 11,060 of 11,069 samples drawn with `np.sort(default_rng(42).choice(11069, 11060, replace=False))`, the 500 genes ranked highest by the store's variance ranking (in gene order), target = the store's housekeeping-gene mean (ACTB, GAPDH, B2M, HPRT1, SDHA; none of them among the features); the 1,750 samples with missing values then removed. `tools/provenance/export_tcga_for_exp1.py` is the script that made it |

Please cite the original sources (see the chapter's reference list) when you use these data.

The same sources and processing are used by the KsaaiP2 pipeline
(github.com/TinasheNgorima/ksaai_scalability, doi:10.5281/zenodo.20051407).

Why the TCGA matrix is published rather than rebuilt: the Zarr store it was exported from
was built by an earlier version of the KsaaiP2 converter, whose gene ranking and target
cannot be reproduced from the current public code. The sample selection does reproduce
exactly. Publishing the matrix keeps the chapter's results reproducible to the last digit.

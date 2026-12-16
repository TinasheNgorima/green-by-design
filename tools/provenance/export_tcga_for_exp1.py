"""Export one TCGA matrix from the KsaaiP2 Zarr store for Experiment 1.

PROVENANCE RECORD. This is the script that made data/inputs/tcga_ksaai.npz (18 Nov 2026).
Readers do not need to run it: tools/fetch_inputs.py downloads that exact file from its
Zenodo data record. It is kept to document how the matrix was selected.

Run this ONCE, in an environment that has zarr 2.x (on Nash's laptop: `base`),
NOT in the exp1 environment:

    python tools/provenance/export_tcga_for_exp1.py --ksaai <path-to-ksaai_scalability> --p 500 --n 11060

Why it reads the store directly (18 Nov 2026)
--------------------------------------------
The laptop's tcga.zarr holds X, y_hk, var_rank and gene_names but no
`sample_barcodes`, so `ngorima2025.tcga.TCGA(...)` fails in its constructor.
This script reproduces `TCGA.subsample(n, p, rng, target="hk",
feature_strategy="topvar")` line for line, with the same RNG call order as
KsaaiP2 Step 2 (`_load_tcga`: rng = default_rng(42), then subsample is the
first draw):

    rows = np.sort(rng.choice(n_full, size=n, replace=False))
    cols = np.sort(var_rank[:p])
    X    = X_store.oindex[rows, cols]      (float32 -> float64)
    y    = y_hk[rows]

so the rows, genes and target are the ones KsaaiP2 Step 2 would get from this
store. Output: data/raw/tcga_ksaai.npz (+ .json provenance).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import zarr

ap = argparse.ArgumentParser()
ap.add_argument("--ksaai", required=True, help="path to the ksaai_scalability folder")
ap.add_argument("--zarr", default=None, help="override path to tcga.zarr")
ap.add_argument("--p", type=int, default=500, help="number of genes (KsaaiP2 Step 2: 500)")
ap.add_argument("--n", type=int, default=11060, help="number of samples (KsaaiP2 Step 2: 11,060)")
ap.add_argument("--seed", type=int, default=42, help="KsaaiP2 Step 2 seed")
ap.add_argument("--out", default="data/raw/tcga_ksaai.npz")
ap.add_argument("--keep-incomplete", action="store_true",
                help="keep samples with missing values (default: drop them)")
a = ap.parse_args()

zpath = Path(a.zarr) if a.zarr else Path(a.ksaai).resolve() / "data" / "processed" / "tcga.zarr"
g = zarr.open_group(str(zpath), mode="r")
for key in ("X", "y_hk", "var_rank"):
    if key not in g:
        raise SystemExit(f"{zpath} has no '{key}' array; found {list(g.array_keys())}")

n_full, p_full = g["X"].shape
n, p = min(a.n, n_full), min(a.p, p_full)
print(f"Zarr store: {n_full} samples x {p_full} genes; exporting n={n}, p={p}, target=hk, seed={a.seed}")

# --- identical to TCGA.subsample(..., feature_strategy="topvar") ---------------
rng = np.random.default_rng(a.seed)
rows = np.sort(rng.choice(n_full, size=n, replace=False))
cols = np.sort(np.asarray(g["var_rank"][:p]))
X = np.asarray(g["X"].oindex[rows, cols], dtype=np.float32).astype(np.float64)
y = np.asarray(g["y_hk"][:], dtype=np.float32)[rows].astype(np.float64)
# ---------------------------------------------------------------------------------

# --- missing values (18 Nov): the laptop store has NaNs concentrated in ~16% of samples
# (1,750 of the 11,060 drawn; 809 of them > 50% missing), and every gene is affected only
# through those samples. Dropping incomplete samples keeps KsaaiP2's rows-then-genes
# selection and leaves a complete matrix; no imputation.
n_drawn = X.shape[0]
complete = np.isfinite(X).all(axis=1) & np.isfinite(y)
if not a.keep_incomplete:
    X, y, rows = X[complete], y[complete], rows[complete]
    print(f"Dropped {n_drawn - int(complete.sum())} incomplete samples "
          f"({(n_drawn - complete.sum()) / n_drawn:.1%}); kept n={X.shape[0]} complete samples")

if "gene_names" in g:
    genes = np.asarray(g["gene_names"][:]).astype(str)
elif "gene_ids" in g:
    genes = np.asarray(g["gene_ids"][:]).astype(str)
else:
    genes = np.array([f"gene_{i}" for i in range(p_full)])
names = genes[cols]

# Circularity check: are any housekeeping genes (which define y_hk) among the features?
hk = [s.upper() for s in g.attrs.get("hk_genes", [])]
symbols = np.array([s.split("|", 1)[0].strip().upper() for s in names])
hk_in_X = sorted({str(s) for s in symbols[np.isin(symbols, hk)]})
if hk_in_X:
    print(f"WARNING: housekeeping genes used to build y_hk are among the {p} features: {hk_in_X}. "
          f"The target is then partly circular; check how KsaaiP2 handles this.")
else:
    print(f"Circularity check OK: none of the housekeeping genes {hk} is among the {p} features.")

out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out, X=X, y=y, names=names, task="regression")
prov = {
    "source": str(zpath),
    "method": "direct Zarr read replicating ngorima2025.tcga.TCGA.subsample (topvar, target hk)",
    "zarr_shape": [int(n_full), int(p_full)],
    "zarr_attrs": {k: v for k, v in dict(g.attrs).items() if isinstance(v, (str, int, float, list))},
    "n_drawn": int(n_drawn), "n_incomplete_dropped": int(n_drawn - X.shape[0]),
    "n": int(X.shape[0]), "p": int(X.shape[1]), "seed": a.seed, "target": "y_hk",
    "rows_sha1": __import__("hashlib").sha1(rows.tobytes()).hexdigest(),
    "cols_sha1": __import__("hashlib").sha1(cols.astype(np.int64).tobytes()).hexdigest(),
    "hk_genes_in_features": hk_in_X,
    "non_finite": int((~np.isfinite(X)).sum() + (~np.isfinite(y)).sum()),
}
out.with_suffix(".json").write_text(json.dumps(prov, indent=2))
print(f"Saved {out}  X={X.shape}  y={y.shape}  non-finite={prov['non_finite']}")

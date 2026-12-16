"""Post-hoc accuracy of a submitted selection (not metered), using the Exp 1 code.

fixed_set: the submitted features, fitted on each of the 5 e1_04 splits with both models.
    Caveat: the agent selected on one split's training rows, which overlap the other splits'
    test rows, so splits other than the agent split are mildly optimistic.
replay: if the submission equals the top-k of one rank_features call (measure m, n_rows r), the
    pipeline is re-run per split exactly as e1_04 does (rank on that split's training rows, then
    fit). Full-n pipelines are read from Exp 1's accuracy_splits.csv, so they equal condition C;
    subsampled ones are computed once and cached.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from exp1.measures import rank_features

from .data_prep import Prepared, split_seed


def provenance(box_log: list[dict], submitted: list[str] | None, k: int) -> dict:
    """Which tool output the submitted set came from."""
    if not submitted:
        return {"provenance": "none", "pipeline_measure": "", "pipeline_n_rows": None,
                "best_jaccard": np.nan, "best_jaccard_measure": ""}
    S = set(submitted)
    match, best = None, (0.0, "")
    for e in box_log:
        info = e.get("info") or {}
        if e["tool"] == "rank_features" and info:
            T = set(info["top10"]) if len(info["top10"]) == k else set(info["returned"][:k])
            if T == S:
                match = ("measure", info["measure"], info["n_rows"])
            jac = len(S & T) / len(S | T)
            if jac >= best[0]:
                best = (jac, info["measure"])
        elif e["tool"] == "random_features" and info and set(info["returned"][:k]) == S:
            match = ("random", "random", None)
    if match:
        kind, m, r = match
        return {"provenance": m, "pipeline_measure": m if kind == "measure" else "",
                "pipeline_n_rows": r, "best_jaccard": 1.0, "best_jaccard_measure": m}
    return {"provenance": "custom", "pipeline_measure": "", "pipeline_n_rows": None,
            "best_jaccard": best[0] if best[1] else np.nan, "best_jaccard_measure": best[1]}


class PostHoc:
    def __init__(self, cfg: dict, cfg1: dict, out_dir: Path):
        self.cfg, self.cfg1 = cfg, cfg1
        self.k = cfg["agent"]["k"]
        self._fixed: dict = {}
        self.cache_path = out_dir / "replay_cache.json"
        self._replay = json.loads(self.cache_path.read_text()) if self.cache_path.is_file() else {}
        p = Path(cfg["posthoc"].get("exp1_accuracy_csv", ""))
        self.exp1 = pd.read_csv(p) if p.is_file() else None

    # ------------------------------------------------------------------ fixed set
    def fixed_set(self, d: Prepared, feats: list[str]) -> dict:
        from e1_04_accuracy import fit_score

        key = (d.name, frozenset(feats))
        if key not in self._fixed:
            idx = {n: i for i, n in enumerate(d.names)}
            cols = np.sort([idx[f] for f in feats])
            out = {}
            for m in [d.primary_model] + ([d.secondary_model] if d.secondary_model else []):
                s = [fit_score(d.X[np.ix_(tr, cols)], d.y[tr], d.X[np.ix_(te, cols)], d.y[te], d.task, m,
                               d.models.get(m) or {}, split_seed(self.cfg1, i))
                     for i, (tr, te) in enumerate(d.splits)]
                role = "primary" if m == d.primary_model else "secondary"
                out[f"fixed_{role}_mean"], out[f"fixed_{role}_sd"] = float(np.mean(s)), float(np.std(s, ddof=1))
                out[f"fixed_{role}_splits"] = ";".join(f"{v:.4f}" for v in s)
            self._fixed[key] = out
        return self._fixed[key]

    # ------------------------------------------------------------------ replay
    def replay(self, d: Prepared, measure: str, n_rows: int | None, scorers: dict) -> dict:
        full =n_rows is None or n_rows >= len(d.splits[-1][0])
        ck = f"{d.name}|{measure}|{'full' if full else n_rows}|k{self.k}"
        if ck in self._replay:
            return self._replay[ck]
        out = {}
        if full and self.exp1 is not None:
            e = self.exp1[(self.exp1["dataset"] == d.name) & (self.exp1["method"] == measure)
                          & (self.exp1["k"] == self.k)]
            for m, role in [(d.primary_model, "primary"), (d.secondary_model, "secondary")]:
                s = e[e["model"] == m].sort_values("split")["score"].to_numpy() if m else []
                if len(s):
                    out[f"replay_{role}_mean"], out[f"replay_{role}_sd"] = float(np.mean(s)), float(np.std(s, ddof=1))
            if out:
                out["replay_source"] = "exp1_accuracy_splits"
        if not out:
            from e1_04_accuracy import fit_score

            res = {d.primary_model: [], **({d.secondary_model: []} if d.secondary_model else {})}
            for i, (tr, te) in enumerate(d.splits):
                rng = np.random.default_rng(split_seed(self.cfg1, i))      # as e1_04._job
                rows = tr if full else np.sort(rng.choice(tr, min(n_rows, len(tr)), replace=False))
                sc = np.nan_to_num(rank_features(d.X[rows], d.y[rows], scorers[measure], rng), nan=-np.inf)
                cols = np.sort(np.argsort(-sc, kind="stable")[: self.k])
                for m in res:
                    res[m].append(fit_score(d.X[np.ix_(tr, cols)], d.y[tr], d.X[np.ix_(te, cols)], d.y[te],
                                            d.task, m, d.models.get(m) or {}, split_seed(self.cfg1, i)))
            for m, s in res.items():
                role = "primary" if m == d.primary_model else "secondary"
                out[f"replay_{role}_mean"], out[f"replay_{role}_sd"] = float(np.mean(s)), float(np.std(s, ddof=1))
            out["replay_source"] = "computed"
        out["replay_n_rows"] = "full" if full else int(n_rows)
        self._replay[ck] = out
        self.cache_path.write_text(json.dumps(self._replay, indent=1))
        return out

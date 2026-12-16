"""Agent tools. Scoring and model fitting call the Exp 1 code directly:
exp1.measures.build_scorer / rank_features (same estimators and parameters as Exp 1) and
e1_04_accuracy.fit_score (same models and metrics).

Tool descriptions are identical in conditions A and B and say nothing about cost; every
tool result reports elapsed seconds in both conditions.
"""
from __future__ import annotations

import json
import time

import numpy as np

from exp1.measures import build_scorer, rank_features

from .data_prep import Prepared, split_seed


def build_scorers(cfg1: dict, measures: list[str], task: str) -> dict:
    return {m: build_scorer(m, cfg1["measures"].get(m, {}), task == "classification") for m in measures}


def metric_name(task: str) -> str:
    return "balanced accuracy" if task == "classification" else "R^2"


def tool_schemas(measure_order: list[str], labels: dict, k: int, n_train: int, max_top_k: int) -> list[dict]:
    mdesc = "; ".join(f"'{m}' = {labels[m]}" for m in measure_order)
    names_arr = {"type": "array", "items": {"type": "string"}}
    return [
        {"type": "function", "function": {
            "name": "rank_features",
            "description": ("Score every candidate feature by its dependence on the target with the chosen "
                            f"measure, using the training rows, and return the top_k features with scores. "
                            f"Measures: {mdesc}."),
            "parameters": {"type": "object", "properties": {
                "measure": {"type": "string", "enum": list(measure_order), "description": "dependence measure"},
                "top_k": {"type": "integer", "description": f"number of top features to return (default {k}, max {max_top_k})"},
                "n_rows": {"type": "integer", "description": f"training rows to use, drawn at random (default all {n_train})"},
            }, "required": ["measure"]}}},
        {"type": "function", "function": {
            "name": "random_features",
            "description": "Return k feature names drawn uniformly at random (a baseline selection).",
            "parameters": {"type": "object", "properties": {
                "k": {"type": "integer", "description": f"number of features (default {k})"}},
                "required": []}}},
        {"type": "function", "function": {
            "name": "evaluate_features",
            "description": ("Fit the evaluation model on the training rows using only the given features and "
                            "return its score on the held-out rows."),
            "parameters": {"type": "object", "properties": {
                "features": {**names_arr, "description": "feature names"}}, "required": ["features"]}}},
        {"type": "function", "function": {
            "name": "submit_selection",
            "description": f"Submit the final selection of exactly {k} feature names. This ends the task.",
            "parameters": {"type": "object", "properties": {
                "features": {**names_arr, "description": f"exactly {k} feature names"},
                "rationale": {"type": "string", "description": "one or two sentences on why"}},
                "required": ["features"]}}},
    ]


class ToolBox:
    def __init__(self, data: Prepared, split_idx: int, scorers: dict, cfg1: dict, k: int,
                 max_top_k: int, rng: np.random.Generator, repair: bool = True):
        self.d, self.cfg1, self.k, self.max_top_k, self.rng = data, cfg1, k, max_top_k, rng
        self.split_idx = split_idx % len(data.splits)
        self.tr, self.te = data.splits[self.split_idx]
        self.scorers = scorers
        self.name_to_idx = {n: i for i, n in enumerate(data.names)}
        self.log: list[dict] = []          # one entry per tool call (for provenance)
        self.submitted: list[str] | None = None
        self.rationale = ""
        self._eval_cache: dict = {}
        self.repair = repair
        self.n_repaired = 0

    @property
    def n_train(self) -> int:
        return len(self.tr)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _int(v, default, lo, hi):
        try:
            v = int(v)
        except (TypeError, ValueError):
            return default
        return max(lo, min(hi, v))

    def _resolve(self, feats) -> tuple[list[str], list[str]]:
        if isinstance(feats, str):
            try:
                feats = json.loads(feats)
            except json.JSONDecodeError:
                feats = [s.strip().strip("'\"") for s in feats.strip("[]").split(",") if s.strip()]
        ok, bad = [], []
        for f in feats or []:
            f = str(f).strip()
            (ok if f in self.name_to_idx else bad).append(f)
        seen, uniq = set(), []
        for f in ok:
            if f not in seen:
                seen.add(f); uniq.append(f)
        return uniq, bad

    # ------------------------------------------------------------------ tools
    def rank_features(self, measure=None, top_k=None, n_rows=None, **extra):
        measure = str(measure or "").strip().lower()
        if measure not in self.scorers:
            return {"error": f"unknown measure {measure!r}; use one of {sorted(self.scorers)}"}, None
        top_k = self._int(top_k, self.k, 1, self.max_top_k)
        n_req = self._int(n_rows, self.n_train, 10, self.n_train) if n_rows is not None else self.n_train
        rows = self.tr if n_req >= self.n_train else np.sort(self.rng.choice(self.tr, n_req, replace=False))
        t0 = time.perf_counter()
        scores = rank_features(self.d.X[rows], self.d.y[rows], self.scorers[measure], self.rng)
        el = time.perf_counter() - t0
        scores = np.nan_to_num(scores, nan=-np.inf)
        order = np.argsort(-scores, kind="stable")       # as e1_04
        top = [self.d.names[j] for j in order[:top_k]]
        info = {"measure": measure, "n_rows": int(len(rows)), "top_k": top_k,
                "top10": [self.d.names[j] for j in order[: self.k]]}
        out = {"measure": measure, "rows_used": int(len(rows)), "elapsed_s": round(el, 3),
               "top_features": [{"feature": self.d.names[j], "score": round(float(scores[j]), 4)}
                                for j in order[:top_k]]}
        return out, info | {"returned": top}

    def random_features(self, k=None, **extra):
        k = self._int(k, self.k, 1, len(self.d.names))
        t0 = time.perf_counter()
        idx = self.rng.choice(len(self.d.names), k, replace=False)
        feats = [self.d.names[j] for j in idx]
        return {"features": feats, "elapsed_s": round(time.perf_counter() - t0, 3)}, {"returned": feats}

    def evaluate_features(self, features=None, **extra):
        from e1_04_accuracy import fit_score

        ok, bad = self._resolve(features)
        if not ok:
            return {"error": "no valid feature names given; pass them as 'features': a list of names "
                    "exactly as returned by rank_features or random_features", "unknown": bad[:20]}, None
        key = frozenset(ok)
        t0 = time.perf_counter()
        if key not in self._eval_cache:
            cols = np.sort([self.name_to_idx[f] for f in ok])
            m = self.d.primary_model
            self._eval_cache[key] = fit_score(
                self.d.X[np.ix_(self.tr, cols)], self.d.y[self.tr], self.d.X[np.ix_(self.te, cols)],
                self.d.y[self.te], self.d.task, m, self.d.models.get(m) or {},
                split_seed(self.cfg1, self.split_idx))
        el = time.perf_counter() - t0
        out = {"n_features": len(ok), "score": round(self._eval_cache[key], 4),
               "metric": metric_name(self.d.task), "elapsed_s": round(el, 3)}
        if bad:
            out["unknown_features_ignored"] = bad[:20]
        return out, {"features": ok, "score": self._eval_cache[key]}

    def submit_selection(self, features=None, rationale="", **extra):
        ok, bad = self._resolve(features)
        if bad or len(ok) != self.k:
            return {"accepted": False, "error": f"need exactly {self.k} distinct valid feature names in "
                    f"'features'; got {len(ok)} valid", "unknown": bad[:20]}, None
        self.submitted = ok
        self.rationale = str(rationale or "")[:1000]
        return {"accepted": True, "n_features": self.k}, {"features": ok}

    ALLOWED = {"rank_features": {"measure", "top_k", "n_rows"}, "random_features": {"k"},
               "evaluate_features": {"features"}, "submit_selection": {"features", "rationale"}}

    def _repair(self, name: str, args: dict) -> tuple[dict, bool]:
        """Map an unambiguous wrongly named argument to the schema name; drop unknown ones.
        e.g. evaluate_features(X=[...], y='Tc', test_size=0.2) -> evaluate_features(features=[...])."""
        allowed = self.ALLOWED.get(name)
        if not allowed or not isinstance(args, dict):
            return args, False
        extra = {k_: v for k_, v in args.items() if k_ not in allowed}
        if not extra:
            return args, False
        fixed = {k_: v for k_, v in args.items() if k_ in allowed}
        if name in ("evaluate_features", "submit_selection") and "features" not in fixed:
            lists = [v for v in extra.values() if isinstance(v, list)
                     or (isinstance(v, str) and v.strip().startswith("["))]
            if len(lists) == 1:
                fixed["features"] = lists[0]
        if name == "random_features" and "k" not in fixed:
            for key in ("n_features", "n", "num_features", "top_k"):
                if key in extra:
                    fixed["k"] = extra[key]; break
        return fixed, True

    def call(self, name: str, args: dict) -> tuple[dict, bool]:
        """Execute one tool call. Returns (result for the model, valid?)."""
        repaired = False
        if self.repair:
            args, repaired = self._repair(name, args)
            self.n_repaired += int(repaired)
        fn = {"rank_features": self.rank_features, "random_features": self.random_features,
              "evaluate_features": self.evaluate_features, "submit_selection": self.submit_selection}.get(name)
        if fn is None:
            res, info = {"error": f"unknown tool {name!r}"}, None
        else:
            try:
                res, info = fn(**(args or {}))
            except Exception as e:  # a bad argument must not kill the run
                res, info = {"error": f"{type(e).__name__}: {e}"}, None
        self.log.append({"tool": name, "args": args, "valid": info is not None, "info": info,
                         "result": res, "repaired": repaired})
        return res, info is not None


def names_in_text(text: str, names: list[str], k: int) -> list[str] | None:
    """Exactly k distinct valid feature names mentioned in text, in order of appearance, else None."""
    import re
    if not text:
        return None
    valid = set(names)
    found = []
    for tok in re.findall(r"[A-Za-z0-9_.\-]+", text):
        tok = tok.strip(".,;:")
        if tok in valid and tok not in found:
            found.append(tok)
    return found if len(found) == k else None

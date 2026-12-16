"""Prompt assembly. A and B differ ONLY in the guidance block appended to the system prompt."""
from __future__ import annotations

import numpy as np

from .tools import metric_name


def measure_order(cfg: dict, run_idx: int, ds: str) -> list[str]:
    """Shuffled per (run index, dataset); the same for A and B and for both models."""
    ms = list(cfg["agent"]["measures"])
    ds_i = list(cfg["datasets"]).index(ds) if ds in cfg["datasets"] else sum(map(ord, ds))
    rng = np.random.default_rng([cfg["base_seed"], run_idx, ds_i])
    return [ms[i] for i in rng.permutation(len(ms))]


def session_tag(rng: np.random.Generator) -> str:
    """Random first line, so no run reuses another run's KV cache."""
    return "".join(rng.choice(list("0123456789abcdef"), 12))


def build_messages(cfg: dict, condition: str, ds: str, paraphrase: int, n_train: int, n_test: int,
                   p: int, task: str, primary_model: str, session: str) -> list[dict]:
    pr, k = cfg["prompts"], cfg["agent"]["k"]
    system = pr["system"].format(session=session, k=k, max_calls=cfg["agent"]["max_llm_calls"])
    if condition == "B":
        system += "\n\n" + pr["guidance_B"].format(k=k)
    t = cfg["dataset_text"][ds]
    user = pr["task"][paraphrase].format(
        domain=t["domain"], description=" ".join(t["description"].split()), n_train=n_train,
        n_test=n_test, p=p, k=k, model_text=cfg["model_text"].get(primary_model, primary_model),
        metric=metric_name(task))
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def nudge(cfg: dict) -> dict:
    return {"role": "user", "content": " ".join(cfg["prompts"]["nudge"].format(k=cfg["agent"]["k"]).split())}


def budget_warning(cfg: dict, left: int) -> dict:
    return {"role": "user", "content": " ".join(cfg["prompts"]["budget_warning"].format(
        left=left, k=cfg["agent"]["k"]).split())}

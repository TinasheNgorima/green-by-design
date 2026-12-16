"""Thin client for the Ollama REST API (no extra dependency: uses requests)."""
from __future__ import annotations

import time

import requests


class Ollama:
    def __init__(self, host: str = "http://127.0.0.1:11434", timeout: float = 1200):
        self.host = host.rstrip("/")
        self.timeout = timeout

    def _get(self, path: str) -> dict:
        r = requests.get(self.host + path, timeout=30)
        r.raise_for_status()
        return r.json()

    def _post(self, path: str, body: dict, timeout: float | None = None) -> dict:
        r = requests.post(self.host + path, json=body, timeout=timeout or self.timeout)
        if r.status_code >= 400:
            raise RuntimeError(f"Ollama {path} HTTP {r.status_code}: {r.text[:500]}")
        return r.json()

    # ----------------------------------------------------------------- info
    def version(self) -> str:
        return self._get("/api/version").get("version", "?")

    def tags(self) -> list[dict]:
        return self._get("/api/tags").get("models", [])

    def digest(self, model: str) -> str | None:
        for m in self.tags():
            if m.get("name") == model or m.get("model") == model:
                return m.get("digest")
        return None

    def show(self, model: str) -> dict:
        return self._post("/api/show", {"model": model}, timeout=60)

    def ps(self) -> list[dict]:
        return self._get("/api/ps").get("models", [])

    def loaded(self, model: str) -> dict | None:
        for m in self.ps():
            if m.get("name") == model or m.get("model") == model:
                return m
        return None

    # ----------------------------------------------------------------- load / unload
    def unload(self, model: str, wait_s: float = 60) -> None:
        self._post("/api/generate", {"model": model, "keep_alive": 0}, timeout=60)
        t0 = time.time()
        while self.loaded(model) and time.time() - t0 < wait_s:
            time.sleep(0.5)

    def unload_all(self) -> None:
        for m in self.ps():
            self.unload(m.get("name") or m.get("model"))

    def load(self, model: str, options: dict, keep_alive=-1) -> dict:
        """Empty generate request: loads the model with these runner options (num_ctx, num_thread)."""
        runner = {k: options[k] for k in ("num_ctx", "num_thread") if k in options}
        return self._post("/api/generate", {"model": model, "keep_alive": keep_alive, "options": runner})

    # ----------------------------------------------------------------- chat
    def chat(self, model: str, messages: list[dict], tools: list[dict] | None, options: dict,
             think=None, keep_alive=-1) -> dict:
        body = {"model": model, "messages": messages, "stream": False, "options": options,
                "keep_alive": keep_alive}
        if tools:
            body["tools"] = tools
        if think is not None:          # Llama 3.1 has no thinking capability: do not send the field
            body["think"] = think
        return self._post("/api/chat", body)


def short_digest(d: str | None) -> str:
    if not d:
        return ""
    return d.split(":")[-1][:12]

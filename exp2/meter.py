"""CodeCarbon metering of agent phases: one tracker, one CodeCarbon task per phase.

Phases: "think" (one LLM call), "do" (one tool call), "idle" (model loaded, nothing running),
"load" (model load from unloaded). tracking_mode comes from the Exp 1 config ("machine"), so the
Ollama server process is included. The tracker is built by exp1.energy._tracker, i.e. with the
same settings as every Exp 1 measurement.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from exp1.energy import _cpu_mode, _tracker

KWH_TO_J = 3.6e6


@dataclass
class Phase:
    kind: str                  # think | do | idle | load
    label: str                 # e.g. "llm#3" or "rank_features"
    wall_s: float
    energy_j: float
    cpu_j: float
    ram_j: float
    gpu_j: float
    emissions_g: float
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


class PhaseMeter:
    def __init__(self, cc: dict):
        self.tracker = _tracker(cc)
        self._n = 0
        self.cpu_mode = "unknown"
        self.cpu_model = ""

    def measure(self, kind: str, label: str, fn, *args, **kwargs):
        """Run fn(*args, **kwargs) inside one CodeCarbon task. Returns (result, Phase)."""
        self._n += 1
        self.tracker.start_task(f"{kind}:{label}:{self._n}")
        t0 = time.perf_counter()
        try:
            result = fn(*args, **kwargs)
        finally:
            wall = time.perf_counter() - t0
            d = self.tracker.stop_task()
        if not self.cpu_model:
            self.cpu_mode = _cpu_mode(self.tracker)
            self.cpu_model = getattr(d, "cpu_model", "") if d is not None else ""
        if d is None:          # CodeCarbon failed to measure: keep the run, flag the phase
            ph = Phase(kind, label, wall, float("nan"), float("nan"), float("nan"), float("nan"),
                       float("nan"))
        else:
            ph = Phase(kind, label, wall, d.energy_consumed * KWH_TO_J, d.cpu_energy * KWH_TO_J,
                       d.ram_energy * KWH_TO_J, d.gpu_energy * KWH_TO_J, d.emissions * 1e3)
        return result, ph

    def idle(self, seconds: float) -> dict:
        _, ph = self.measure("idle", "idle", time.sleep, seconds)
        return {"idle_power_w": ph.energy_j / ph.wall_s, "idle_cpu_power_w": ph.cpu_j / ph.wall_s,
                "idle_ram_power_w": ph.ram_j / ph.wall_s, "idle_wall_s": ph.wall_s,
                "cpu_mode": self.cpu_mode}

    def close(self):
        try:
            self.tracker.stop()
        except Exception:
            pass

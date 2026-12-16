"""Experiment 2, step 1: pre-flight check (Ollama running, Chrome closed). Takes about 5-10 min.

Checks, per model: Ollama version and model digests against the pins; CodeCarbon CPU mode is a
hardware counter and busy power is above idle; think=false gives no thinking text (Qwen);
the loaded context equals num_ctx; and the first agent turn on FRED-MD (condition A) is a tool
call (for Llama, a JSON tool call written in the text is acceptable: e2_02 parses it).
Report: results/exp2/preflight.json

  python e2_01_check_models.py
  python e2_01_check_models.py --models qwen
"""
from __future__ import annotations
import os as _os, pathlib as _pl
_os.chdir(_pl.Path(__file__).resolve().parent)  # all paths in configs and defaults are relative to the repo root

import argparse
import json
import time
from pathlib import Path

from exp2.setup import load_configs, pin_threads, request_options


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp2_agent.yaml")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--dataset", default="fredmd")
    ap.add_argument("--idle-seconds", type=float, default=20)
    args = ap.parse_args()
    cfg, cfg1 = load_configs(args.config)
    pin_threads(cfg1)

    import numpy as np

    from exp1.energy import MEASURED_CPU_MODES
    from exp2.agent import parse_text_calls
    from exp2.data_prep import prepare
    from exp2.meter import PhaseMeter
    from exp2.ollama_client import Ollama, short_digest
    from exp2.prompts import build_messages, measure_order, session_tag
    from exp2.tools import ToolBox, tool_schemas

    ok_all = True
    def check(cond: bool, label: str) -> bool:
        nonlocal ok_all
        ok_all &= bool(cond)
        print(f"  {'OK  ' if cond else 'FAIL'} {label}")
        return bool(cond)

    report = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "models": {}}
    client = Ollama(cfg["ollama"]["host"], cfg["ollama"]["request_timeout_s"])
    ver = client.version()
    report["ollama_version"] = ver
    print("pinning")
    check(ver == cfg["ollama"]["version"], f"Ollama version {ver} (pinned {cfg['ollama']['version']})")

    meter = PhaseMeter(cfg1["codecarbon"])
    client.unload_all()
    time.sleep(3)
    idle0 = meter.idle(args.idle_seconds)
    report["idle_unloaded"] = idle0
    print(f"energy meter: idle, no model loaded {idle0['idle_power_w']:.2f} W "
          f"(CPU {idle0['idle_cpu_power_w']:.2f} W)")
    check(idle0["cpu_mode"] in MEASURED_CPU_MODES, f"cpu mode {idle0['cpu_mode']} is a hardware counter")

    d = prepare(cfg1, args.dataset, quiet=True)
    ag, k = cfg["agent"], cfg["agent"]["k"]
    for mk in args.models or list(cfg["models"]):
        m = cfg["models"][mk]
        name, think = m["name"], m["think"]
        rep = report["models"][mk] = {"name": name}
        print(f"\n{mk}: {name}")
        dg = short_digest(client.digest(name))
        rep["digest"] = dg
        if not check(dg == m["digest"], f"digest {dg or 'NOT FOUND'} (pinned {m['digest']})"):
            continue
        show = client.show(name)
        rep["modelfile_parameters"] = show.get("parameters", "")
        rep["capabilities"] = show.get("capabilities", [])
        print("  Modelfile defaults (overridden by our options):",
              " ".join(str(show.get("parameters", "")).split()) or "-")
        opts = request_options(cfg, mk, "main", cfg["base_seed"])
        rep["options_sent"] = opts
        print("  options sent:", json.dumps(opts, sort_keys=True))
        if think is not None:
            check("thinking" in rep["capabilities"], "model has the thinking capability, think is sent as "
                  f"{think}")

        _, ph = meter.measure("load", name, client.load, name, opts, cfg["ollama"]["keep_alive"])
        rep["load"] = {"wall_s": ph.wall_s, "energy_j": ph.energy_j}
        print(f"  load {ph.wall_s:.1f} s, {ph.energy_j:.0f} J")
        lm = client.loaded(name) or {}
        ctx = lm.get("context_length")
        rep["loaded"] = {k_: lm.get(k_) for k_ in ("context_length", "size", "size_vram", "details")}
        check(ctx is None or int(ctx) == cfg["common_options"]["num_ctx"],
              f"loaded context {ctx} (num_ctx {cfg['common_options']['num_ctx']})"
              + ("  [field not reported by this Ollama]" if ctx is None else ""))
        check(not lm.get("size_vram"), f"runs on CPU (size_vram {lm.get('size_vram')})")
        idle = meter.idle(args.idle_seconds)
        rep["idle_loaded"] = idle
        print(f"  idle, model loaded {idle['idle_power_w']:.2f} W")

        msgs = [{"role": "user", "content": "In one short sentence: what does a feature-selection step do?"}]
        r, ph = meter.measure("think", "probe", client.chat, name, msgs, None, opts, think,
                              cfg["ollama"]["keep_alive"])
        msg = r.get("message", {})
        th = len(msg.get("thinking") or "") + (msg.get("content") or "").count("<think>")
        rep["probe"] = {"content": msg.get("content"), "thinking_chars": th, "eval_count": r.get("eval_count"),
                        "wall_s": ph.wall_s, "energy_j": ph.energy_j,
                        "busy_power_w": ph.energy_j / ph.wall_s}
        print(f"  probe: {r.get('eval_count')} tokens in {ph.wall_s:.1f} s, "
              f"{ph.energy_j / ph.wall_s:.1f} W  -> {(msg.get('content') or '').strip()[:100]!r}")
        check(th == 0, f"thinking chars {th}")
        check(ph.energy_j / ph.wall_s > idle["idle_power_w"], "busy power above idle")

        box = ToolBox(d, ag["agent_split"], {}, cfg1, k, ag["max_top_k"], np.random.default_rng(0))
        mo = measure_order(cfg, 0, args.dataset)
        msgs = build_messages(cfg, "A", args.dataset, 0, len(box.tr), len(box.te), len(d.names), d.task,
                              d.primary_model, session_tag(np.random.default_rng()))
        tools = tool_schemas(mo, ag["measure_labels"], k, len(box.tr), ag["max_top_k"])
        r, ph = meter.measure("think", "turn1", client.chat, name, msgs, tools, opts, think,
                              cfg["ollama"]["keep_alive"])
        msg = r.get("message", {})
        struct = msg.get("tool_calls") or []
        text = parse_text_calls(msg.get("content") or "") if not struct else []
        rep["turn1"] = {"tool_calls": struct, "text_calls": text, "content": msg.get("content"),
                        "prompt_eval_count": r.get("prompt_eval_count"), "eval_count": r.get("eval_count"),
                        "wall_s": ph.wall_s, "energy_j": ph.energy_j, "done_reason": r.get("done_reason")}
        kind = "structured" if struct else ("text (parsed)" if text else "none")
        first = (struct[0]["function"] if struct else ({"name": text[0][0], "arguments": text[0][1]} if text else {}))
        print(f"  agent turn 1: {r.get('prompt_eval_count')} prompt + {r.get('eval_count')} generated tokens, "
              f"{ph.wall_s:.0f} s, {ph.energy_j:.0f} J; call: {kind} {json.dumps(first)[:120]}")
        check(bool(struct or text), "tool call on agent turn 1")
        client.unload(name)

    meter.close()
    out = Path("results/exp2"); out.mkdir(parents=True, exist_ok=True)
    (out / "preflight.json").write_text(json.dumps(report, indent=1, default=str))
    print(f"\n{'ALL OK' if ok_all else 'SOME CHECKS FAILED'} -> {out / 'preflight.json'}")


if __name__ == "__main__":
    main()

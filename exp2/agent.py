"""One agent run: LLM calls metered as "think", tool calls metered as "do"."""
from __future__ import annotations

import json
import re
import time

from .meter import PhaseMeter
from .tools import ToolBox, names_in_text

KNOWN_TOOLS = {"rank_features", "random_features", "evaluate_features", "submit_selection"}


# --------------------------------------------------------------------------- text tool calls
def _norm_call(obj) -> tuple[str, dict] | None:
    if not isinstance(obj, dict):
        return None
    if "function" in obj and isinstance(obj["function"], dict):
        obj = obj["function"]
    name = obj.get("name")
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {}
    if name in KNOWN_TOOLS and isinstance(args, dict):
        return name, args
    return None


def parse_text_calls(text: str) -> list[tuple[str, dict]]:
    """Tool calls written into the message text instead of the structured field.

    Llama 3.1 sometimes answers with {"name": ..., "parameters": {...}} (optionally after
    <|python_tag|>); Qwen-style <tool_call>{...}</tool_call> and the qwen3_coder XML form
    <function=name><parameter=x>v</parameter></function> are also accepted.
    """
    if not text:
        return []
    calls = []
    for m in re.finditer(r"<function=([\w]+)>(.*?)</function>", text, re.S):
        args = {}
        for pm in re.finditer(r"<parameter=([\w]+)>(.*?)</parameter>", m.group(2), re.S):
            v = pm.group(2).strip()
            try:
                v = json.loads(v)
            except json.JSONDecodeError:
                pass
            args[pm.group(1)] = v
        c = _norm_call({"name": m.group(1), "arguments": args})
        if c:
            calls.append(c)
    if calls:
        return calls
    s = text.replace("<|python_tag|>", " ")
    dec = json.JSONDecoder()
    i = 0
    while True:
        i = s.find("{", i)
        if i < 0:
            break
        try:
            obj, end = dec.raw_decode(s, i)
        except json.JSONDecodeError:
            i += 1
            continue
        items = obj if isinstance(obj, list) else [obj]
        for it in items:
            c = _norm_call(it)
            if c:
                calls.append(c)
        i = end
    return calls


def _args(a) -> dict:
    if isinstance(a, str):
        try:
            return json.loads(a)
        except json.JSONDecodeError:
            return {}
    return a if isinstance(a, dict) else {}


# --------------------------------------------------------------------------- run
def run_agent(client, meter: PhaseMeter, model: str, think, options: dict, messages: list[dict],
              tools: list[dict], box: ToolBox, nudge_msg: dict, max_llm_calls: int,
              max_nudges: int, keep_alive=-1, num_ctx: int = 8192, budget_msg=None,
              budget_warning_at: int = 0, text_fallback: bool = False) -> dict:
    """budget_msg(left) -> user message, sent once when `budget_warning_at` LLM calls remain and
    nothing has been submitted. text_fallback: if the run ends unsubmitted and the last assistant
    message names exactly k valid features, record them (status 'text_submit')."""
    phases, turns = [], []
    n_llm = n_nudge = n_struct = n_text = n_invalid = n_budget = n_refused = 0
    restricted = False                       # after the budget warning only submit_selection is offered
    submit_only = [t for t in tools if t.get("function", {}).get("name") == "submit_selection"]
    status, err = "max_llm_calls", ""
    max_ctx = 0
    t_run = time.perf_counter()
    while n_llm < max_llm_calls:
        n_llm += 1
        try:
            resp, ph = meter.measure("think", f"llm#{n_llm}", client.chat, model, messages,
                                     submit_only if restricted else tools, options, think, keep_alive)
        except Exception as e:
            status, err = "error", f"LLM call {n_llm}: {e}"
            break
        msg = resp.get("message", {}) or {}
        tok = {k: resp.get(k) for k in ("prompt_eval_count", "prompt_eval_cached_count", "eval_count",
                                        "prompt_eval_duration", "eval_duration", "load_duration",
                                        "total_duration", "done_reason")}
        ph.extra = tok | {"thinking_chars": len(msg.get("thinking") or "")}
        phases.append(ph.as_dict())
        max_ctx = max(max_ctx, (tok["prompt_eval_count"] or 0) + (tok["eval_count"] or 0))
        content = msg.get("content") or ""
        structured = [(tc.get("function", {}).get("name"), _args(tc.get("function", {}).get("arguments")))
                      for tc in (msg.get("tool_calls") or [])]
        calls, source = structured, "structured"
        if not calls:
            calls, source = parse_text_calls(content), "text"
        asst = {"role": "assistant", "content": content}
        if msg.get("tool_calls"):
            asst["tool_calls"] = msg["tool_calls"]
        messages.append(asst)
        turns.append({"llm_call": n_llm, "restricted": restricted, "content": content, "thinking": msg.get("thinking") or "",
                      "tool_calls": [{"name": n, "args": a} for n, a in calls], "source": source,
                      "tokens": tok})
        if not calls:
            if box.submitted is None and n_nudge < max_nudges:
                n_nudge += 1
                messages.append(nudge_msg)
                turns.append({"nudge": nudge_msg["content"]})
                continue
            status = "no_submit"
            break
        if source == "structured":
            n_struct += len(calls)
        else:
            n_text += len(calls)
        for name, args in calls:
            if box.submitted is not None:
                break
            if restricted and str(name) != "submit_selection":
                # Forced final step (fix 24 Nov): a call to a tool that is no longer offered is
                # refused without running it. Before this fix such calls were executed, and
                # Qwen used its last turns for more evaluate_features swaps (3 runs, max_llm_calls).
                n_refused += 1
                res = {"error": f"{name} is not available now. Only submit_selection is available: "
                                f"call submit_selection with exactly {box.k} feature names."}
                messages.append({"role": "tool", "tool_name": str(name), "content": json.dumps(res)})
                turns[-1].setdefault("results", []).append(res | {"refused": True})
                continue
            (res, valid), ph = meter.measure("do", str(name), box.call, str(name), args)
            ph.extra = {"valid": valid, "source": source}
            phases.append(ph.as_dict())
            n_invalid += 0 if valid else 1
            messages.append({"role": "tool", "tool_name": str(name), "content": json.dumps(res)})
            turns[-1].setdefault("results", []).append(res)
        if box.submitted is not None:
            status = "forced_submit" if restricted else "submitted"
            break
        left = max_llm_calls - n_llm
        if budget_msg and budget_warning_at and left == budget_warning_at and not n_budget:
            n_budget += 1
            bm = budget_msg(left)
            messages.append(bm)
            turns.append({"budget_warning": bm["content"]})
            restricted = bool(submit_only)
    if box.submitted is None and text_fallback and status != "error":
        last = next((m.get("content") or "" for m in reversed(messages) if m["role"] == "assistant"), "")
        feats = names_in_text(last, box.d.names, box.k)
        if feats:
            box.submitted, box.rationale = feats, "[parsed from final message text]"
            status = "text_submit"
    return {"status": status, "error": err, "phases": phases, "turns": turns, "messages": messages,
            "n_llm_calls": n_llm, "n_nudges": n_nudge, "n_structured_calls": n_struct,
            "n_text_calls": n_text, "n_invalid_calls": n_invalid, "n_budget_warnings": n_budget, "n_refused_calls": n_refused,
            "n_repaired_args": box.n_repaired, "max_ctx_tokens": max_ctx,
            "ctx_near_limit": max_ctx > 0.9 * num_ctx, "run_wall_s": time.perf_counter() - t_run}

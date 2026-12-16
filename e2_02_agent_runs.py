"""Experiment 2, step 2: agent runs with energy split into thinking (LLM calls) and doing (tools).

One model block at a time: unload everything -> metered load -> idle with the model loaded ->
runs in a fixed shuffled order (idle re-measured every energy.idle_every_s) -> unload.
Resumable: runs already in results\\exp2\\<arm>[_tag].jsonl are skipped (errors are retried).

  python e2_02_agent_runs.py --tag pilot --runs 2                 # pilot: 2 x 2 x 3 x 2 = 24 runs
  python e2_02_agent_runs.py --models qwen                        # main arm, Qwen only (120 runs)
  python e2_02_agent_runs.py --arm greedy                         # reference arm (60 runs)
  python e2_02_agent_runs.py --plan                               # list the runs, run nothing

Outputs (results/exp2/): <arm>[_tag].jsonl (master) and .csv, transcripts/<arm>[_tag]/<run>.json,
replay_cache.json; MLflow experiment exp2_agent (or exp2_agent_<tag>): parent run per model
block, nested child run per agent run.
"""
from __future__ import annotations
import os as _os, pathlib as _pl
_os.chdir(_pl.Path(__file__).resolve().parent)  # all paths in configs and defaults are relative to the repo root

import argparse
import json
import platform
import sys
import time
from pathlib import Path

from exp2.setup import load_configs, pin_threads, request_options


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp2_agent.yaml")
    ap.add_argument("--arm", default="main", choices=["main", "greedy"])
    ap.add_argument("--models", nargs="*", help="keys under models: (default: all)")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--conditions", nargs="*")
    ap.add_argument("--runs", type=int, help="runs per model x condition x dataset (overrides the arm)")
    ap.add_argument("--tag", default="", help="e.g. pilot: separate files and MLflow experiment")
    ap.add_argument("--out", default="results/exp2")
    ap.add_argument("--plan", action="store_true", help="print the run list and exit")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--no-posthoc", action="store_true")
    ap.add_argument("--allow-mismatch", action="store_true", help="continue if Ollama version or digests differ")
    return ap.parse_args()


def job_list(cfg, arm, models, datasets, conditions, runs):
    a = cfg["arms"][arm]
    jobs = []
    for mk in models:
        n = runs if runs is not None else (a.get("runs_per_model") or {}).get(mk, a["runs"])
        for c in conditions:
            for ds in datasets:
                for r in range(n):
                    for para in a["paraphrases"]:
                        rid = f"{arm}|{mk}|{c}|{ds}|r{r:02d}|p{para}"
                        jobs.append({"run_id": rid, "model_key": mk, "condition": c, "dataset": ds,
                                     "run_idx": r, "paraphrase": para, "seed": cfg["base_seed"] + r})
    return jobs


def block_order(cfg, jobs, mk):
    """Fixed shuffled order per model block (independent of what is already done)."""
    import numpy as np

    mine = [j for j in jobs if j["model_key"] == mk]
    rng = np.random.default_rng([cfg["base_seed"], sum(map(ord, mk))])
    return [mine[i] for i in rng.permutation(len(mine))]


def summarise(job, res, box, idle, cfg, d, mo, opts, digest, meter, k):
    import numpy as np

    from exp2.evaluate import provenance

    ph = res["phases"]
    def tot(kind, key, tool=None):
        return float(sum(p[key] for p in ph if p["kind"] == kind and (tool is None or p["label"] == tool)))
    row = dict(job)
    row.update(model=cfg["models"][job["model_key"]]["name"], model_digest=digest, measure_order=",".join(mo),
               status=res["status"], error=res["error"], n_llm_calls=res["n_llm_calls"],
               n_nudges=res["n_nudges"], n_budget_warnings=res["n_budget_warnings"],
               n_refused_calls=res.get("n_refused_calls", 0),
               n_repaired_args=res["n_repaired_args"], n_structured_calls=res["n_structured_calls"],
               n_text_calls=res["n_text_calls"], n_invalid_calls=res["n_invalid_calls"],
               max_ctx_tokens=res["max_ctx_tokens"], ctx_near_limit=res["ctx_near_limit"],
               n_train=len(box.tr), n_test=len(box.te), p=len(d.names), agent_split=box.split_idx,
               primary_model=d.primary_model)
    seq = [e["tool"] + (f"({(e['info'] or {}).get('measure', '')}"
                        f"{'/' + str(e['info']['n_rows']) if e['info'] and 'n_rows' in e['info'] else ''})"
                        if e["tool"] == "rank_features" else "") for e in box.log]
    called = [e["info"]["measure"] for e in box.log if e["tool"] == "rank_features" and e["info"]]
    row.update(tool_sequence=" > ".join(seq), measures_called=",".join(called),
               first_measure=called[0] if called else "", n_rankings=len(called),
               distinct_measures=len(set(called)),
               used_random=any(e["tool"] == "random_features" and e["valid"] for e in box.log),
               n_evaluations=sum(e["tool"] == "evaluate_features" and e["valid"] for e in box.log),
               submitted=";".join(box.submitted or []), rationale=box.rationale)
    row.update(provenance(box.log, box.submitted, k))
    for kind in ("think", "do"):
        row[f"{kind}_s"] = tot(kind, "wall_s")
        row[f"{kind}_energy_j"] = tot(kind, "energy_j")
        row[f"{kind}_cpu_j"] = tot(kind, "cpu_j")
        row[f"{kind}_ram_j"] = tot(kind, "ram_j")
        row[f"{kind}_emissions_g"] = tot(kind, "emissions_g")
        row[f"{kind}_net_j"] = row[f"{kind}_energy_j"] - idle["idle_power_w"] * row[f"{kind}_s"]
        row[f"{kind}_cpu_net_j"] = row[f"{kind}_cpu_j"] - idle["idle_cpu_power_w"] * row[f"{kind}_s"]
    for tool in ("rank_features", "evaluate_features", "random_features", "submit_selection"):
        row[f"do_{tool}_s"] = tot("do", "wall_s", tool)
        row[f"do_{tool}_j"] = tot("do", "energy_j", tool)
    tn, dn = max(row["think_net_j"], 0.0), max(row["do_net_j"], 0.0)
    row["total_energy_j"] = row["think_energy_j"] + row["do_energy_j"]
    row["total_net_j"] = row["think_net_j"] + row["do_net_j"]
    row["think_share_gross"] = row["think_energy_j"] / row["total_energy_j"] if row["total_energy_j"] else np.nan
    row["think_share_net"] = tn / (tn + dn) if tn + dn > 0 else np.nan
    row["wall_s"] = res["run_wall_s"]
    row["unmetered_s"] = res["run_wall_s"] - row["think_s"] - row["do_s"]
    th = [p["extra"] for p in ph if p["kind"] == "think"]
    for key in ("prompt_eval_count", "prompt_eval_cached_count", "eval_count"):
        row[f"sum_{key}"] = int(sum((e.get(key) or 0) for e in th))
    row["thinking_chars"] = int(sum(e.get("thinking_chars", 0) for e in th))
    row["truncated_calls"] = int(sum(e.get("done_reason") == "length" for e in th))
    row.update(idle_power_w_used=idle["idle_power_w"], idle_cpu_power_w_used=idle["idle_cpu_power_w"],
               cpu_mode=meter.cpu_mode, options=json.dumps(opts, sort_keys=True))
    ev = [e for e in box.log if e["tool"] == "evaluate_features" and e["info"]]
    sub = set(box.submitted or [])
    row["holdout_score_submitted"] = next((e["info"]["score"] for e in reversed(ev)
                                           if set(e["info"]["features"]) == sub), np.nan)
    return row


def main():
    args = parse()
    cfg, cfg1 = load_configs(args.config)
    threads = pin_threads(cfg1)

    import numpy as np
    import pandas as pd

    from exp2.agent import run_agent
    from exp2.data_prep import prepare
    from exp2.evaluate import PostHoc
    from exp2.meter import PhaseMeter
    from exp2.ollama_client import Ollama, short_digest
    from exp2.prompts import budget_warning, build_messages, measure_order, nudge, session_tag
    from exp2.setup import warm_up
    from exp2.tools import ToolBox, build_scorers, tool_schemas

    models = args.models or list(cfg["models"])
    datasets = args.datasets or list(cfg["datasets"])
    conditions = args.conditions or list(cfg["conditions"])
    jobs = job_list(cfg, args.arm, models, datasets, conditions, args.runs)
    stem = args.arm + (f"_{args.tag}" if args.tag else "")
    out = Path(args.out); (out / "transcripts" / stem).mkdir(parents=True, exist_ok=True)
    jsonl, csv = out / f"{stem}.jsonl", out / f"{stem}.csv"
    done = set()
    if jsonl.is_file():
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("status") != "error":
                    done.add(r["run_id"])
    todo = [j for j in jobs if j["run_id"] not in done]
    print(f"{stem}: {len(jobs)} runs planned, {len(done & {j['run_id'] for j in jobs})} done, {len(todo)} to do")
    if args.plan:
        for mk in models:
            for j in block_order(cfg, jobs, mk):
                print(("  done " if j["run_id"] in done else "  todo ") + j["run_id"])
        return
    if not todo:
        return

    ag, k = cfg["agent"], cfg["agent"]["k"]
    client = Ollama(cfg["ollama"]["host"], cfg["ollama"]["request_timeout_s"])
    ver = client.version()
    problems = [] if ver == cfg["ollama"]["version"] else [f"Ollama {ver} != pinned {cfg['ollama']['version']}"]
    digests = {}
    for mk in models:
        dg = short_digest(client.digest(cfg["models"][mk]["name"]))
        digests[mk] = dg
        if dg != cfg["models"][mk]["digest"]:
            problems.append(f"{mk}: digest {dg or 'NOT FOUND'} != {cfg['models'][mk]['digest']}")
    if problems:
        print("  " + "\n  ".join(problems))
        if not args.allow_mismatch:
            sys.exit("stopping (use --allow-mismatch to override)")

    print(f"threads (BLAS/OpenMP) = {threads}; preparing data")
    data = {ds: prepare(cfg1, ds) for ds in datasets}
    scorers = {ds: build_scorers(cfg1, ag["measures"], data[ds].task) for ds in datasets}
    warm_up(data, scorers)
    posthoc = None if args.no_posthoc else PostHoc(cfg, cfg1, out)

    mlf = None
    if not args.no_mlflow:
        import mlflow as mlf
        mlf.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
        mlf.set_experiment(cfg["mlflow"]["experiment"] + (f"_{args.tag}" if args.tag else ""))

    cc = cfg1["codecarbon"]
    en = cfg["energy"]
    for mk in models:
        block = [j for j in block_order(cfg, jobs, mk) if j["run_id"] not in done]
        if not block:
            continue
        mname, think = cfg["models"][mk]["name"], cfg["models"][mk]["think"]
        print(f"\n=== {mk} ({mname}, {digests[mk]}): {len(block)} runs ===")
        meter = PhaseMeter(cc)
        load_opts = request_options(cfg, mk, args.arm, cfg["base_seed"])
        client.unload_all()
        time.sleep(3)
        load_info = {}
        if en.get("measure_load", True):
            _, ph = meter.measure("load", mname, client.load, mname, load_opts, cfg["ollama"]["keep_alive"])
            load_info = {"load_wall_s": ph.wall_s, "load_energy_j": ph.energy_j, "load_cpu_j": ph.cpu_j}
            print(f"  load {ph.wall_s:.1f} s  {ph.energy_j:.0f} J")
        else:
            client.load(mname, load_opts, cfg["ollama"]["keep_alive"])
        lm = client.loaded(mname) or {}
        ctx = lm.get("context_length")
        print(f"  loaded: context_length={ctx}  size={lm.get('size')}")
        if ctx is not None and int(ctx) != cfg["common_options"]["num_ctx"]:
            print(f"  WARNING: loaded context {ctx} != num_ctx {cfg['common_options']['num_ctx']}")
        idle_hist, idle_log = [], out / f"idle_{stem}.jsonl"

        def measure_idle():
            """Idle with the model loaded; re-measured (max 2x) if far above the block's median."""
            ratio = float(en.get("idle_guard_ratio", 0) or 0)
            for attempt in range(3):
                r = meter.idle(en["idle_seconds"])
                med = float(np.median([h["idle_power_w"] for h in idle_hist])) if idle_hist else None
                ok = not (ratio and med and r["idle_power_w"] > ratio * med)
                with open(idle_log, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"model": mk, "t": time.strftime("%Y-%m-%d %H:%M:%S"), "attempt": attempt,
                                        "accepted": ok or attempt == 2, "block_median_before": med, **r}) + "\n")
                if ok:
                    break
                print(f"  idle {r['idle_power_w']:.2f} W > {ratio} x median {med:.2f} W: re-measuring")
            idle_hist.append(r)
            return r

        idle = measure_idle()
        idle_t = time.time()
        print(f"  idle (model loaded) {idle['idle_power_w']:.2f} W, CPU {idle['idle_cpu_power_w']:.2f} W "
              f"(cpu mode: {idle['cpu_mode']})")
        parent = None
        if mlf:
            parent = mlf.start_run(run_name=f"exp2_{stem}_{mk}_{time.strftime('%Y%m%d_%H%M')}")
            mlf.log_artifact(args.config, "config")
            mlf.log_artifact(cfg["exp1_config"], "config")
            mlf.log_params({"arm": args.arm, "tag": args.tag, "model": mname, "model_digest": digests[mk],
                            "ollama_version": ver, "think": str(think), "threads_blas": threads,
                            "options": json.dumps(request_options(cfg, mk, args.arm, 0), sort_keys=True),
                            "cpu_mode": idle["cpu_mode"], "platform": platform.platform(),
                            "n_runs_block": len(block), "loaded_context_length": str(ctx)})
            mlf.log_metrics({**load_info, "idle_power_w": idle["idle_power_w"],
                             "idle_cpu_power_w": idle["idle_cpu_power_w"]}, step=0)
        t_block = time.time()
        try:
            for bi, job in enumerate(block, 1):
                if time.time() - idle_t >= en["idle_every_s"]:
                    idle = measure_idle(); idle_t = time.time()
                    print(f"  idle {idle['idle_power_w']:.2f} W")
                    if mlf:
                        mlf.log_metrics({"idle_power_w": idle["idle_power_w"],
                                         "idle_cpu_power_w": idle["idle_cpu_power_w"]}, step=len(idle_hist) - 1)
                ds, d = job["dataset"], data[job["dataset"]]
                mo = measure_order(cfg, job["run_idx"], ds)
                rng = np.random.default_rng([job["seed"], list(cfg["datasets"]).index(ds)])
                srng = np.random.default_rng([job["seed"], sum(map(ord, mk)), ord(job["condition"]),
                                              job["paraphrase"], time.time_ns() % 2**32])
                box = ToolBox(d, ag["agent_split"], scorers[ds], cfg1, k, ag["max_top_k"], rng,
                              repair=ag.get("repair_arguments", True))
                opts = request_options(cfg, mk, args.arm, job["seed"])
                msgs = build_messages(cfg, job["condition"], ds, job["paraphrase"], len(box.tr), len(box.te),
                                      len(d.names), d.task, d.primary_model, session_tag(srng))
                prompt0 = [dict(m) for m in msgs]
                tools = tool_schemas(mo, ag["measure_labels"], k, len(box.tr), ag["max_top_k"])
                res = run_agent(client, meter, mname, think, opts, msgs, tools, box, nudge(cfg),
                                ag["max_llm_calls"], ag["max_nudges"], cfg["ollama"]["keep_alive"],
                                cfg["common_options"]["num_ctx"],
                                budget_msg=lambda left: budget_warning(cfg, left),
                                budget_warning_at=ag.get("budget_warning_at", 0),
                                text_fallback=ag.get("text_submit_fallback", False))
                row = summarise(job, res, box, idle, cfg, d, mo, opts, digests[mk], meter, k)
                row.update(arm=args.arm, tag=args.tag, ollama_version=ver, block_index=bi,
                           finished_at=time.strftime("%Y-%m-%d %H:%M:%S"))
                if posthoc and box.submitted:
                    try:
                        if cfg["posthoc"].get("fixed_set", True):
                            row.update(posthoc.fixed_set(d, box.submitted))
                        if cfg["posthoc"].get("replay", True) and row["pipeline_measure"]:
                            row.update(posthoc.replay(d, row["pipeline_measure"], row["pipeline_n_rows"], scorers[ds]))
                    except Exception as e:
                        row["posthoc_error"] = f"{type(e).__name__}: {e}"
                tr_path = out / "transcripts" / stem / (job["run_id"].replace("|", "__") + ".json")
                tr_path.write_text(json.dumps({"row": row, "prompt": prompt0, "tools": tools,
                                               "turns": res["turns"], "phases": res["phases"],
                                               "tool_log": box.log, "messages": res["messages"]},
                                              indent=1, default=str), encoding="utf-8")
                with open(jsonl, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, default=str) + "\n")
                rows = [json.loads(l) for l in jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
                pd.DataFrame(rows).to_csv(csv, index=False)
                if mlf:
                    with mlf.start_run(run_name=job["run_id"], nested=True):
                        mlf.log_params({k_: str(row[k_])[:500] for k_ in
                                        ("run_id", "model", "condition", "dataset", "run_idx", "paraphrase",
                                         "seed", "measure_order", "status", "provenance", "first_measure",
                                         "measures_called", "tool_sequence", "options")})
                        mlf.log_metrics({k_: float(v) for k_, v in row.items()
                                         if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool)
                                         and np.isfinite(v)})
                        mlf.log_artifact(str(tr_path), "transcript")
                el = time.time() - t_block
                eta = el / bi * (len(block) - bi)
                print(f"  [{bi}/{len(block)}] {job['run_id']:34s} {row['status']:13s} {row['provenance']:7s} "
                      f"calls {row['n_llm_calls']:2d}  think {row['think_s']:6.0f} s {row['think_energy_j']:7.0f} J  "
                      f"do {row['do_s']:6.1f} s {row['do_energy_j']:6.0f} J  share_net {row['think_share_net']:.2f}  "
                      f"ETA {eta / 60:.0f} min", flush=True)
        finally:
            if parent:
                mlf.end_run()
            meter.close()
            client.unload(mname)
    print(f"done: {csv}")


if __name__ == "__main__":
    main()

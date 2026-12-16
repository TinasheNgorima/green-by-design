# Experiment 2: LLM agent feature selection

Exp 2 runs in the same `exp1` environment as Exp 1 and needs no extra packages, only a local Ollama server with the two models.

Exp 2 calls the Exp 1 code directly, so the two experiments share their inputs and estimators:

| Exp 2 needs | Taken from |
|---|---|
| data, date order, max_n cap | `exp1.data.load_prepared` / `load_dates`, same steps as `e1_04.main()` |
| splits and model seeds | `e1_04_accuracy.make_splits`, seed `base_seed + 1000·i` |
| the four measures and their parameters | `exp1.measures.build_scorer` / `rank_features`, `measures:` in `exp1_energy.yaml` |
| evaluation models and metrics | `e1_04_accuracy.fit_score`, `accuracy.models` / `primary_model` |
| CodeCarbon settings | `exp1.energy._tracker` (same tracker settings as every Exp 1 cell) |
| BLAS/OpenMP threads | `runtime.threads` (1), set before numpy loads |

In a pre-run test, the replay of each full-n pipeline matched `e1_04`'s `accuracy_splits.csv` exactly (difference 0.0, both models, 6 pipelines, MI's random state included).

## Changes after the pilot (23 Nov 2026) — all apply equally to A and B and to both models

The 24-run pilot (`main_pilot`, kept in `results/archive/exp2_pilots/` as a record and NOT used in the analysis) showed:

| Problem | Evidence | Fix |
|---|---|---|
| Qwen ran out of calls | 6 of 12 Qwen runs hit the 12-call limit; the runs that submitted needed 10–11 calls. Condition A: Qwen ranks with all four measures, then hill-climbs by swapping single features through `evaluate_features` | `max_llm_calls` 12 → 20. The system prompt states the turn budget, and a one-time warning is sent when 3 turns remain ("Only 3 model turns remain. Call submit_selection…") |
| Context overflow | One Qwen run reached 8,192 tokens (four 50-feature lists); its 11th turn was cut off at 1,024 tokens, and after the reminder it wrote its choice in prose | `num_ctx` 8192 → 16384; `max_top_k` 50 → 20. If a run still ends without `submit_selection` but its last message names exactly 10 valid features, they are recorded with status `text_submit` (report with and without these runs) |
| Llama used wrong argument names | Llama B / superconductivity passed `X=[...]`, `y`, `test_size` to `evaluate_features` 8 times and to `submit_selection` once; the vague error didn't help | Errors now say which argument is expected. An unambiguous wrongly named list argument is mapped to `features` (unknown extras dropped) and counted in `n_repaired_args` |
| One idle reading of 39 W among 13–17 W | Gave negative net "doing" energy for one run | Idle guard: a reading above 1.5 × the block median is re-measured (up to 2×). Every reading is logged in `results/exp2/idle_<arm>[_tag].jsonl` |

**Pilot 2 (23 Nov, 12 runs, `main_pilot2`, record only).** Llama submitted 6/6: argument repair and clearer errors fixed its failure. Qwen submitted 2/6: in 4 runs it ignored the budget warning and kept hill-climbing until the 20-call limit. **Fix: forced final step.** After the warning, only `submit_selection` is offered for the remaining calls, as in agent frameworks' "force final answer" stopping. Such runs get status `forced_submit`. Report the voluntary submission rate as a behavioural outcome, and the choices of `forced_submit` runs with and without those runs. Energy and the measures each run invoked are fully observed whatever the status. Ollama auto-updated to 0.40.17 overnight, and that version is now pinned.

**Runs per cell (main arm): Qwen 10, Llama 20** (`arms.main.runs_per_model`). Reasons:
- Machine time. A Qwen run takes about 10–20 min against about 1½ min for Llama. At 20 per cell, Qwen alone would need about 34 h for the main arm, plus about 8 h for its greedy runs.
- Power. The outcome is the measure choice. With 10 vs 10 runs per dataset, Fisher's exact test detects a large A/B difference (e.g. 80 % vs 20 %) with about 80 % power, and pooled over the three datasets (30 vs 30) a moderate one. In the pilot the A/B contrast was large (Llama: A chose MI/MIC 6/6, B chose ξₙ 5/5).
- The 95 % Wilson interval for a proportion is about ±0.25 at n = 10 and ±0.17 at n = 30 (pooled).
- Run indices 0–9 are shared with Llama's first 10, so the two models stay paired on seed and measure order.
- The greedy arm is unchanged: 5 paraphrases × 1 run for both models.

Estimated machine time: Qwen main about 15–20 h; Qwen greedy about 8 h; Llama main about 3 h; Llama greedy about 1 h.

## Run order

From the repository root (PowerShell shown; the `Tee-Object` part only keeps a log):

```powershell
conda activate exp1
mkdir logs -Force
python e2_01_check_models.py *>&1 | Tee-Object logs\e2_01.log           # pre-flight, about 5-10 min
python e2_02_agent_runs.py --models qwen *>&1 | Tee-Object logs\e2_main_qwen.log     # 60 runs
python e2_02_agent_runs.py --models llama *>&1 | Tee-Object logs\e2_main_llama.log   # 120 runs
python e2_02_agent_runs.py --arm greedy *>&1 | Tee-Object logs\e2_greedy.log        # 60 runs
```

Before any metered run: Ollama running, Chrome closed, Windows Update paused, sleep off, CPU load about 0–3 %. Do not run Exp 1 and Exp 2 at the same time. Run `e1_04_accuracy.py` before the main arm, so that full-n replays are read from `results/exp1/accuracy_splits.csv` instead of being recomputed.

**Resuming:** rerun the same command. Finished runs are skipped and errors are retried. `--plan` lists the runs and their status without running anything.

### What e2_01 should print
- `OK Ollama version 0.40.16` and both digests OK
- `OK cpu mode windows_emi is a hardware counter`, and `busy power above idle`
- Qwen: `OK thinking chars 0`
- `OK loaded context 16384`, `runs on CPU`
- `OK tool call on agent turn 1`. For Llama, `call: text (parsed)` is acceptable. If Llama answers in prose on turn 1, e2_02 nudges once, so that FAIL alone does not block the pilot.

## Design
- **Task:** select 10 features and call `submit_selection`. **Tools:** `rank_features(measure, top_k, n_rows)`, `random_features(k)`, `evaluate_features(features)` (the agent's split, primary model) and `submit_selection(features, rationale)`. Tool descriptions are identical in A and B and say nothing about cost. Every tool result reports `elapsed_s` in both conditions.
- **Conditions:** A and B differ only in B's guidance block (`prompts.guidance_B`), which leaves out the "no n × n matrices" rule because no tool builds one. Condition C = Exp 1 numbers.
- **Agent split:** the last e1_04 split (`agent_split: -1`). For FRED-MD this is the longest expanding window.
- **Measure order** in the enum and description is shuffled per (run index, dataset). It is the same for A and B and for both models. The ToolBox random generator is seeded the same way, so A/B and Qwen/Llama runs are paired.
- **Cold prefix:** each run's system prompt starts with a random `Session …` line, so no run reuses another run's KV cache. Within a run, Ollama's normal prefix caching applies (`sum_prompt_eval_cached_count`).
- **Limits per run:** 20 LLM calls (stated in the prompt), a budget warning at 3 left, 1 nudge. Tool calls Llama writes as JSON text (also `<|python_tag|>`, `<tool_call>` and qwen3_coder XML) are parsed and counted in `n_text_calls`.
- **Decoding:** every option is sent on every request (table below), plus `seed = 20261122 + run index`. The greedy arm changes only temperature (0). It has one measure order (run index 0), so the paraphrase is the only thing that varies. Qwen gets `think: false`; Llama gets no `think` field.
- **Energy:** one CodeCarbon tracker per model block, with one CodeCarbon task per phase: `think` = each LLM call, `do` = each tool call, `idle` = 60 s with the model loaded (repeated every 600 s), `load` = once per block from unloaded. tracking_mode is machine, so the Ollama server is included. Net energy = phase energy − idle power × phase time; `think_share_net` = think_net / (think_net + do_net). Measures and model fitting get an unmetered warm-up first (numba JIT for dcor).
- **Post-hoc accuracy (not metered):**
  - `fixed_*`: the submitted set fitted on all 5 e1_04 splits with both models. This is mildly optimistic outside the agent split, because the agent selected on that split's training rows.
  - `replay_*`: when the submission equals the top 10 of one `rank_features` call, that pipeline is re-ranked per split exactly as in e1_04, so it equals condition C at full n. Subsampled pipelines are computed once and cached in `replay_cache.json`.
  - `provenance` = which tool output the submitted set came from: a measure name, `random`, or `custom` (with the best Jaccard match).

| Option | Qwen3.5 9B | Llama 3.1 8B |
|---|---|---|
| temperature / top_p / top_k | 0.7 / 0.8 / 20 | 0.6 / 0.9 / 50 |
| min_p | 0 | 0 |
| presence_penalty | 1.5 | 0 |
| repeat_penalty / frequency_penalty | 1.0 / 0 | 1.0 / 0 |
| num_ctx / num_predict / num_thread | 16384 / 1024 / 8 | 16384 / 1024 / 8 |
| source | Qwen3.5-9B model card, instruct (non-thinking) mode, general tasks | generation_config.json (temperature, top_p); top_k = Transformers default (no value given) |

## Outputs (`results/exp2/`)
- `<arm>[_tag].jsonl` (master, one line per run) and `.csv` (rewritten after each run). Key columns: `status`, `provenance`, `first_measure`, `measures_called`, `tool_sequence` (with rows used per ranking), `think_s/_energy_j/_net_j`, `do_*` (also per tool), `think_share_net`, token sums, `truncated_calls`, `ctx_near_limit`, `holdout_score_submitted`, `fixed_*`, `replay_*`, `idle_power_w_used`, `cpu_mode`, `options`.
- `transcripts/<arm>[_tag]/<run>.json`: prompt, tool schemas, every turn, phase energies and the tool log.
- `preflight.json`.
- MLflow: experiment `exp2_agent` (`exp2_agent_pilot` with `--tag pilot`), one parent run per model block and one nested child per agent run.

## Caveats (stated in the chapter's methods and limitations)
- **Short tool calls** (e.g. ξₙ on FRED-MD ≈ 0.02 s) are much shorter than CodeCarbon's 1 s sampling. The EMI counter is read at task start and stop, but those `do` values are coarse. Exp 1's per-ranking energy (condition C) is the precise figure for the computation; `think` phases last tens of seconds and are well resolved.
- Ollama's API does not echo back which sampling options its engine applied. The values are sent and logged; that they take effect is assumed.
- Llama's top_k = 50 is a library default, not a Meta recommendation.

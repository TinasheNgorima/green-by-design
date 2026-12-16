# Changelog

## 1.0.0 (2026-12)

First public release, accompanying the chapter as submitted.

- Experiments 1 and 2 as run for the chapter (November–December 2026), with all results, summaries,
  figures and the 240 agent transcripts.
- Made portable for release: all paths are relative to the repository root, the data are
  downloaded and checked by `tools/fetch_inputs.py` instead of being read from a local KsaaiP2
  folder, and `tools/check_portability.py` guards against data files and machine paths.
  No experiment logic was changed; the stored tables and summaries regenerate exactly.
- Development notes rewritten as `docs/experiment1.md` and `docs/experiment2.md`; pilots and the
  Experiment 1 dry run moved to `results/archive/`.

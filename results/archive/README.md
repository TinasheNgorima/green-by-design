# Archived runs (not used in the chapter's analysis)

| Folder | What it is |
|---|---|
| `exp1_dryrun_19Nov/` | Experiment 1 dry run on 19 Nov 2026, before the machine moved to Windows 11 26H2 and the final idle-power protocol. Kept to show the pipeline ran end to end. |
| `exp2_pilots/` | The three Experiment 2 pilots of 23 Nov 2026 (`main_pilot`, `main_pilot2`, `main_pilot3`), with their idle readings and transcripts. Their findings led to the final settings (call budget, context length, argument repair, idle guard, forced final step), described in `docs/experiment2.md`. |

`e2_03_summarise.py` drops any row tagged as a pilot, so these files cannot enter the analysis
even if they are moved back.

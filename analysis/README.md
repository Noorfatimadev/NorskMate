# analysis/ — results from 4 Oct 2026

| Folder | What |
| --- | --- |
| `data_inventory/` | HPLT 4.0 doc/token counts per file, edu-score threshold tables, scripts |
| `eval/` | NoCoLA lm-eval task, eval Slurm script, NoCoLA/NorEval results, checkpoint-conversion configs |
| `scaling/` | status + final validation loss of all scaling runs, TensorBoard extractor |
| `compute/` | measured TFLOP/s → C → N, D estimate; GPU-hours used |
| `WORKLOG.md` | chronological log: job ids, problems hit, what was not run |

Raw outputs (per-file stats JSON, lm-eval sample logs, converted HF checkpoints, Slurm logs) stay on Olivia in
`/cluster/projects/nn12345k/teams/tnn/analysis/`. Submitting from code-server: clear SLURM_* first,
`env $(env | grep -o '^SLURM_[A-Z_]*' | sed 's/^/-u /') sbatch ...`.

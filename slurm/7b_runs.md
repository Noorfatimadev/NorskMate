# 7B production runs: which script ran which part

All jobs were submitted from `~/Megatron-LM-core_v0.17.1` after clearing inherited `SLURM_*` variables.

| Iterations | Slurm job | Script | Submit command |
|---|---|---|---|
| 0 – 25,838 | – | – | – |
| 25,838 – 35,144 | 2637062 (26 Oct) | `train_7b.slurm` | `sbatch --nodes 4 --job-name tnn7b train_7b.slurm` |
| 35,144 – 49,278 | – | – | – |
| 49,278 – 52,937 | 2683812 (1 Nov) | `train_7b_pt15.slurm` | `sbatch --nodes 4 --time=11:00:00 --job-name tnn7b train_7b_pt15.slurm` |
| 52,937 – 58,937 (cooldown) | 2688956 (2 Nov) | `train_7b_cooldown.slurm` | `sbatch --nodes 4 --time=24:00:00 --job-name tnn7b-cd train_7b_cooldown.slurm` (via `analysis/production/cooldown_7b.sh`, which sets the `CD_*` variables) |
| → 70,506 (extended stable phase) | – | – | – |
| 70,506 – 76,506 (second cooldown) | 3198040 (27 Nov) | `train_7b_cooldown3.slurm` | `sbatch --nodes 4 --time=24:00:00 --job-name tnn7b-cd3 train_7b_cooldown3.slurm` with `CD_OUTPUT_DIR=<output dir>`, `CD_BLEND=analysis/production/cooldown_blend.txt`, `CD_TRAIN_TOKENS=$((76506*256*4096))`, `CD_FRACTION=6000/76506`, `CD_SAVE_INTERVAL=1000` (the iteration-70,506 checkpoint copied into `<output dir>/checkpoints` first) |

- `train_7b_pt15.slurm` = `train_7b.slurm` with one change: `--distributed-timeout-minutes 15` instead of 10
  (saving the ~100 GB checkpoint took longer than 10 minutes).
- `train_7b_cooldown.slurm` = `train_7b.slurm` where the data blend, output folder and cooldown length come from
  `CD_*` environment variables, the LR decays linearly to 0, and `--override-opt_param-scheduler` lets the schedule
  change on resume. Timeout 15 minutes. 6,000 iterations with 20% of the Norwegian tokens from the educational
  subset (blend from `analysis/production/mk_cooldown_blend.py`).
- `train_7b_cooldown3.slurm` = `train_7b_cooldown.slurm` with a 60-minute timeout and a load-hang guard: Megatron sometimes
  hung in an NCCL gather while loading the checkpoint, so if the load has not finished after 20 minutes (`LOAD_WAIT`)
  the training step is killed and restarted inside the same Slurm allocation (up to 5 attempts). Same data blend as the first cooldown.

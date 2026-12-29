#!/bin/bash
# Submit the remaining 7B pretraining (resumes from latest checkpoint) as one normal job.
# Clears ALL inherited SLURM_* variables first (an OnDemand terminal is itself a Slurm job).
set -e
for v in $(env | grep -o '^SLURM_[A-Z_0-9]*'); do unset $v; done
env | grep -c '^SLURM_' || true
cat /cluster/work/projects/nn12345k/noorfa/megaton_models/7b/checkpoints/latest_checkpointed_iteration.txt
grep -n 'distributed-timeout-minutes' ~/prod/train_7b_pt15.slurm
cd ~/Megatron-LM-core_v0.17.1 && mkdir -p logs
sbatch --nodes 4 --time=11:00:00 --job-name tnn7b ~/prod/train_7b_pt15.slurm

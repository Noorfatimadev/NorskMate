#!/bin/bash
#SBATCH --job-name=tnn-lmeval
#SBATCH --account=nn12345k
#SBATCH --partition=accel
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --gpus=1
#SBATCH --output=/cluster/projects/nn12345k/teams/tnn/analysis/logs/%x-%j.out
# Usage: sbatch eval_lmeval.slurm MODEL OUTDIR TASKS [BATCH]
# e.g.  sbatch eval_lmeval.slurm /cluster/projects/nn12345k/teams/tnn/HF_model $W/results/nocola nocola_zero 64
# From code-server, clear SLURM_* first:
#   env $(env | grep -o '^SLURM_[A-Z_]*' | sed 's/^/-u /') sbatch eval_lmeval.slurm ...
set -euo pipefail
export http_proxy=http://10.63.2.48:3128/
export https_proxy=http://10.63.2.48:3128/
W=/cluster/projects/nn12345k/teams/tnn/analysis
export HF_HOME=$W/hf_cache
CONTAINER=/cluster/projects/nn12345k/containers/pytorch2.13_vllm_py3.12_arm_nlpl.sif
MODEL=$1; OUT=$2; TASKS=$3; BATCH=${4:-64}
mkdir -p "$OUT"
echo "node=$(hostname) model=$MODEL tasks=$TASKS"
apptainer exec --nv -B /cluster/projects/,/cluster/work/projects/,/cluster/home/ $CONTAINER \
  lm_eval --model hf --model_args pretrained=$MODEL,dtype=bfloat16 \
  --include_path $W/tasks --tasks $TASKS --batch_size $BATCH \
  --log_samples --output_path $OUT

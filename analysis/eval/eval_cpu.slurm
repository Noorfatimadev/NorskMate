#!/bin/bash
#SBATCH --job-name=tnn-eval-cpu
#SBATCH --account=nn12345k
#SBATCH --partition=small
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=200G
#SBATCH --output=/cluster/home/noorfa/prod/gather/logs/%x-%j.out
# CPU version of teams/tnn/eval/eval_lmeval.slurm (same lm_eval call and task definitions, no GPU).
# Usage: sbatch eval_cpu.slurm MODEL OUTDIR TASKS [BATCH] [LIMIT]
set -euo pipefail
export http_proxy=http://10.63.2.48:3128/
export https_proxy=http://10.63.2.48:3128/
export HF_HOME=/cluster/work/projects/nn12345k/noorfa/hf_cache
export HF_TOKEN_PATH=$HOME/.cache/huggingface/token
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
W=/cluster/projects/nn12345k/teams/tnn/analysis
CONTAINER=/cluster/projects/nn12345k/containers/pytorch2.13_vllm_py3.12_amd_nlpl.sif
MODEL=$1; OUT=$2; TASKS=$3; BATCH=${4:-32}; LIMIT=${5:-}
mkdir -p "$OUT" "$HF_HOME"
EXTRA=""; [ -n "$LIMIT" ] && EXTRA="--limit $LIMIT"
echo "node=$(hostname) cpus=$SLURM_CPUS_PER_TASK model=$MODEL tasks=$TASKS batch=$BATCH limit=$LIMIT start=$(date)"
apptainer exec -B /cluster/projects/,/cluster/work/projects/,/cluster/home/ $CONTAINER \
  lm_eval --model hf --model_args pretrained=$MODEL,dtype=bfloat16 --device cpu \
  --include_path ${INC:-$W/tasks} ${NFS:+--num_fewshot $NFS} --tasks $TASKS --batch_size $BATCH \
  --log_samples --output_path $OUT $EXTRA
echo "end=$(date)"

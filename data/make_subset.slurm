#!/bin/bash
#SBATCH --job-name=tnn-train10B
#SBATCH --account=nn12345k
#SBATCH --partition=small
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --array=0-21
#SBATCH --output=logs/%x-%A_%a.out
# Draw the 10B-word training subset from the decontaminated D3 pool (one task per shard).
set -euo pipefail
POOL=${POOL:-/cluster/work/projects/nn12345k/noorfa/norskmate_corpus/v1}
OUT=${OUT:-/cluster/work/projects/nn12345k/noorfa/norskmate_corpus/v1_train10B}
read -r LANGC NAME RATE <<< "$(grep -v '^#' ${RATES:-data/train10B_rates.txt} | sed -n "$((SLURM_ARRAY_TASK_ID+1))p")"
python3 data/make_subset.py "$POOL" "$OUT" "$LANGC" "$NAME" "$RATE"

#!/bin/bash
#SBATCH --job-name=tnn-d3corpus
#SBATCH --account=nn12345k
#SBATCH --partition=small
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --array=0-21
#SBATCH --output=logs/%x-%A_%a.out
# One array task per input shard (see data/d3_files.txt). Uses host python3 + zstd.
# Submit from the repo root: sbatch data/build_corpus.slurm   (after build_bench_ngrams.slurm finished)
set -euo pipefail
OUT=${OUT:-/cluster/work/projects/nn12345k/noorfa/norskmate_corpus/v1}
LINE=$(grep -v '^#' data/d3_files.txt | sed -n "$((SLURM_ARRAY_TASK_ID+1))p")
read -r F LANGC RATE <<< "$LINE"
NAME=$(basename "$F" .jsonl.zst)
echo "$(hostname) $F -> $OUT/$LANGC/$NAME (sample_rate=$RATE)"
zstd -dc "$F" | SAMPLE_RATE=$RATE python3 data/build_corpus.py "$LANGC" "$NAME" "$OUT" "$OUT/bench_ngrams.npy" 30

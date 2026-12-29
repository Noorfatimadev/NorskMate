#!/bin/bash
#SBATCH --job-name=tnn-mtok-edu
#SBATCH --account=nn12345k
#SBATCH --partition=small
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --array=0-13
#SBATCH --output=logs/%x-%A_%a.out
# Megatron preprocessing of the educational Norwegian subset (bsc-edu >= 2.5 or propella high) for mixtures B1/B2.
# One task per Norwegian shard (data/d3_files.txt lines 1-14). Submit from the repo root.
set -euo pipefail
REPO=$PWD
POOL=${POOL:-/cluster/work/projects/nn12345k/noorfa/norskmate_corpus/v1}
TOKENIZER=${TOKENIZER:-/cluster/work/projects/nn12345k/<user>/tokenizers/nob_eng_bpe_32k}
OUT=${OUT:-/cluster/work/projects/nn12345k/noorfa/norskmate_corpus/v1_edu_megatron_32k}
MEGATRON=${MEGATRON:-$HOME/Megatron-LM-core_v0.17.1}
CONTAINER=/cluster/projects/nn12345k/containers/megatron17_pytorch2.11_py3.12_amd.sif
read -r F LANGC RATE <<< "$(grep -v '^#' $REPO/data/d3_files.txt | sed -n "$((SLURM_ARRAY_TASK_ID+1))p")"
NAME=$(basename "$F" .jsonl.zst)
mkdir -p $OUT/$LANGC
cd $MEGATRON
apptainer exec -B /cluster/projects/,/cluster/work/projects/,/cluster/home/ $CONTAINER python3 tools/preprocess_data.py \
    --input $POOL/$LANGC/$NAME.edu.jsonl.zst --output-prefix $OUT/$LANGC/$NAME.edu \
    --tokenizer-type HuggingFaceTokenizer --tokenizer-model $TOKENIZER --workers 30 --append-eod

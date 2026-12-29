#!/bin/bash
#SBATCH --job-name=tnn-mtokenize
#SBATCH --account=nn12345k
#SBATCH --partition=small
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --array=0-21
#SBATCH --output=logs/%x-%A_%a.out
# Megatron preprocessing (.bin/.idx) of the 10B-word training subset, one task per shard.
# Tokenizer: nob_eng_bpe_32k (same as the scaling runs); re-run with TOKENIZER=... if the team picks another one.
# Submit from the repo root.
set -euo pipefail
REPO=$PWD
SUB=${SUB:-/cluster/work/projects/nn12345k/noorfa/norskmate_corpus/v1_train10B}
TOKENIZER=${TOKENIZER:-/cluster/work/projects/nn12345k/<user>/tokenizers/nob_eng_bpe_32k}
OUT=${OUT:-/cluster/work/projects/nn12345k/noorfa/norskmate_corpus/v1_train10B_megatron_32k}
MEGATRON=${MEGATRON:-$HOME/Megatron-LM-core_v0.17.1}
CONTAINER=/cluster/projects/nn12345k/containers/megatron17_pytorch2.11_py3.12_amd.sif
read -r LANGC NAME RATE <<< "$(grep -v '^#' $REPO/${RATES:-data/train10B_rates.txt} | sed -n "$((SLURM_ARRAY_TASK_ID+1))p")"
mkdir -p $OUT/$LANGC
cd $MEGATRON
for PART in "$NAME" "$NAME.valid"; do   # training shard + its held-out validation documents
  apptainer exec -B /cluster/projects/,/cluster/work/projects/,/cluster/home/ $CONTAINER python3 tools/preprocess_data.py \
      --input $SUB/$LANGC/$PART.jsonl.zst \
      --output-prefix $OUT/$LANGC/$PART \
      --tokenizer-type HuggingFaceTokenizer \
      --tokenizer-model $TOKENIZER \
      --workers 30 \
      --append-eod
done
ls -la $OUT/$LANGC/ | grep "$NAME"

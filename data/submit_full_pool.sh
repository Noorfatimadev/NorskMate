#!/bin/bash
# Production data: split the full decontaminated pool (+ edu files) into train / 0.05% validation,
# then Megatron-tokenize it with the production tokenizer candidates (64k and 128k).
# Run from the repo root. Each step is a Slurm array over data/full_pool_rates.txt (36 lines).
set -euo pipefail
W=/cluster/work/projects/nn12345k/noorfa/norskmate_corpus
TOK=/cluster/projects/nn12345k/teams/tnn/tokenizers
N=$(grep -vc '^#' data/full_pool_rates.txt)
CLEAN=$(env | grep -o '^SLURM_[A-Z_]*' | sed 's/^/-u /' || true)
SPLIT=$(env $CLEAN RATES=data/full_pool_rates.txt POOL=$W/v1 OUT=$W/v1_full \
        sbatch --parsable --array=0-$((N-1)) --time=12:00:00 data/make_subset.slurm)
echo "split: $SPLIT"
for V in 64k 128k; do
  J=$(env $CLEAN RATES=data/full_pool_rates.txt SUB=$W/v1_full OUT=$W/v1_full_megatron_$V \
      TOKENIZER=$TOK/nob_nno_eng_bpe_${V}_10b \
      sbatch --parsable --array=0-$((N-1)) --dependency=aftercorr:$SPLIT --job-name=tnn-mtok-$V --time=24:00:00 \
      data/megatron_preprocess.slurm)
  echo "tokenize $V: $J"
done

#!/bin/bash
# Convert a 7B Megatron checkpoint to Hugging Face format and store it in the backed-up
# project area (/cluster/projects/nn12345k/teams/tnn/prod_noor/hf_models/NAME). 1 GPU, a few minutes.
# Usage: bash ~/prod/save_hf.sh CHECKPOINTS_DIR ITER NAME
set -e
CKD=$1; I7=$(printf %07d $((10#$2))); NAME=$3
OUT=/cluster/projects/nn12345k/teams/tnn/prod_noor/hf_models/$NAME
mkdir -p /cluster/projects/nn12345k/teams/tnn/prod_noor/hf_models
test -f $CKD/iter_$I7/.metadata
for v in $(env | grep -o '^SLURM_[A-Z_0-9]*'); do unset $v; done
cd /cluster/projects/nn12345k/teams/tnn/analysis/mbu
sbatch --parsable --time=01:00:00 --mem-per-cpu=24G --job-name hf-$NAME megatron-to-hf-olivia.slurm $CKD/iter_$I7 $OUT tnn-7b tnn-7b
echo "-> $OUT"

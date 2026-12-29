#!/bin/bash
#SBATCH --job-name=tnn-benchngrams
#SBATCH --account=nn12345k
#SBATCH --partition=small
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
# Build the benchmark n-gram set used for decontamination (all benchmark data cached by our lm-eval runs).
set -euo pipefail
SIF=/cluster/projects/nn12345k/containers/pytorch2.13_vllm_py3.12_amd_nlpl.sif
HUB=/cluster/projects/nn12345k/teams/tnn/analysis/hf_cache/hub
OUT=${OUT:-/cluster/work/projects/nn12345k/noorfa/norskmate_corpus/v1}
mkdir -p $OUT
apptainer exec -B /cluster/projects/,/cluster/work/projects/ $SIF python3 data/bench_ngrams.py $OUT/bench_ngrams.npy $HUB/datasets--*

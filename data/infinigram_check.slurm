#!/bin/bash
#SBATCH --job-name=tnn-infinigram
#SBATCH --account=nn12345k
#SBATCH --partition=small
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/%x-%j.out
# Check how many benchmark items occur in Common Crawl (infini-gram mini API, >=80% of 50-char windows).
set -euo pipefail
SIF=/cluster/projects/nn12345k/containers/pytorch2.13_vllm_py3.12_amd_nlpl.sif
HUB=/cluster/projects/nn12345k/teams/tnn/analysis/hf_cache/hub
mkdir -p results
apptainer exec -B /cluster/projects/ $SIF python3 data/infinigram_check.py results/infinigram_contamination.json ${K:-100} $HUB/datasets--*

#!/bin/bash
#SBATCH --job-name=tutor_eval
#SBATCH --account=nn12345k
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=tutor_eval_%j.out
# Usage: sbatch eval_tutor.slurm MODEL_DIR [OUT_PREFIX] [PAIRS_FILE]
set -euo pipefail
MODEL=${1:?model dir}
DIR=/cluster/projects/nn12345k/teams/tnn/tutor_benchmark
OUT=${2:-$DIR/results/$(basename "$MODEL")}
PAIRS=${3:-$DIR/tutor_pairs_nob.jsonl}
mkdir -p "$(dirname "$OUT")"
SIF=$(grep -o '/[^ "]*pytorch2.13_vllm_py3.12_arm_nlpl.sif' /cluster/projects/nn12345k/teams/tnn/NorskMate/analysis/eval/eval_lmeval.slurm | head -1)
apptainer exec --nv -B /cluster "$SIF" python3 "$DIR/eval_tutor.py" "$MODEL" "$PAIRS" "$OUT"

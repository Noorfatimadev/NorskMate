#!/bin/bash
#SBATCH --job-name=nm-select4
#SBATCH --account=nn12345k
#SBATCH --output=/cluster/projects/nn12345k/teams/tnn/prod_noor/nm_work/logs/%x-%j.out
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
# Pick the best v3 checkpoint on dev_v3.jsonl (1 GPU, ~0.3 GPU-hours).
set -euo pipefail
export HF_HUB_OFFLINE=1
umask 077
D=/cluster/projects/nn12345k/teams/tnn/prod_noor/nm_work
BASE=/cluster/projects/nn12345k/teams/tnn/prod_noor/hf_models/tnn-7b-final-58937
SIF=/cluster/projects/nn12345k/containers/pytorch2.13_vllm_py3.12_arm_nlpl.sif
apptainer exec --nv -B /cluster $SIF python3 -u $HOME/prod/nm_work/select_ckpt.py $BASE $D/runs/v4 $D/data/sft/dev_v3.jsonl
chmod -R go-rwx $D

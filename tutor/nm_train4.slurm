#!/bin/bash
#SBATCH --job-name=nm-train4
#SBATCH --account=nn12345k
#SBATCH --output=/cluster/projects/nn12345k/teams/tnn/prod_noor/nm_work/logs/%x-%j.out
#SBATCH --partition=small
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=128
#SBATCH --mem=256G
# Tutor fine-tune v4: same settings as v2 (LoRA r=64, lr 1e-4, 2 epochs, max length 768), CPU only.
# Also keeps the adapter at 50% and 75% of training for checkpoint selection on dev_v3.
set -euo pipefail
export HF_HUB_OFFLINE=1
umask 077
D=/cluster/projects/nn12345k/teams/tnn/prod_noor/nm_work
BASE=/cluster/projects/nn12345k/teams/tnn/prod_noor/hf_models/tnn-7b-final-58937
export NM_MAXLEN=768 OMP_NUM_THREADS=128 NM_KEEP_FRAC=0.5,0.75
SIF=/cluster/projects/nn12345k/containers/pytorch2.13_vllm_py3.12_amd_nlpl.sif
apptainer exec -B /cluster $SIF python3 -u $HOME/prod/nm_work/train_lora_cpu_v3.py $BASE $D/data/sft/train_v4.jsonl $D/runs/v4 0 2
chmod -R go-rwx $D

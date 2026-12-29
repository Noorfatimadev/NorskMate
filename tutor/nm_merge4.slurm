#!/bin/bash
#SBATCH --job-name=nm-merge4
#SBATCH --account=nn12345k
#SBATCH --output=/cluster/projects/nn12345k/teams/tnn/prod_noor/nm_work/logs/%x-%j.out
#SBATCH --partition=small
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
set -euo pipefail
export HF_HUB_OFFLINE=1
umask 077
D=/cluster/projects/nn12345k/teams/tnn/prod_noor/nm_work
BASE=/cluster/projects/nn12345k/teams/tnn/prod_noor/hf_models/tnn-7b-final-58937
SIF=/cluster/projects/nn12345k/containers/pytorch2.13_vllm_py3.12_amd_nlpl.sif
A=$(cat $D/runs/v4/best.txt); echo "merging $A"
apptainer exec -B /cluster $SIF python3 -u $HOME/prod/nm_work/merge_adapter.py $BASE $A $D/models/norskmate-tutor-v4
chmod -R go-rwx $D

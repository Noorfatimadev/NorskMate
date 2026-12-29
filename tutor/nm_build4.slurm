#!/bin/bash
#SBATCH --job-name=nm-build4
#SBATCH --account=nn12345k
#SBATCH --partition=small
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --output=/cluster/projects/nn12345k/teams/tnn/prod_noor/nm_work/logs/%x-%j.out
# v3 data build only (no training). CPU.
set -euo pipefail
D=/cluster/projects/nn12345k/teams/tnn/prod_noor/nm_work
SIF=/cluster/projects/nn12345k/containers/pytorch2.13_vllm_py3.12_amd_nlpl.sif
export NM_VERSION=v4
apptainer exec -B /cluster $SIF python3 -u $HOME/prod/nm_work/build_dataset_v4.py $D/data
chmod -R go-rwx $D

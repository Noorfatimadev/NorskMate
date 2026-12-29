#!/bin/bash
#SBATCH --job-name=wsm-merge
#SBATCH --account=nn12345k
#SBATCH --partition=small
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=4G
#SBATCH --output=/cluster/work/projects/nn12345k/<user>/wsm_kf/logs/%x-%j.out
set -euo pipefail
umask 002
$HOME/venvs/wsm/bin/python $HOME/NorskMate/analysis/production/wsm_kf/merge.py
cp /cluster/work/projects/nn12345k/<user>/wsm_kf/merged/lambda_stats.csv /cluster/projects/nn12345k/teams/tnn/eval/wsm_kf/


#!/bin/bash
#SBATCH --job-name=wsm-valloss
#SBATCH --account=nn12345k
#SBATCH --partition=small
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --mem-per-cpu=1G
#SBATCH --gpus=1
#SBATCH --output=/cluster/work/projects/nn12345k/<user>/wsm_kf/logs/%x-%j.out
# Validation loss on CPU for one shard of one model. 0 GPU h.
# Usage: sbatch valloss.slurm MODEL_DIR SHARD NSHARDS
set -euo pipefail
$HOME/venvs/wsm/bin/python $HOME/NorskMate/analysis/production/wsm_kf/valloss.py "$@"

#!/bin/bash
#SBATCH --job-name=nm-asktest
#SBATCH --account=nn12345k
#SBATCH --output=/cluster/projects/nn12345k/teams/tnn/prod_noor/nm_work/logs/%x-%j.out
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:30:00
# ASK-GEC official test split (4,754 sentences) for tutor v2, v3, v4. 1 GPU, expected ~10 min, hard limit 30 min.
set -euo pipefail
export HF_HUB_OFFLINE=1
umask 077
D=/cluster/projects/nn12345k/teams/tnn/prod_noor/nm_work
SIF=/cluster/projects/nn12345k/containers/pytorch2.13_vllm_py3.12_arm_nlpl.sif
X="apptainer exec --nv -B /cluster $SIF python3 -u"
for V in v2 v3 v4; do
  $X $HOME/prod/nm_work/ask_test_gen.py $V $D/models/norskmate-tutor-$V $D/eval/ask_test || echo "$V FAILED"
done
chmod -R go-rwx $D

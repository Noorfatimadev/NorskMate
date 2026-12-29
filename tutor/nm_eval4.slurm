#!/bin/bash
#SBATCH --job-name=nm-eval4
#SBATCH --account=nn12345k
#SBATCH --output=/cluster/projects/nn12345k/teams/tnn/prod_noor/nm_work/logs/%x-%j.out
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
# Same evaluation as v2 (1 GPU, ~0.2-0.3 GPU-hours) + tutor benchmark + re-scoring of v2 and v3 with the v3 answer rule.
set -euo pipefail
export HF_HUB_OFFLINE=1
umask 077
D=/cluster/projects/nn12345k/teams/tnn/prod_noor/nm_work
BASE=/cluster/projects/nn12345k/teams/tnn/prod_noor/hf_models/tnn-7b-final-58937
M=$D/models/norskmate-tutor-v4
SIF=/cluster/projects/nn12345k/containers/pytorch2.13_vllm_py3.12_arm_nlpl.sif
mkdir -p $D/eval/v4
apptainer exec --nv -B /cluster $SIF python3 -u $HOME/prod/nm_work/eval_norskmate.py $M $D/eval/v4
for S in nob nob_hard; do
  apptainer exec --nv -B /cluster $SIF python3 -u /cluster/projects/nn12345k/teams/tnn/tutor_benchmark/eval_tutor.py $M /cluster/projects/nn12345k/teams/tnn/tutor_benchmark/tutor_pairs_$S.jsonl $D/eval/v4/hf_tutor_$S
done
apptainer exec -B /cluster $SIF python3 -u $HOME/prod/nm_work/rescore.py $D/eval/v2 $D/eval/v3 $D/eval/v4
chmod -R go-rwx $D

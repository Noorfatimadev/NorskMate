#!/bin/bash
#SBATCH --job-name=nm-infer-ask
#SBATCH --account=nn12345k
#SBATCH --output=/cluster/projects/nn12345k/teams/tnn/prod_noor/nm_work/logs/%x-%j.out
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:20:00
# Inference/FP8 on real data (ASK-GEC test) for tutor v4: BF16, FP8, FP8 + FP8 KV cache; batch sweep + TTFT. 1 GPU, ~8 min, hard limit 20 min.
set -euo pipefail
export HF_HUB_OFFLINE=1
umask 077
D=/cluster/projects/nn12345k/teams/tnn/prod_noor/nm_work
V4=$D/models/norskmate-tutor-v4
SIF=/cluster/projects/nn12345k/containers/pytorch2.13_vllm_py3.12_arm_nlpl.sif
X="apptainer exec --nv -B /cluster $SIF python3 -u"
for M in bf16 fp8 fp8_kv8; do
  $X $HOME/prod/nm_work/infer_bench_ask.py v4_$M $V4 $M $D/eval/inference_ask || echo "v4_$M FAILED"
done
chmod -R go-rwx $D

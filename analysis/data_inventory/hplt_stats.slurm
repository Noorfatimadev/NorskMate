#!/bin/bash
#SBATCH --job-name=tnn-hpltstats
#SBATCH --account=nn12345k
#SBATCH --partition=small
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --output=/cluster/projects/nn12345k/teams/tnn/analysis/logs/%x-%A_%a.out
# Array job: one task per line of $W/stats/files.txt (16 files: 8 nob, 6 nno, 2 eng). ~5-10 min per task.
# Usage: TOK=<hf tokenizer dir> OUTSUB=<subdir> sbatch --export=ALL --array=0-15 hplt_stats.slurm
set -euo pipefail
W=/cluster/projects/nn12345k/teams/tnn/analysis
SIF=/cluster/projects/nn12345k/containers/pytorch2.13_vllm_py3.12_amd_nlpl.sif
F=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" $W/stats/files.txt)
L=$(basename $(dirname $F)); N=${L}__$(basename $F .jsonl.zst)
echo "$(hostname) $F -> $N"
export APPTAINERENV_TOK=${TOK:-/cluster/projects/nn12345k/teams/tnn/HF_model}; mkdir -p $W/${OUTSUB:-stats}; zstd -dc "$F" | apptainer exec -B /cluster/projects/,/cluster/work/projects/ $SIF python3 $W/hplt_stats.py $W/${OUTSUB:-stats}/$N.json $N 31

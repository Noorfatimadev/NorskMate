#!/bin/bash
# Convert a 7B production checkpoint to HF, then run the NorEval set and both tutor benchmark sets.
# Usage: bash ~/prod/eval7b.sh CHECKPOINTS_DIR ITER [AFTER_JOBID]
set -eu
for v in $(env | grep -o '^SLURM_[^=]*'); do unset $v; done
CKD=$1; ITER=$(printf %07d $((10#$2))); DEP=${3:+--dependency=afterok:$3}
W=/cluster/work/projects/nn12345k/noorfa
HF=$W/hf_ckpts/tnn-7b-it$ITER
OUT=$W/prod/eval/7b-it$ITER
EV=/cluster/projects/nn12345k/teams/tnn/NorskMate/analysis/eval/eval_lmeval.slurm
TB=/cluster/projects/nn12345k/teams/tnn/tutor_benchmark
TASKS=nocola_zero,ncb,norbelebele_p0,norcommonsenseqa_nob_p0,norcommonsenseqa_nno_p0,noropenbookqa_nob_p0,nrk_quiz_qa_nob_p0
mkdir -p $OUT
cd /cluster/projects/nn12345k/teams/tnn/analysis/mbu
CJ=$(sbatch --parsable $DEP --time=01:00:00 --mem-per-cpu=24G megatron-to-hf-olivia.slurm $CKD/iter_$ITER $HF tnn-7b tnn-7b)
EJ=$(sbatch --parsable --dependency=afterok:$CJ --time=03:00:00 $EV $HF $OUT $TASKS 16)
cd $TB
T1=$(sbatch --parsable --dependency=afterok:$CJ eval_tutor.slurm $HF results/7b_it$ITER)
T2=$(sbatch --parsable --dependency=afterok:$CJ eval_tutor.slurm $HF results/7b_it${ITER}_hard tutor_pairs_nob_hard.jsonl)
echo "convert $CJ, noreval $EJ, tutor $T1 $T2"
echo "HF model: $HF  results: $OUT and $TB/results/"

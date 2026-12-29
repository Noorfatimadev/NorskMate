
#!/bin/bash
# Stage C: validation loss (1 job) + NorEval and both tutor sets for the 8 models.
# Usage: bash stage_c.sh
set -eu
export WSM=$(dirname $(readlink -f $0))
for v in $(env | grep -o '^SLURM_[A-Z_0-9]*'); do unset $v; done
W=/cluster/work/projects/nn12345k/<user>/wsm_kf
R=/cluster/projects/nn12345k/teams/tnn/eval/wsm_kf
EV=/cluster/projects/nn12345k/teams/tnn/NorskMate/analysis/eval/eval_lmeval.slurm
TB=/cluster/projects/nn12345k/teams/tnn/tutor_benchmark
TASKS=nocola_zero,ncb,norbelebele_p0,norcommonsenseqa_nob_p0,norcommonsenseqa_nno_p0,noropenbookqa_nob_p0,nrk_quiz_qa_nob_p0
MODELS="$W/hf/it52937 $W/hf/it58937 $W/merged/kalman $W/merged/global $W/merged/mean $W/merged/ema0.01 $W/merged/ema0.1 $W/merged/ema1"
for m in $MODELS; do [ -f $m/config.json ] || { echo "missing $m"; exit 1; }; done
echo "valloss $(sbatch --parsable $WSM/valloss.slurm $MODELS)"
for m in $MODELS; do
  n=$(basename $m)
  e=$(sbatch --parsable --time=01:00:00 $EV $m $R/noreval/$n $TASKS 16)
  cd $TB
  t1=$(sbatch --parsable eval_tutor.slurm $m results/wsm_kf_$n)
  t2=$(sbatch --parsable eval_tutor.slurm $m results/wsm_kf_${n}_hard tutor_pairs_nob_hard.jsonl)
  cd - >/dev/null
  echo "$n: noreval $e, tutor $t1 $t2"
done

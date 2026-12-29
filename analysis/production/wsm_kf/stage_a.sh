
#!/bin/bash
# Stage A: validation token set + HF conversion of the 17 window checkpoints and 58,937 (18 chained 1-GPU jobs, ~4 min each). 
# Usage: bash stage_a.sh
set -eu
umask 002
for v in $(env | grep -o '^SLURM_[A-Z_0-9]*'); do unset $v; done
W=/cluster/work/projects/nn12345k/<user>/wsm_kf
R=/cluster/projects/nn12345k/teams/tnn/eval/wsm_kf
C=/cluster/projects/nn12345k/containers/pytorch2.13_vllm_py3.12_arm_nlpl.sif
L=/cluster/work/projects/nn12345k/<user>/megaton_models/7b/checkpoints
N=/cluster/work/projects/nn12345k/noorfa/megaton_models/7b/checkpoints
CD=/cluster/work/projects/nn12345k/noorfa/megaton_models/7b_cooldown/checkpoints
mkdir -p $W/hf $W/logs $R
LIST="$(for i in 46986 47368 47750 48132 48514 48896; do echo $L $i; done)
$(for i in 49278 49660 50042 50424 50806 51188 51570 51952 52334 52716 52937; do echo $N $i; done)
$CD 58937"

# check that every checkpoint file can be read
bad=0
while read d i; do
  c=$d/iter_$(printf %07d $i)
  if [ ! -r $c/.metadata ] || [ -n "$(find $c ! -readable -print -quit)" ]; then echo "NOT READABLE: $c"; bad=1; fi
done <<< "$LIST"
[ $bad = 0 ] || exit 1

# validation token set
D=$(dirname $(readlink -f $0))
if [ -f $R/valset.npz ]; then echo "valset exists"; else
  echo "valset -> job $(sbatch --parsable --account=nn12345k --partition=accel --gpus=1 --cpus-per-task=4 \
    --mem-per-cpu=8G --time=00:15:00 --job-name wsm-valset --output=$W/logs/%x-%j.out \
    --wrap "apptainer exec -B /cluster/projects/,/cluster/work/projects/,/cluster/home/ $C python3 $D/make_valset.py")"
fi

# conversions, one after another
cd /cluster/projects/nn12345k/teams/tnn/analysis/mbu
PREV=
while read d i; do
  if [ -f $W/hf/it$i/model.safetensors ]; then echo "it$i already converted"; continue; fi
  PREV=$(sbatch --parsable --time=00:30:00 --mem-per-cpu=24G \
    --job-name hf-wsm --output=$W/logs/hf-it$i-%j.out --error=$W/logs/hf-it$i-%j.err \
    megatron-to-hf-olivia.slurm $d/iter_$(printf %07d $i) $W/hf/it$i tnn-7b tnn-7b)
  echo "it$i -> job $PREV"
done <<< "$LIST"

#!/bin/bash
# Cooldown of the 7B production model: continue from the end of pretraining and decay the LR
# linearly to 0 over DECAY_ITERS iterations (WSD), on the cooldown data mix.
# Uses ~/prod/train_7b_cooldown.slurm (= team train_7b.slurm with minimal cooldown changes).
# Usage: bash ~/prod/cooldown_7b.sh SRC_CHECKPOINTS_DIR START_ITER [DECAY_ITERS] [test]
#   test = separate folder, stop after 20 iterations (devel queue), to check that everything works.
# Env: EDU_FRAC, NNO_MULT (see mk_cooldown_blend.py), NODES (default 4)
set -eu
SRC=$1; START=$2; N=${3:-6000}; MODE=${4:-run}
I7=$(printf %07d $START)
W=/cluster/work/projects/nn12345k/noorfa/megaton_models
OUT=$W/7b_cooldown; [ "$MODE" = test ] && OUT=$W/7b_cooldown_test
CK=$OUT/checkpoints
mkdir -p $CK && lfs setstripe -c 8 $CK 2>/dev/null || true
if [ ! -f $CK/iter_$I7/.metadata ]; then echo "copying iter_$I7 ..."; cp -a $SRC/iter_$I7 $CK/; fi
[ -f $CK/latest_checkpointed_iteration.txt ] || echo $START > $CK/latest_checkpointed_iteration.txt
echo "files: src $(ls -A $SRC/iter_$I7 | wc -l) dst $(ls -A $CK/iter_$I7 | wc -l)"
python3 ~/prod/mk_cooldown_blend.py > ~/prod/cooldown_blend.txt
python3 ~/prod/mk_cd_slurm.py
for v in $(env | grep -o '^SLURM_[A-Z_0-9]*'); do unset $v; done
END=$((START + N))
export CD_OUTPUT_DIR=$OUT CD_BLEND=$HOME/prod/cooldown_blend.txt CD_TRAIN_TOKENS=$((END * 256 * 4096)) CD_FRACTION="$N/$END"
cd ~/Megatron-LM-core_v0.17.1 && mkdir -p logs
if [ "$MODE" = test ]; then
  export CD_EXIT_ITER=$((START + 20)) CD_SAVE_INTERVAL=100000
  sbatch --nodes ${NODES:-4} --qos=devel --time=00:30:00 --job-name tnn7b-cdtest ~/prod/train_7b_cooldown.slurm
else
  echo "cooldown: iterations $START -> $END (LR linear to 0 over $N), output $OUT"
  sbatch --nodes ${NODES:-4} --time=24:00:00 --job-name tnn7b-cd ~/prod/train_7b_cooldown.slurm
fi

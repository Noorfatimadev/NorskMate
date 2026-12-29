#!/bin/bash
# Finish the 7B pretraining: copy the latest good checkpoint (incl. hidden .metadata) from SRC
# into my folder and continue with the team train_7b.slurm (60-min NCCL timeout instead of 10).
# Training stops by itself at iteration 52937 (train_iters) with a final save.
# Usage: bash ~/prod/finish_7b.sh SRC_CHECKPOINTS_DIR ITER
set -e
SRC=$1; IT=$2; I7=$(printf %07d $IT)
DST=/cluster/work/projects/nn12345k/noorfa/megaton_models/7b/checkpoints
mkdir -p $DST
if [ ! -f $DST/iter_$I7/.metadata ]; then echo "copying iter_$I7 ..."; time cp -a $SRC/iter_$I7 $DST/; fi
echo "files: src $(ls -A $SRC/iter_$I7 | wc -l) dst $(ls -A $DST/iter_$I7 | wc -l)"
echo "bytes: src $(du -sb $SRC/iter_$I7 | cut -f1) dst $(du -sb $DST/iter_$I7 | cut -f1)"
echo $IT > $DST/latest_checkpointed_iteration.txt
sed 's/--distributed-timeout-minutes 10/--distributed-timeout-minutes 60/' /cluster/projects/nn12345k/teams/tnn/train_7b.slurm > ~/prod/train_7b_pt.slurm
grep -c 'distributed-timeout-minutes 60' ~/prod/train_7b_pt.slurm
for v in $(env | grep -o '^SLURM_[A-Z_0-9]*'); do unset $v; done
cd ~/Megatron-LM-core_v0.17.1 && mkdir -p logs
sbatch --nodes 4 --time=12:00:00 --job-name tnn7b ~/prod/train_7b_pt.slurm

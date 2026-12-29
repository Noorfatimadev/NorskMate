# 7B production run

Notes and scripts for the 7B model (pretraining + cooldown).

## Setup

- 40 layers, hidden 4096, FFN 10240, 32 heads, 8 KV groups, seq len 4096, tied embeddings, RoPE base 100k
- 96k tokenizer, D3 data, 55/45 Norwegian/English blend
- global batch 256 x 4096 tokens, LR 1e-3, WSD schedule, TP=2, 4 nodes (16 GPUs)
- trained with `teams/tnn/train_7b.slurm` (based on the course template), ~350 TFLOP/s per GPU

## Pretraining

52,937 iterations (~55.5B tokens), finished 1 Nov. The run was done in several stints that each resumed from the latest checkpoint.

Some jobs failed along the way:
- checkpoint saves failed while /cluster/work was close to full
- twice a job hung while loading a checkpoint (NCCL timeout)

Since then we use a 15 min NCCL timeout (so a hang is caught quickly instead of after 60 min) and only keep the latest checkpoints.

## Cooldown

Ran 2 Nov (06:32–21:09) from iteration 52,937 to 58,937:
- 6,000 iterations (~6.3B tokens), LR linear down to 0
- same blend, except that 20% of the Norwegian share comes from the edu subset (setup B2 from the M4 ablations)
- ~230 GPU hours (the D2 roadmap budgeted 200 for annealing)
- training loss went from ~2.55–2.6 to 2.35 at the end (not fully comparable since the data mix changed; the real comparison is NorEval on 52,937 vs 58,937)

## Saved models

HF format in `/cluster/projects/nn12345k/teams/tnn/prod_noor/hf_models/`:
- `tnn-7b-pretrain-52937`: end of pretraining (before cooldown)
- `tnn-7b-final-58937`: after cooldown (final model)

The full Megatron checkpoints are only in /cluster/work, since the project area is almost full.

## Scripts

- `finish_7b.sh`: copy a checkpoint (incl. `.metadata`) and continue pretraining
- `submit_pt.sh`: submit the pretraining job from an OnDemand terminal (clears inherited SLURM_* variables first)
- `cooldown_7b.sh`: start the cooldown (or a short test with `test`)
- `mk_cd_slurm.py`: makes the cooldown slurm script from `train_7b.slurm` (blend, LR decay, timeout)
- `mk_cooldown_blend.py`, `cooldown_blend.txt`: cooldown data mix
- `save_hf.sh`: convert a checkpoint to HF format into the project area
- `mkconf7b.py`, `eval7b.sh`: conversion config for the 7B model and evaluation (NorEval + tutor benchmark)

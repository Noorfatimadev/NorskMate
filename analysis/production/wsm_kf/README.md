# Description of KF experiment with WSM

The following Pipeline was build:
## Stage a (stage_a.sh):
+ In stage a we first check if every required file is readable to avoid crashes later in the process
+ We then build the validation tokenset with the same split we used in the train_7b.slurm script
+ we then do HF conversions of all 17 checkpoints using megatron-to-hf-olivia.slurm
+ We then call make_vallset.py which reads the files and data split from train_7b.slurm to replicate the validation set

## stage b 
+ first we need to run merge.py. This script implements the KF here we turn the gains into weights fir c_k. Befor we do that however we do a sanity check of my math by testing if lambda=0 returns a plain mean and a very large lambda returnsn the last checkpoints. we also test if the weights always sum to 1 
+ in pass 1 we load each of the 17 versions of each tensor, and compute the autocovariance between the checkpoints. That gives rho1, rho2, rho3 and lambda = −1/rho1 − 2 (clamped), plus lambda from each half of the window separately. A pooled lambda for the whole network comes from the summed statistics of all tensors. Results are written to lambda_stats.csv, and the log shows the median lambda per tensor type.
+ in pass 2 we merge 6 models: 
| model |lambda|
| kalman | lambda_t for each tensor |
| global | the pooled lambda |
| mean | 0 |
| ema0.01, ema0.1, ema1	| fixed value |

The models are saved in sharded HF format, with config and tokenizer copied from 52,937.


## stage c 
validation

stage_c.sh runs 
+ a validation run (valloss.slurm) over all 8 models (52,937; 58,937; and the 6 newly created ones)
+ for each model, NorEval (eval_lmeval.slurm, the same tasks as eval7b.sh) and both tutor sets (eva l_tutor.slurm).

valloss.slurm: 1 GPU, runs valloss.py in the container.

valloss.py:

+ Loads each model in bf16 and computes the cross-entropy loss for every sequence in valset.npz. The per-sequence losses are saved as <model>.npy, so models can be compared sequence by sequence later.
+ Then prints a table for all saved models: loss per language, the blend-weighted total, and the difference to kalman with its standard error. The comparison is paired, since every model sees the same sequences.

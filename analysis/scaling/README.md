# Scaling runs (as of 4 Oct 2026)

Runs by user in `/cluster/work/projects/nn12345k/<user>/scaling/`, script `slurm/train_llm_scaling.slurm`
(Qwen3-style, WSD with 20 % linear decay, GBS 128 × 4,096 = 0.52M tokens/iter, tokenizer `nob_eng_bpe_32k`, 4×H200).

`scaling_runs.csv` = last iteration, tokens, whether the LR decayed, final validation loss ("lm loss validation" in TensorBoard),
peak TFLOP/s/GPU from `progress.txt`. `tb_extract.py` dumps all loss/LR/throughput scalars to JSON (run inside the nlpl container).

Only decayed runs are comparable: r = 10 (100M–800M) and r = 20 (100M, 200M).
400m_20d and 100m_40d need a decay branch; 200m_40d stopped at 11,445 of ~15,259 iterations.
`800m_bu` is a backup copy of the 800M run's first job.

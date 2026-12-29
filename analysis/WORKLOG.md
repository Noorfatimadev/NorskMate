# NorskMate — work log (4–5 Oct 2026, prep for advisor consultation)

Working dir on Olivia: `/cluster/projects/nn12345k/teams/tnn/analysis/` (`$W`)

## 1. GitHub issues (from norskmate_todos.md)
Created on github.uio.no/noorfa/NorskMate: #2 Meeting prep, #3 Part A data, #4 Part B training, #5 Part C eval, #6 Support, #7 Report. (#1 pre-existing: scaling-law graphs.) Owners still `@owner`.

## 2. HPLT 4.0 inventory
- `hplt/four/clean/` has only bel_Cyrl, deu_Latn, nno_Latn, nob_Latn. **No eng_Latn** (full pre-release pending S3 access).
- English used by scaling runs: `/cluster/work/projects/nn12345k/<user>/data/eng_Latn/` (only WDS-10 files `10_1.ab`, `10_1.ia`, 6.1 GB).
- `counts.json` (Gemma-3 tokenizer): nob 37,000,822 docs / 39.69B tok / 82.8 GB; nno 1,478,988 docs / 1.37B tok / 2.8 GB.
- Per-doc fields: text/md/xml, bsc-edu, finepdfs-edu (floats), propella-4b (dict incl. educational_value, content_quality), jql (gemma/llama/mistral-sf), web-register, cluster_size, doc_scores, ids. **No VSC-edu field.**
- Script `hplt_stats.py` + `hplt_stats.slurm` (array, 1 task per file): docs, tokens, chars, sum(cluster_size), score histograms (doc- and token-weighted), samples per score bucket.
  - Job 2434092 → `stats/` (tokenizer = teams/tnn/HF_model = bokmaal-0.6B 32k)
  - Job 2434146 → `stats_nobeng32k/` (tokenizer = user/tokenizers/nob_eng_bpe_32k, the one used by scaling runs)

## 3. Evaluation
- lm-eval 0.4.12 (container pytorch2.13_vllm_py3.12_arm_nlpl.sif) has NorEval tasks but **no NoCoLA task** → custom task `tasks/nocola/nocola.yaml` (ltg/nocola, 99,116 pairs, zero-shot, compares log-prob of correct vs incorrect sentence).
- Script `eval_lmeval.slurm MODEL OUT TASKS [BATCH]`.
- HF_model = 0.6B Qwen3, 382 iters × 128 × 4096 ≈ 0.2B tokens (smoke run, job 2311965, final loss ≈ 4.77).
  - Job 2434089 NoCoLA-zero acc = **0.7369 ± 0.0014**
  - Breakdown by error type (n, acc): inflection 20731 0.780 · word choice 15801 0.700 · punctuation 15498 0.651 · missing 12996 **0.373** · spelling 12604 0.954 · superfluous 10156 0.974 · order 5936 0.755 · compounding 2758 0.805 · case 2022 0.835 · derivation 547 0.905. ⇒ strong length bias (sum log-prob prefers shorter sentence).
  - Job 2434090 NorEval (0-shot, p0): ncb 0.652 · norbelebele 0.273 · norcommonsenseqa nob 0.184 (norm 0.243) / nno 0.200 · noropenbookqa nob 0.182 (norm 0.294) · nrk_quiz_qa nob 0.270 (norm 0.294). Mostly ≈ chance.

## 4. Scaling runs (/cluster/work/projects/nn12345k/<user>/scaling)
GBS 128 × seq 4096 = 524k tok/iter. Tokenizer nob_eng_bpe_32k. Script slurm/train_llm_scaling.slurm (WSD, qk-layernorm; script passes --untie-embeddings-and-output-weights but checkpoints are tied, FSDP2, 4×H200).
Status: see scaling/scaling_runs.csv. Tensorboard extract: `tb_extract.py` → `$W/stats/scaling_tb.json`; Megatron `checkpoints/progress.txt` gives TFLOP/s/GPU.
- r=10 decayed: 100M 3.323 · 200M 2.977 · 400M 2.692 · 800M 2.459. r=20 decayed: 100M 3.119 · 200M 2.803.
- 400m_20d and 100m_40d never decayed (LR still 1e-3); 200m_40d stopped at 11,445 of ~15,259 iters.
- GPU-h (sacct -u <user> since 25 Sep): train-scaling 132 h (33 jobs), eval-scaling 6 h.

## 5. Checkpoint conversion (Megatron → HF)
Copied course Megatron-Bridge-utils to `$W/mbu`, added `make_tnn_configs.py` → configs/templates/tokenizers `tnn-{100m,200m,400m,800m}` (nob_eng_bpe_32k).
- Issue 1: passing `checkpoints/` instead of `checkpoints/iter_XXXXXXX` → "model type None not supported" (run_config.yaml must sit in the iter dir).
- Issue 2: untied config → KeyError 'output_layer.weight'. Checkpoint keys (torch DCP metadata) have no output layer → embeddings are tied; switched configs to tied.
- Converted (jobs 2434191/2434192/2434205/2434206, ~1 min each): `$W/hf_ckpts/{100m,200m,400m,800m}-r10`.
- NoCoLA on 100m-r10 (job 2434207, 3 min): **0.8601 ± 0.0011** (see eval/nocola_by_error.csv).
- Not run (stopped on request, to save compute for group mates): NoCoLA on 200m/400m/800m (job 2434208 cancelled), conversions of 100m_20d/200m_20d.

## 6. Compute used for this prep
~0.3 GPU-h (lm-eval 4 + 2 + 3 min, conversions ~1 min each) and ~46 CPU-h (HPLT stats arrays 2434092, 2434146).

## 7. Status doc
"NorskMate status — advisor consultation 5 Oct".

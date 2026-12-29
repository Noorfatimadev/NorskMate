# NorskMate

NorskMate is team TNN's project in IN5640 *Developing Large Language Models* (University of Oslo, autumn 2026): a **7.1B-parameter decoder-only language model pretrained from scratch on about 80B tokens of Norwegian Bokmål, Nynorsk and English** (HPLT 4.0), and a **Norwegian language tutor** built on top of it.

| | |
| --- | --- |
| Final base model (iteration 76,506) | Hugging Face [noorfa/NorskMate-7B](https://huggingface.co/noorfa/NorskMate-7B); Olivia: `/cluster/work/projects/nn12345k/noorfa/hf_ckpts/tnn-7b-cd2-76506` |
| Tutor v4 (CPU LoRA on the 58,937 model) | Hugging Face [noorfa/NorskMate-7B-tutor](https://huggingface.co/noorfa/NorskMate-7B-tutor); scripts in [`tutor/`](tutor/) |
| Training, data and evaluation details | [M5 section](#m5-7b-production-model-nov-2026) below and the D4 technical report |

## Repository layout

| Folder | Contents |
| --- | --- |
| [`slurm/`](slurm/) | training job scripts (scaling runs, 7B pretraining, cooldowns); [`7b_runs.md`](slurm/7b_runs.md) says which script ran which part of the 7B run |
| [`data/`](data/) | corpus building, decontamination, PII masking, tokenization and the data mixtures |
| [`analysis/`](analysis/) | scaling runs, data inventory, evaluation ([`eval/`](analysis/eval/), incl. the CPU NorEval script), production helpers ([`production/`](analysis/production/): cooldown blends, loss curve, WSM/Kalman-filter merging in `wsm_kf`), and the early tutor benchmark ([`tutor_benchmark/`](analysis/tutor_benchmark/); its `eval_tutor.py` is still used by the tutor evaluation, its sentence pairs are not used in the final report) |
| [`tutor/`](tutor/) | final tutor v4 pipeline: data, CPU LoRA training, checkpoint selection, merge, ASK-GEC evaluation, vLLM/FP8 inference |
| [`results/`](results/) | result files: D3 counts, decontamination check, educational-score distribution, NorEval 1.3 results |
| [`docs/`](docs/) | D3 data write-up, educational-threshold examples, instruction-tuning plan |
| [`drafts/`](drafts/) | D3 report (`collection.pdf`) |

## Milestones and early results

Details, scripts and raw numbers: [`analysis/`](analysis/). Task lists: issues #2–#7.

### Milestones

| Milestone | Status | Evidence |
| --- | --- | --- |
| M1 Routines | ✅ | this repo + issues #2–#7 |
| M2 Evaluation setup | ✅ | lm-eval on `teams/tnn/HF_model`: NoCoLA-zero 0.737, NorEval NCB 0.652 |
| M3 Multi-GPU training | ✅ | 4-GPU training; r = 10 scaling runs 100M–800M |
| M4 Preliminary base model | ✅ | 1.6B model on 5B tokens of the D3 data + mixture ablations A/B1/B2, results in #4; model in `/cluster/projects/nn12345k/teams/tnn/m4_base_model/` |
| M5 Final production model | ✅ trained and evaluated | 7.1B, 76,506 iterations (≈ 80B tokens), two cooldowns; see [M5 section](#m5-7b-production-model-nov-2026) |

### Scaling runs — final validation loss

| Size | r = 10 | r = 20 |
| --- | --- | --- |
| 100M | 3.323 | 3.119 |
| 200M | 2.977 | 2.803 |
| 400M | 2.692 | 400m_20d not decayed (2.710, not comparable) |
| 800M | 2.459 | — |

Doubling data at fixed size still lowers loss by 0.17–0.20, so r = 10 is not saturated. 200m_40d stopped early (11,445 of ~15,259 iters); 100m_40d not decayed.

## M5: 7B production model (Nov 2026)

Final base model: **7.1B parameters, 76,506 iterations (≈ 80B tokens)**, trained with Megatron-LM (core v0.17.1) on Olivia GH200 nodes: pretraining, a first cooldown (model at 58,937), an extended stable phase and a second cooldown.
Scripts: [`slurm/train_7b.slurm`](slurm/train_7b.slurm), [`slurm/train_7b_pt15.slurm`](slurm/train_7b_pt15.slurm), [`slurm/train_7b_cooldown.slurm`](slurm/train_7b_cooldown.slurm), [`slurm/train_7b_cooldown3.slurm`](slurm/train_7b_cooldown3.slurm); which script ran which part: [`slurm/7b_runs.md`](slurm/7b_runs.md). Cooldown helpers: [`analysis/production/`](analysis/production/).

### Architecture and recipe

| | |
| --- | --- |
| Layers / hidden / FFN | 40 / 4096 / 10240 (SwiGLU) |
| Attention | 32 heads, 8 KV groups (GQA), RoPE base 100,000 |
| Vocabulary | 96k BPE, tied input/output embeddings |
| Sequence length / global batch | 4096 / 256 sequences (≈ 1.05M tokens per iteration) |
| Optimizer | AdamW (β1 0.9, β2 0.95, ε 1e-8), weight decay 0.1, grad clip 1.0 |
| Learning rate | peak 1e-3, WSD: 1,588 warmup iterations, constant, linear decay to 0 in the cooldown |
| Parallelism / precision | tensor parallel 2 + sequence parallel, data parallel over 4 nodes (16 GPUs), BF16 |
| Checkpoints | every 382 iterations (1,000 in the second cooldown) |
| Data | dataset A (55% Norwegian / 45% English); cooldown: 20% of the Norwegian tokens from the educational subset (mixture B2) |

### Training run

| Iterations | Notes |
| --- | --- |
| 0 – 25,838 | |
| 25,838 – 35,144 | loss spike to 4.25 at 25,885–25,918, recovered by itself within ~30 iterations |
| 35,144 – 49,278 | |
| 49,278 – 52,937 | end of pretraining, loss ≈ 2.61 |
| 52,937 – 58,937 | cooldown (6,000 iterations, ≈ 6.3B tokens), loss 2.53 → 2.35 |
| → 70,506 | extended stable phase (constant LR 1e-3, dataset A), with the 1,000 extra GPU-hours from the course |
| 70,506 – 76,506 | second cooldown, same recipe (6,000 iterations, ≈ 6.3B tokens); loss (100-iteration mean) 2.548 → 2.347, vs 2.563 → 2.371 in the first cooldown |

Throughput ≈ 346–356 TFLOP/s per GPU (≈ 8.5 s per iteration, ≈ 123k tokens/s). Problems we hit (none changed the model): checkpoint saves exceeding the 10-minute NCCL timeout (raised to 15 min, checkpoint striping over 8 Lustre targets), a full `/cluster/work` (and later a full project disk), random hangs while loading a checkpoint (the second cooldown script retries the load inside the same job), and inherited `SLURM_*` variables in OnDemand jobs (cleared before `sbatch`).

### Models (Hugging Face format)

| Model | Path on Olivia |
| --- | --- |
| Final model (extended run + second cooldown, 76,506) | `/cluster/work/projects/nn12345k/noorfa/hf_ckpts/tnn-7b-cd2-76506` (work area, because the project disk was full) |
| Final model on Hugging Face | [noorfa/NorskMate-7B](https://huggingface.co/noorfa/NorskMate-7B) |
| Tutor v4 (CPU LoRA on the 58,937 model) on Hugging Face | [noorfa/NorskMate-7B-tutor](https://huggingface.co/noorfa/NorskMate-7B-tutor); scripts in [`tutor/`](tutor/) |
| First cooldown model (58,937; the tutor LoRA is trained on this one) | `/cluster/projects/nn12345k/teams/tnn/prod_noor/hf_models/tnn-7b-final-58937` |
| End of pretraining (before cooldown, for comparison) | `/cluster/projects/nn12345k/teams/tnn/prod_noor/hf_models/tnn-7b-pretrain-52937` |

### Compute (GPU-hours, all team jobs from `sacct`, incl. failed and test jobs; rows rounded)

| Part | GPU-hours |
| --- | ---: |
| Scaling runs (and their evaluation) | 141.5 |
| M4 1.6B, mixture ablations and 8B tests | 81.4 |
| 7B pretraining (all stints) | 2,290.9 |
| 7B first cooldown (incl. tests) | 248.7 |
| 7B extended run (to 70,506) | 862.4 |
| 7B second cooldown and conversion | 254.9 |
| Evaluation, conversion, instruction tuning and other | 10.0 |
| **Total** | **3,889.8** |

### Evaluation

Full results and discussion: the D4 technical report.

- **NorEval 1.1** (zero-shot) for all evaluated checkpoints of the 7B run.
- **NorEval 1.3** (zero-shot, cloze format, all 5 prompts per task) on CPU for M4 and four 7B checkpoints: script [`analysis/eval/eval_cpu.slurm`](analysis/eval/eval_cpu.slurm), raw results in [`results/noreval13/`](results/noreval13/).

NorEval 1.3, accuracy (%); for the four QA tasks the mean over the 5 prompts:

| Task | M4 1.6B | 35,144 | 52,937 | 58,937 (1st cooldown) | 76,506 (final) |
| --- | ---: | ---: | ---: | ---: | ---: |
| NCB | 82.9 | 84.6 | 83.9 | **86.2** | 83.2 |
| NoCoLA | 88.5 | 88.4 | 89.0 | **89.3** | 89.1 |
| NorCommonsenseQA nob | 33.7 | 42.6 | 41.4 | 46.4 | **49.2** |
| NorCommonsenseQA nno | 25.3 | 29.9 | 32.2 | **37.3** | 35.2 |
| NorOpenBookQA nob | 30.4 | 37.8 | 36.5 | **41.2** | 40.4 |
| NRK-Quiz nob | 34.1 | 40.3 | 42.6 | 46.2 | **47.6** |

Training-loss data for the report figure: [`analysis/production/loss_curve.py`](analysis/production/loss_curve.py).

## D3 pre-training data (11 Oct 2026)

Full write-up: [`docs/D3_pretraining_data.md`](docs/D3_pretraining_data.md). Code: [`data/`](data/). Instruction-tuning plan: [`docs/instruction_tuning_plan.md`](docs/instruction_tuning_plan.md).

**Careful. These token counts use the scaling tokenizer (`nob_eng_bpe_32k`), not the tokenizers trained on subset of complete dataset A (`nob_nno_eng_bpe_32k_10b`, `nob_nno_eng_bpe_64k_10b`, `nob_nno_eng_bpe_128k_10b`). Scaling tokenizer is not relevant going forward.**

| Language | Docs kept | Est. tokens (32k tokenizer) |
| --- | --- | --- |
| Bokmål (all WDS buckets) | 37.0M | 32.4B |
| Nynorsk (all WDS buckets) | 1.48M | 1.23B |
| English (all WDS-10 shards) | 12.9M | 45.7B |
| **Total pool** | **51.4M** | **79.4B** |

- Benchmark decontamination: 13-gram match against NoCoLA, NCB, Belebele, NorCommonsenseQA, NorOpenBookQA, NRK-Quiz-QA (594,707 n-grams) → 3,755 documents removed (0.007%). infini-gram mini check on `v2_dclm_all`: 0 of ~100 sampled items per benchmark found.
- Educational Norwegian subset (bsc-edu ≥ 2.5 or propella "high"): 2.26M docs, ≈5.2B tokens; used for mixtures B1/B2 (`data/mixtures/README.md`).
- The ~10B-word subset ("Training Data" below, #9) is the **tokenizer-training set**, drawn from this pool. The production data is the full pool, PII-masked and tokenized with `nob_nno_eng_bpe_96k_10b` (see `collection.pdf`).

- **D3 submission:** report [`collection.pdf`](collection.pdf); tokenized pre-training data `/cluster/projects/nn12345k/teams/tnn/data/nob_nno_eng_bpe_96k_10b`; decontaminated text pool `/cluster/projects/nn12345k/teams/tnn/data/pretraining_v1/pool/` (symlink to the work area).

## Scaling Experiment

Preliminary fit of the scaling runs (see the table above): compute-optimal for the pretraining budget was about **N = 8B** parameters at **r ≈ 6.1** tokens per parameter, i.e. **D ≈ 50B** tokens. We chose a 7.1B model and trained it on about 55B tokens before the first cooldown, and extended it to about 80B tokens with the extra GPU-hours.

## Data (dataset A)

nob_latn:
- 10_1
- 9_1
- 8_1
- 8_2
- 7_1
- 7_2
- 6_1
- 5_1

TOTAL: 21,539,735,606 words

nno_latn:
- 10_1
- 9_1
- 8_1
- 7_1
- 6_1
- 5_1

TOTAL: 706,133,488 words

eng_latn:
- 10_1.ia
- 10_1.ab
- 10_1.cc
- 10_2.cc
- 10_3.cc
- 10_4.cc
- 10_5.cc
- 10_6.cc

TOTAL: 33,642,900,058 words

For all:
TOTAL words: 55,888,769,152

## Tokenizer

We trained tokenizers with **V = 32k, 64k, 96k and 128k** and chose **96k** for the production model. V = 256k was dropped, as it would take too many parameters in an 8B model.

### Training Data

Subset of pretraining data. Estimated 10B words. 55% nob/nno - 45% eng. Use all nno and highest quality nob, for rest of nob; sample with decreasing rates for decreasing quality. For eng; equal sampling rates.  

**NB! This subset is used for tokenizer training only.**

| File | Sampling ratio | Estimated words (B) |
|---|---:|---:|
| **nob** | | |
| 10_1 | 100.00% | 0.168 |
| 9_1 | 26.05% | 1.260 |
| 8_1 | 23.16% | 1.009 |
| 8_2 | 23.16% | 0.575 |
| 7_1 | 20.26% | 0.819 |
| 7_2 | 20.26% | 0.221 |
| 6_1 | 17.37% | 0.488 |
| 5_1 | 14.47% | 0.254 |
| **Total** | | **4.794** |
| **nno** | | |
| 10_1 | 100.00% | 0.007 |
| 9_1 | 100.00% | 0.161 |
| 8_1 | 100.00% | 0.234 |
| 7_1 | 100.00% | 0.170 |
| 6_1 | 100.00% | 0.083 |
| 5_1 | 100.00% | 0.052 |
| **Total** | | **0.706** |
| **eng** | | |
| 10_1.ab | 13.38% | 0.041 |
| 10_1.cc | 13.38% | 0.719 |
| 10_1.ia | 13.38% | 0.303 |
| 10_2.cc | 13.38% | 0.720 |
| 10_3.cc | 13.38% | 0.720 |
| 10_4.cc | 13.38% | 0.719 |
| 10_5.cc | 13.38% | 0.720 |
| 10_6.cc | 13.38% | 0.558 |
| **Total** | | **4.500** |
| **Grand total** | | **10.000** |

### Fertility

#### Vocabulary size: 32000

English: fertility = 1.33  (33498 subwords / 25094 words)
  What| if| Google| Mor|ph|ed| In|to| Google|OS|?

Bokmål: fertility = 1.27  (38083 subwords / 29966 words)
  H|onn|ør|ord|ene| er| "|d|rist|ig| form|språk|",| "| nyskap|ning| "| og| "|liv|givende| kontrast|".

Nynorsk: fertility = 1.37  (34037 subwords / 24773 words)
  Den| er| mett|ande| og| smak|full|,| og| det| er| lett|v|int| å| servere| alt| på| eit| fat|.

North Sámi: fertility = 3.42  (34267 subwords / 10010 words)
  St|u|eng| h|á|li|id|ii| ge| o|a|ž|ž|ut| jo|ht|ui| bu|oret| okt|av|u|o|�|�|a| s|á|mi| ja| Bol|ivia| e|ami|á|l|b|mot| nu|ora|id| gas|kk|as|,| go| nu|or|at| le|at| e|ami|á|l|b|m|og|i|id| bo|ah|tte|á|ig|i|,| ma|h|k|á|š| nu|ora|id| lon|u|han|pro|gr|á|m|ma|.
  

#### Vocabulary size: 64000

English: fertility = 1.26  (31714 subwords / 25094 words)
  What| if| Google| Mor|ph|ed| Into| Google|OS|?

Bokmål: fertility = 1.19  (35609 subwords / 29966 words)
  H|onn|ør|ordene| er| "|d|rist|ig| form|språk|",| "| nyskap|ning| "| og| "|liv|givende| kontrast|".

Nynorsk: fertility = 1.27  (31355 subwords / 24773 words)
  Den| er| mett|ande| og| smakfull|,| og| det| er| lettvint| å| servere| alt| på| eit| fat|.

North Sámi: fertility = 3.16  (31591 subwords / 10010 words)
  St|u|eng| h|á|li|id|ii| ge| o|a|ž|ž|ut| jo|ht|ui| bu|oret| okt|av|uo|đ|a| s|á|mi| ja| Bolivia| e|ami|á|l|b|mot| nu|ora|id| gas|kk|as|,| go| nu|or|at| le|at| e|ami|á|l|bm|og|i|id| bo|ah|tte|á|igi|,| mah|k|á|š| nu|ora|id| lon|u|han|pro|gr|á|m|ma|.

#### Vocabulary size: 96000

English: fertility = 1.23  (30916 subwords / 25094 words)
  What| if| Google| Mor|ph|ed| Into| Google|OS|?

Bokmål: fertility = 1.15  (34451 subwords / 29966 words)
  H|onn|ør|ordene| er| "|d|rist|ig| form|språk|",| "| nyskap|ning| "| og| "|liv|givende| kontrast|".

Nynorsk: fertility = 1.22  (30195 subwords / 24773 words)
  Den| er| mett|ande| og| smakfull|,| og| det| er| lettvint| å| servere| alt| på| eit| fat|.

North Sámi: fertility = 3.07  (30769 subwords / 10010 words)
  St|u|eng| h|á|li|id|ii| ge| o|a|ž|ž|ut| jo|ht|ui| bu|oret| okt|av|uo|đ|a| s|á|mi| ja| Bolivia| e|ami|ál|b|mot| nu|ora|id| gas|kk|as|,| go| nu|or|at| le|at| e|ami|ál|bm|ogi|id| bo|ah|tte|á|igi|,| mah|k|á|š| nu|ora|id| lon|u|han|pro|gr|á|m|ma|.

#### Vocabulary size: 128000

English: fertility = 1.21  (30439 subwords / 25094 words)
  What| if| Google| Morph|ed| Into| Google|OS|?

Bokmål: fertility = 1.13  (33864 subwords / 29966 words)
  H|onn|ør|ordene| er| "|d|rist|ig| formspråk|",| "| nyskapning| "| og| "|liv|givende| kontrast|".

Nynorsk: fertility = 1.19  (29488 subwords / 24773 words)
  Den| er| mett|ande| og| smakfull|,| og| det| er| lettvint| å| servere| alt| på| eit| fat|.

North Sámi: fertility = 3.01  (30160 subwords / 10010 words)
  St|u|eng| h|á|li|id|ii| ge| o|a|ž|ž|ut| jo|ht|ui| bu|oret| okt|av|uo|đ|a| s|á|mi| ja| Bolivia| e|ami|ál|b|mot| nu|ora|id| gas|kk|as|,| go| nu|or|at| le|at| e|ami|ál|bm|ogi|id| bo|ah|tte|á|igi|,| mah|k|á|š| nu|ora|id| lon|u|han|pro|gr|á|m|ma|.

## Tokenized data

For the complete training set (A).

| Vocabulary | Documents | Tokens (B) | Binary size (GB) | Token savings vs 32k |
|---|---:|---:|---:|---:|
| 32k | 51,365,905 | 78.515 | 157.03 | — |
| 64k | 51,365,905 | 73.757 | 147.51 | 6.06% |
| 128k | 51,365,905 | 70.708 | 282.83 | 9.94% |

### Tokens by language

| Language | 32k (B) | 64k (B) | 128k (B) | Savings 32k → 128k |
|---|---:|---:|---:|---:|
| Bokmål (nob) | 32.676 | 30.465 | 28.961 | 11.37% |
| Nynorsk (nno) | 1.145 | 1.061 | 1.000 | 12.67% |
| English (eng) | 44.694 | 42.231 | 40.747 | 8.83% |
| **Total** | **78.515** | **73.757** | **70.708** | **9.94%** |

### Detailed token counts by file

#### Bokmål (nob)

| File | Documents | 32k tokens (B) | 64k tokens (B) | 128k tokens (B) |
|---|---:|---:|---:|---:|
| 10_1 | 39,790 | 0.233 | 0.219 | 0.209 |
| 9_1 | 2,839,889 | 7.007 | 6.538 | 6.227 |
| 8_1 | 7,151,277 | 6.370 | 5.944 | 5.660 |
| 8_2 | 3,947,493 | 3.675 | 3.429 | 3.262 |
| 7_1 | 9,344,327 | 6.171 | 5.755 | 5.470 |
| 7_2 | 2,489,505 | 1.676 | 1.563 | 1.486 |
| 6_1 | 6,827,609 | 4.557 | 4.240 | 4.019 |
| 5_1 | 4,360,940 | 2.987 | 2.777 | 2.628 |
| **Total** | **37,000,830** | **32.676** | **30.465** | **28.961** |

#### Nynorsk (nno)

| File | Documents | 32k tokens (B) | 64k tokens (B) | 128k tokens (B) |
|---|---:|---:|---:|---:|
| 10_1 | 1,534 | 0.011 | 0.010 | 0.009 |
| 9_1 | 103,900 | 0.254 | 0.235 | 0.221 |
| 8_1 | 520,737 | 0.364 | 0.337 | 0.318 |
| 7_1 | 493,525 | 0.278 | 0.258 | 0.243 |
| 6_1 | 223,823 | 0.144 | 0.134 | 0.126 |
| 5_1 | 135,475 | 0.093 | 0.087 | 0.082 |
| **Total** | **1,478,994** | **1.145** | **1.061** | **1.000** |

#### English (eng)

| File | Documents | 32k tokens (B) | 64k tokens (B) | 128k tokens (B) |
|---|---:|---:|---:|---:|
| 10_1.ab | 104,314 | 0.406 | 0.384 | 0.370 |
| 10_1.cc | 2,070,285 | 7.148 | 6.753 | 6.516 |
| 10_1.ia | 842,778 | 2.983 | 2.825 | 2.727 |
| 10_2.cc | 2,065,733 | 7.156 | 6.761 | 6.523 |
| 10_3.cc | 2,066,739 | 7.155 | 6.760 | 6.523 |
| 10_4.cc | 2,067,189 | 7.147 | 6.752 | 6.514 |
| 10_5.cc | 2,064,738 | 7.152 | 6.758 | 6.520 |
| 10_6.cc | 1,604,305 | 5.546 | 5.239 | 5.055 |
| **Total** | **12,886,081** | **44.694** | **42.231** | **40.747** |

These raw counts differ from the 55/45 target; the target ratio is enforced with sampling weights during training.

## Notes for working on Olivia

### Olivia commands

`cost -d` : Total compute pr user, to find total team usage sum over team members usernames

`squeue -A nn12345k` : Que for IN5640 project

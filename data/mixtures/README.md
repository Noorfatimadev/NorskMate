# Data-blend files (Megatron `DATA_PATH`)

Written by `data/make_mixtures.py`; one `<weight> <prefix>` per line, weight = tokens in billions.
Use: `DATA_PATH="$(cat data/mixtures/<dir>/B1.txt | tr '\n' ' ')"`.

| Directory | Data | Tokenizer | Use |
|---|---|---|---|
| `scaling_32k_subset/` | ~10B-word tokenizer-training subset + edu subset | `nob_eng_bpe_32k` (scaling tokenizer) | small-scale experiments only, not production |
| `production_64k/` | full decontaminated pool + edu subset, `NO_SHARE=0.55` | `nob_nno_eng_bpe_64k_10b` | reference only (before PII masking; final tokenizer is 96k) |
| `production_128k/` | full decontaminated pool + edu subset, `NO_SHARE=0.55` | `nob_nno_eng_bpe_128k_10b` | reference only (before PII masking; final tokenizer is 96k) |

Mixtures: A = pool at 55% NO / 45% EN; B1 / B2 = 10% / 20% of the Norwegian tokens from the educational subset
(bsc-edu >= 2.5 or propella "high"), same NO/EN split. Details: `docs/D3_pretraining_data.md` section 5.

Candidate data (12 Oct, before PII masking): `/cluster/work/projects/nn12345k/noorfa/norskmate_corpus/v1_full_megatron_{64k,128k}/` (train + 0.05% validation files, edu files without the validation documents).

| Tokenizer | Norwegian train tokens | English train tokens | Edu tokens | Size |
|---|---:|---:|---:|---:|
| 64k | 31.50B | 42.21B | 4.73B | 148 GB |
| 128k | 29.93B | 40.73B | 4.48B | 282 GB |

English is down-weighted (factor 0.61 / 0.60) so that Norwegian is 55% of the sampled tokens. The work area is cleaned up automatically after ~3 weeks: copy the chosen tokenizer's data to the project area before training.

I think this approach is ok, but some things that must be rememebered/thinked about:

1. Training scripts must ensure we use the premade validation set and not let Megatron create another validation set from the training data, as it does in the current script.
2. The different data mixtures should enforce the proportions of different sources remain approximately correct during training, as we probably will not pretrain for exactly r=6.1 (or whatever we chose as r). Hopefully more. 
3. Pilot project may focus on A and B2. Since if these do not get "different" enough, it is very unlikely B1 will neither.  A pilot could even train a common model "A unfinished", that uses the common ca. 90% of data ,then branch of A-pilot and B2-pilot, that train on the ca. 10% different data.

**Final data (16 Oct):** PII-masked pool tokenized with `nob_nno_eng_bpe_96k_10b` (`/cluster/projects/nn12345k/teams/tnn/data/nob_nno_eng_bpe_96k_10b`). Blend files for it are written with `NO_SHARE=0.55 python3 data/make_mixtures.py <96k dir> <96k edu dir> data/mixtures/production_96k/`; B1/B2 additionally need the edu subset PII-masked and tokenized with the 96k tokenizer.

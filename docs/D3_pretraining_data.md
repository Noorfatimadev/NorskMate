# D3 — Pre-training data collection (NorskMate, team TNN)

> Submitted summary: [`collection.pdf`](../collection.pdf) · pre-training data (text, tokenizer-independent): `/cluster/projects/nn12345k/teams/tnn/data/pretraining_v1/pool/`
>
> **Final (16 Oct):** the submitted pre-training data is the decontaminated pool after PII masking, tokenized with the 96k tokenizer (`/cluster/projects/nn12345k/teams/tnn/data/nob_nno_eng_bpe_96k_10b`; 51.36M documents, 71.79B tokens; see `collection.pdf`). The 64k/128k tokenizations in §5 were made before PII masking and before the tokenizer was chosen; they are kept for reference only.

IN5640 Deliverable D3 · due 16 Oct 2026 · status: **draft** · full corpus built and decontaminated on 11 Oct 2026 (numbers from `data/aggregate_d3.py`, raw: `results/d3_counts.md`)

## 1. What changed after the 5 Oct consultation

| Advisor feedback | What we do |
|---|---|
| Scaling runs were limited and used a small, skewed data sample | First build the **full**, decontaminated pre-training corpus (this document). This pool is the LLM pre-training set; the production mixtures enforce 55% Norwegian / 45% English with data-blend weights (§5) |
| Use random sampling for English, limited to the WDS-10 (highest web-document-quality) bucket | English = all WDS-10 shards in the pool; the mixtures sample English at random, down-weighted to the 45% share |
| Plan instruction tuning | See [`docs/instruction_tuning_plan.md`](instruction_tuning_plan.md) |
| Be careful about benchmark contamination; look at infini-gram mini | 13-gram decontamination of the whole corpus against all our evaluation sets, plus an infini-gram mini check of how many benchmark items exist on the web |

## 2. Sources

| Language | Source on Olivia | Buckets used | Notes |
|---|---|---|---|
| Bokmål (`nob_Latn`) | `/cluster/projects/nn12345k/hplt/four/clean/nob_Latn/` (HPLT 4.0 pre-release, cleaned) | all WDS buckets 5–10 (8 shards) | Norwegian is the scarce language, so we keep all of it |
| Nynorsk (`nno_Latn`) | `/cluster/projects/nn12345k/hplt/four/clean/nno_Latn/` | all WDS buckets 5–10 (6 shards) | ~1.2B tokens only; kept fully, no up-sampling at this stage |
| English (`eng_Latn`) | WDS-10 shards in `https://data.hplt-project.org/four/clean/eng_Latn/` (the Olivia download copy has been removed) (8 files, 12.9M docs, 33.6B words) | WDS 10 only | Kept fully in the pool; English is abundant, so only the highest-quality bucket is used |

HPLT 4.0 *clean* documents are already language-identified (OpenLID-v3 / GlotLID-v3), filtered (`filter == keep`) and
near-deduplicated (`cluster_size` records the duplicates removed), and carry quality annotations
(`bsc-edu`, `finepdfs-edu`, `jql`, `web-register`, `propella-4b`).

### Inventory before our filtering (our 32k BPE tokenizer `nob_eng_bpe_32k`)

| Language | Documents | Tokens |
|---|---|---|
| Bokmål | 37.0M | 32.4B |
| Nynorsk | 1.48M | 1.23B |
| English (WDS-10, all 8 files) | 12.9M | 33.6B words (issue #9) |

Educational-quality signals (share of tokens at or above threshold):

| Signal | Bokmål ≥2.0 | Bokmål ≥2.5 | Nynorsk ≥2.0 | Nynorsk ≥2.5 | English ≥2.5 |
|---|---|---|---|---|---|
| `bsc-edu` (0–5) | 23% | 11% | 21% | 7% | 11% |
| `finepdfs-edu` (0–5) | 7% | 4% | 10% | 5% | n/a |
| `propella-4b` educational value = high | 7% | | 9% | | n/a |

![Quality-signal distributions](../results/edu_distributions.png)

Plot: `data/plot_edu.py`. Manually read samples per score level are in `analysis/data_inventory/` (from the inventory run). Bokmål examples per `bsc-edu` / propella level, with notes on why we use bsc-edu ≥ 2.5 or propella "high": [`docs/edu_threshold_examples.md`](edu_threshold_examples.md).

## 3. Processing pipeline

```
HPLT 4.0 clean shard ──► parse / min length (≥200 chars)
                     ──► benchmark decontamination (13-gram + short-sentence match)
                     ──► write  <lang>/<shard>.jsonl.zst        (pool for mixture A)
                     └─► write  <lang>/<shard>.edu.jsonl.zst    (Norwegian docs with bsc-edu ≥ 2.5
                                                                  or propella educational_value = high)
```

Code: `data/build_corpus.py` (one Slurm array task per shard: `data/build_corpus.slurm`, inputs in `data/d3_files.txt`).
Output: `/cluster/work/projects/nn12345k/noorfa/norskmate_corpus/v1/`.

### Benchmark decontamination
- `data/bench_ngrams.py` collects every text field of the evaluation datasets cached by our lm-eval runs:
  NoCoLA, NCB, Belebele (Norwegian/English files), NorCommonsenseQA, NorOpenBookQA, NRK-Quiz-QA
  → **594,707 unique hashed n-grams** (13-grams; benchmark sentences of 8–12 words are matched as whole sentences).
- A document is removed if it contains any of them. Matches are logged with examples in `stats/*.json`.
- ASK-GEC is not cached yet; it will be added before instruction tuning (it is only used there).
- Web check with **infini-gram mini** (`data/infinigram_check.py`): a benchmark item counts as contaminated if
  ≥80% of its 50-character windows occur in the index (definition from the infini-gram mini paper). The
  Common Crawl indexes of the public API were unavailable on 11 Oct, so the check runs against `v2_dclm_all`.
  Result: **0 contaminated items** in ~100 sampled items each of NCB (0/100), NoCoLA (0/97), NorCommonsenseQA (0/98) and
  NorOpenBookQA (0/97); NRK-Quiz-QA in `results/infinigram_contamination.json`. Belebele (FLORES passages, cached as JSONL)
  was not included in this check. This is expected because DCLM is an English-centric corpus, so the web check is
  only a sanity check; the 13-gram check on our own HPLT data above is the primary decontamination.

## 4. Result (filled from `data/aggregate_d3.py`)

| Language | Shards | Docs in | Dropped (short) | Dropped (sampling) | Dropped (benchmark overlap) | Docs kept | Est. tokens kept | Edu docs | Est. edu tokens |
|---|---|---|---|---|---|---|---|---|---|
| eng_Latn | 8 | 12,886,073 | 0 | 0 | 61 | 12,886,012 | 45.73B | 0 | 0.00B |
| nno_Latn | 6 | 1,478,988 | 0 | 0 | 87 | 1,478,901 | 1.23B | 76,283 | 0.15B |
| nob_Latn | 8 | 37,000,822 | 0 | 0 | 3,607 | 36,997,215 | 32.41B | 2,181,220 | 5.08B |
| **total** | 22 | 51,365,883 | | | | 51,362,128 | 79.37B | 2,257,503 | 5.23B |

Tokens are estimated from characters with the measured characters-per-token ratio of `nob_eng_bpe_32k` (Bokmål 4.10, Nynorsk 3.51, English 4.47).
Only **3,755 documents (0.007%)** matched a benchmark n-gram and were removed (Bokmål 3,607, Nynorsk 87, English 61). Many English matches are widely quoted phrases (film quotes, song lines) that also occur in a benchmark item, so a small number of the removals are probably false positives; at this size that costs nothing.
The educational subset (`*.edu.jsonl.zst`, Norwegian only) has 2.26M documents / ≈5.2B tokens.

## 5. Pre-training set, mixtures and the tokenizer-training subset

> Correction (11 Oct, issue #11): an earlier version of this section treated the ~10B-word subset of
> README "Training Data" as the LLM training set and tokenized it with the scaling tokenizer. That subset
> is the **tokenizer-training set**. The LLM pre-training set is the full decontaminated pool below.

### Pre-training set
The full decontaminated pool of §4: **51.36M documents, ≈79.4B tokens** (Bokmål 32.4B, Nynorsk 1.23B,
English 45.7B; estimated with the characters-per-token ratio of the 32k scaling tokenizer).
Text (tokenizer-independent): `/cluster/projects/nn12345k/teams/tnn/data/pretraining_v1/pool/{nob,nno,eng}_Latn/<shard>.jsonl.zst`.

### Mixtures for the data ablations (D2 research question)
Same token budget, tokenizer, architecture and optimizer for all three:

| Mixture | Norwegian slice (55%) | English (45%) |
|---|---|---|
| A (baseline) | all Bokmål + Nynorsk at natural proportions | WDS-10, sampled at random; down-weighted to 45% (≈0.60 of the English tokens per pass over the Norwegian data) |
| B1 | 10% from the educational subset, 90% from the pool | same |
| B2 | 20% from the educational subset, 80% from the pool | same |

Educational subset (Norwegian, bsc-edu ≥ 2.5 or propella "high"): 2.26M documents, ≈5.2B tokens.
Edu documents also occur inside the pool, so B1/B2 raise the educational share on top of its natural level in A.
The mixtures are implemented as Megatron data-blend weights (`data/make_mixtures.py`), so no copies of the data are needed.

### Candidate tokenizations, 64k / 128k (superseded by the final 96k data, see top)
1. `data/make_subset.py <pool> <out> <lang> <shard> 1.0` for every pool shard **and** every `*.edu` file:
   keeps all documents and holds out the same 0.05% validation documents (hash of the document id), so
   validation documents never enter training through the edu files either.
2. Megatron preprocessing (`data/megatron_preprocess.slurm`, `data/megatron_preprocess_edu.slurm`) with the production tokenizer.
3. `NO_SHARE=0.55 python3 data/make_mixtures.py <pool megatron dir> <edu megatron dir> data/mixtures/<name>/`
   writes `A.txt`, `B1.txt`, `B2.txt` (`<weight> <prefix>` per line) for `DATA_PATH`.

**Result (12 Oct):** all 36 split and 2x36 tokenization tasks completed. Train tokens (Norwegian / English / edu): 64k 31.50B / 42.21B / 4.73B; 128k 29.93B / 40.73B / 4.48B. Blend files: `data/mixtures/production_{64k,128k}/{A,B1,B2}.txt`.

### Tokenizer-training subset (README "Training Data", issue #9)
~10B words drawn from the decontaminated pool with `data/make_subset.py` (`data/train10B_rates.txt`):
all Nynorsk; Bokmål from 100% (WDS 10) down to 14.5% (WDS 5); English 13.38% of every WDS-10 shard;
10.00B words + 0.05% held-out validation. It is used to train the tokenizers, not as the LLM training set.

It was also tokenized with the **32k scaling tokenizer** `nob_eng_bpe_32k` (14.47B tokens: Bokmål 7.13B,
Nynorsk 1.23B, English 6.11B; `/cluster/projects/nn12345k/teams/tnn/data/pretraining_v1/megatron_32k/`), together with the edu subset (5.01B tokens,
`megatron_32k_edu/`), and blend files for these are in `data/mixtures/scaling_32k_subset/`. These files only fit
small-scale experiments with the 32k scaling tokenizer and are **not** the production data. (In them, the edu
files still contain the ~0.05% of documents that are held out for validation; the production pipeline above avoids this.)

## 6. Token budget vs. available data

The current scaling result in the README (preliminary: N ≈ 8B, r ≈ 6.1 → D ≈ 50B tokens) needs ≈27.5B Norwegian tokens
at a 55% share, which is below the ≈33.6B unique Norwegian tokens available, so no Norwegian repetition is needed.
The upper-bound estimate from D2 (D ≈ 89B) would mean ≈1.5 epochs over Norwegian, still in the range where repetition
costs little (Muennighoff et al., *Scaling Data-Constrained Language Models*, 2023).

## 7. Next steps
1. Aggregate counts (`data/aggregate_d3.py`) and fill §4.
2. ~~Megatron preprocessing (`.bin/.idx`) of the pool and the `edu` subset with the selected tokenizer.~~ Done 11 Oct (see §5).
3. Tokenize the edu subset (after PII masking) with the 96k tokenizer and write the 96k blend files for A/B1/B2.
4. Add ASK-GEC to the decontamination set before instruction tuning.

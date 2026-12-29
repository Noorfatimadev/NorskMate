# Data inventory — HPLT 4.0 (as of 4 Oct 2026)

Source: `/cluster/projects/nn12345k/hplt/four/clean/{nob_Latn,nno_Latn}` (WDS levels 5–10) and
`/cluster/work/projects/nn12345k/<user>/data/eng_Latn` (only WDS-10 files `10_1.ab`, `10_1.ia`; English is not in `hplt/four/clean/`).

| File | Content |
| --- | --- |
| `hplt_counts.csv` | per file × tokenizer: docs, tokens, chars, Σ cluster_size (raw crawl copies) |
| `edu_thresholds.csv` | tokens at/above BSC-edu and FinePDFs-edu thresholds (tokenizer `nob_eng_bpe_32k`) |
| `propella_tokens.csv` | tokens per Propella-4B `educational_value` / `content_quality` category |
| `hplt_stats.py`, `hplt_stats.slurm`, `aggregate_stats.py` | how the numbers were produced (CPU array job, ~5–10 min per file) |

Totals (nob_eng_bpe_32k): Bokmål 37,000,822 docs / 32.42B tokens · Nynorsk 1,478,988 / 1.23B · English (partial) 947,090 / 3.43B
(4.93B with the bokmaal-0.6B tokenizer). Doc counts match `counts.json`.
Full 0.1-step histograms: `$W/results/edu_hist.csv`; raw text samples per score bucket for manual threshold reading:
`$W/results/edu_samples.md` (both on Olivia, `W=/cluster/projects/nn12345k/teams/tnn/analysis`).

# Instruction tuning plan (post-training)

Status: **plan** (advisor feedback, 5 Oct consultation: "instruction tuning" should be planned explicitly).
Instruction tuning comes after pre-training + annealing and uses the 300 GPU-h budgeted in D2.

## Goal
Turn the NorskMate base model into an assistant that can (1) follow simple instructions in Bokmål and
(2) correct learner sentences and briefly explain the correction in English or Norwegian.
We only claim tutoring ability if it is measured (ASK-GEC + team-reviewed tutor set, see D2 §8).

## Data (candidates — to be checked for licence and contamination before use)

| Part | Source | Use | Notes |
|---|---|---|---|
| General instructions | Open English SFT sets used for NorMistral-warm-instruct: Aya (`CohereForAI/aya_dataset`), OASST1/2 (`OpenAssistant/oasst1`, `oasst2`), Dolly (`databricks/databricks-dolly-15k`), No Robots (`HuggingFaceH4/no_robots`) | Translate EN → Bokmål (and a small Nynorsk share) with an open Norwegian model, keep a share in English | Same recipe as NorMistral-7b-warm-instruct (SFT only, translated to Bokmål/Nynorsk). Licences must allow redistribution of our model. |
| Learner-error correction | ASK-GEC / ASK-RAW **train** split | Build `{instruction: "Rett feilene i setningen", input: learner sentence, output: corrected sentence (+ short explanation)}` | Strictly separate from the ASK-GEC evaluation split; NoCoLA is derived from ASK, so NoCoLA test sentences are removed (n-gram check) |
| Explanations | Small hand-written / model-drafted and team-verified set (≈200–500) | Teach the "correction + why" format | Reviewed by team members; no copyrighted textbook text copied |
| Norwegian course books (NorskMate class material) | Only for **evaluation / tutor test set** inspiration, not for training | Copyrighted; our model will be released (D4/D5), so we do not train on it without permission |

**It is still a breach of copyright if Norwegian course books is used in any way without permission. The argument that it is not for training is irrelevant.**

## Procedure
1. Pick the final base checkpoint (after annealing).
2. Build the SFT mixture (target ≈ 50–100k examples; ~70% Norwegian, ~30% English).
3. Decontaminate against all evaluation sets (same 13-gram tool as pre-training: `data/bench_ngrams.py`).
4. Full fine-tuning with a chat template, 2–3 epochs, low LR (e.g. 1e-5 – 2e-5), loss on responses only.
5. Evaluate: NoCoLA + NorEval (check no regression), ASK-GEC F0.5 (ERRANT), tutor set (50–100 items, team review).
6. Fallback (D2 risk plan): if data is not ready in time, release the base model only and do not claim tutoring.

## Open questions for the advisors
- Is machine-translated SFT data acceptable, or should we prefer native Norwegian instructions only?
- Can ASK-GEC train data be used for a model we release publicly (licence)?

# Evaluation (as of 4 Oct 2026)

- `tasks/nocola/nocola.yaml` — custom lm-eval task: lm-eval 0.4.12 (container `pytorch2.13_vllm_py3.12_arm_nlpl.sif`) ships NorEval but not NoCoLA.
  Zero-shot over `ltg/nocola` (99,116 pairs); a pair is correct when the grammatical sentence gets the higher summed log-prob.
- `eval_lmeval.slurm MODEL OUTDIR TASKS [BATCH]` — 1 GPU; NoCoLA takes ~3–4 min.
- `nocola_breakdown.py` — accuracy per error type from `--log_samples`.
- `conversion/make_tnn_configs.py` — configs for converting the scaling checkpoints with the course Megatron-Bridge-utils
- After converting, run `chmod -R g+rX $W/hf_ckpts/<model>`: the converter writes `model.safetensors` owner-only
  (`-rw-------`), so no one else on the team can load or evaluate it.
  (pass the `iter_XXXXXXX` dir; the checkpoints have tied embeddings). Converted models: `$W/hf_ckpts/{100m,200m,400m,800m}-r10`.

| Model | NoCoLA-zero |
| --- | --- |
| `teams/tnn/HF_model` (0.6B, ~0.2B tokens smoke run) | 0.737 ± 0.001 |
| scaling 100M, r = 10 (1.0B tokens) | 0.860 ± 0.001 |

Length bias: "missing word" pairs 0.37 / 0.68 vs "superfluous word" 0.97 / 0.98 — see `nocola_by_error.csv`.
NorEval 0-shot on HF_model: NCB 0.652, the QA tasks ≈ chance (`lmeval_results.csv`).
Not yet run: NoCoLA on 200m/400m/800m-r10 (already converted).


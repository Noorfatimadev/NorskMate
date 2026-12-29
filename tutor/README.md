# NorskMate tutor (v4)

Scripts for the final tutor model: a LoRA adapter trained **on CPU only** on top of the TNN 7B model after its first cooldown (iteration 58,937), then merged.
Model: [noorfa/NorskMate-7B-tutor](https://huggingface.co/noorfa/NorskMate-7B-tutor). Details and results: technical report (D4), sections "Tutor LoRA" and "Evaluation".

| Step | Slurm job | Script | What it does |
| --- | --- | --- | --- |
| 1. Build data | `nm_build4.slurm` | `build_dataset_v4.py` | 3,024 training examples from public datasets (ASK-GEC train, Språkrådet Q&A, Tatoeba, OASST1, Dolly, Norwegian-Alpaca); 13-gram check against all evaluation data; held-out dev set from the ASK-GEC train split |
| 2. Train | `nm_train4.slurm` | `train_lora_cpu_v3.py` | LoRA r=64, alpha=128, dropout 0.05, LR 1e-4, max length 768, loss on answer tokens, 2 epochs on 128 CPU cores |
| 3. Pick checkpoint | `nm_select4.slurm` | `select_ckpt.py` | chooses the checkpoint on the held-out dev set (epoch 1 chosen) |
| 4. Merge | `nm_merge4.slurm` | `merge_adapter.py` | merges the adapter into the base model |
| 5. Evaluate | `nm_asktest.slurm`, `nm_eval4.slurm` | `ask_test_gen.py`, `eval_norskmate.py`, `rescore.py`, `ask_categories.py`, `confidence.py` | ASK-GEC test (4,754 real learner sentences): edit precision / recall / F0.5, error categories, 95% bootstrap CIs |
| 6. Inference | `nm_infer_ask.slurm` | `infer_bench_ask.py`, `norskmate_tutor.py` | vLLM on one GH200: BF16 vs FP8 weights vs FP8 + FP8 KV cache; latency/throughput per batch size |

`tutor_post.py` turns the model's corrected sentence into the list of changes shown to the learner (word diff).
Paths in the scripts point to the team's folders on Olivia (project nn12345k).

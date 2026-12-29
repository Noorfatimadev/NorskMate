"""NorskMate tutor fine-tune: LoRA on the 7B base model, CPU only.

Chat format (plain text, no new tokens):
  <header>\n### Bruker:\n{user}\n### NorskMate:\n{assistant}<eos>   (repeated for multi-turn)
Loss only on the NorskMate parts. Saves the LoRA adapter every SAVE steps and at the end.
Usage: python3 train_lora_cpu.py BASE_MODEL DATA.jsonl OUT_DIR [MAX_STEPS] [EPOCHS]
"""
import json, math, os, random, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

base, data_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
max_steps = int(sys.argv[4]) if len(sys.argv) > 4 else 0
epochs = float(sys.argv[5]) if len(sys.argv) > 5 else 2
MAX_LEN, ACCUM, LR, WARMUP, SAVE = int(os.environ.get("NM_MAXLEN", 1024)), 8, 1e-4, 20, 25
torch.manual_seed(0); random.seed(0)
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "16")))
HEADER = "NorskMate er en vennlig norsklærer. Den retter feil, forklarer grammatikk og svarer på norsk eller engelsk, samme språk som brukeren."

tok = AutoTokenizer.from_pretrained(base)
eos = tok.eos_token or "</s>"
def encode(msgs):
    ids, labels = tok(HEADER, add_special_tokens=False)["input_ids"], None
    labels = [-100] * len(ids)
    for m in msgs:
        if m["role"] == "user":
            t = tok("\n### Bruker:\n" + m["content"].strip() + "\n### NorskMate:\n", add_special_tokens=False)["input_ids"]
            ids += t; labels += [-100] * len(t)
        else:
            t = tok(m["content"].strip() + eos, add_special_tokens=False)["input_ids"]
            ids += t; labels += t
    return ids[:MAX_LEN], labels[:MAX_LEN]
rows = [json.loads(l) for l in open(data_path, encoding="utf-8") if l.strip()]
ex = [encode(r["messages"]) for r in rows]
ex = [e for e in ex if any(x != -100 for x in e[1])]
steps_per_epoch = math.ceil(len(ex) / ACCUM)
total = max_steps or int(steps_per_epoch * epochs)
KEEP = {math.ceil(total * float(f)) for f in os.environ.get("NM_KEEP_FRAC", "").split(",") if f.strip()}
print(f"{len(ex)} examples, {steps_per_epoch} steps/epoch, training {total} steps (accum {ACCUM}, max_len {MAX_LEN})", flush=True)

model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16)
model.gradient_checkpointing_enable(); model.config.use_cache = False
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(r=64, lora_alpha=128, lora_dropout=0.05, task_type="CAUSAL_LM",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / WARMUP) * max(0.0, (total - s) / max(1, total - WARMUP)) if s >= WARMUP else (s + 1) / WARMUP)
os.makedirs(out, exist_ok=True)
log = open(os.path.join(out, "train_log.jsonl"), "a")
order = []
model.train(); t0 = time.time()
for step in range(total):
    ts, loss_sum, ntok = time.time(), 0.0, 0
    for _ in range(ACCUM):
        if not order:
            order = list(range(len(ex))); random.shuffle(order)
        ids, lab = ex[order.pop()]
        x = torch.tensor([ids]); y = torch.tensor([lab])
        outp = model(input_ids=x, labels=y)
        (outp.loss / ACCUM).backward()
        n = sum(1 for v in lab if v != -100); loss_sum += outp.loss.item() * n; ntok += n
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    rec = {"step": step + 1, "loss": round(loss_sum / max(1, ntok), 4), "lr": sched.get_last_lr()[0], "sec": round(time.time() - ts, 1),
           "elapsed_min": round((time.time() - t0) / 60, 1)}
    print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
    if (step + 1) % SAVE == 0 or step + 1 == total:
        model.save_pretrained(os.path.join(out, "adapter")); tok.save_pretrained(os.path.join(out, "adapter"))
        json.dump({"base": base, "step": step + 1, "total": total, "header": HEADER,
                   "format": "HEADER + '\\n### Bruker:\\n' + user + '\\n### NorskMate:\\n' + assistant + eos"},
                  open(os.path.join(out, "adapter", "norskmate_info.json"), "w"), indent=1)
    if step + 1 in KEEP:
        d = os.path.join(out, f"adapter_step{step + 1}")
        model.save_pretrained(d); tok.save_pretrained(d)
        json.dump({"base": base, "step": step + 1, "total": total, "header": HEADER},
                  open(os.path.join(d, "norskmate_info.json"), "w"), indent=1)
print("done", flush=True)

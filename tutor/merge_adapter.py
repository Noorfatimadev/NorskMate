"""Merge the NorskMate tutor LoRA adapter into the base model (CPU) and save a full HF model."""
import json, os, shutil, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base, adapter, out = sys.argv[1:4]
m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
m.save_pretrained(out, safe_serialization=True)
AutoTokenizer.from_pretrained(adapter).save_pretrained(out)
shutil.copy(os.path.join(adapter, "norskmate_info.json"), out)
print("merged model saved to", out, flush=True)

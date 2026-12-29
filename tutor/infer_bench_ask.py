"""Inference benchmark on REAL data only: the ASK-GEC official test split (4,754 learner sentences, teacher corrections). 1 GPU, vLLM.
Usage: python3 infer_bench_ask.py NAME MODEL {bf16|fp8|fp8_kv8} OUT_DIR
  quality : edit-level P/R/F0.5 + exact sentence on all 4,754 sentences (same edit rules as ask_categories.py)
  latency : 30 single requests (batch size 1): mean seconds per answer, output tokens/s
  sweep   : batch sizes 1, 8, 32, 128, 512 -> output tokens/s (throughput) and time to first token (prefill-only run, max_tokens=1)
  memory  : read from the job log afterwards ("Model loading took", "KV cache" lines)
fp8 = vLLM dynamic FP8 weights; fp8_kv8 = FP8 weights + FP8 KV cache. Greedy decoding."""
import json, os, sys, time
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
import torch
from vllm import LLM, SamplingParams
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tutor_post import corrected
from ask_categories import edits, f05
name, model, prec, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
test = [json.loads(l) for l in open("/cluster/projects/nn12345k/teams/tnn/prod_noor/nm_work/data/raw/ask-gec/test.jsonl", encoding="utf-8") if l.strip()]
HEADER = json.load(open(os.path.join(model, "norskmate_info.json")))["header"]
P = lambda s: HEADER + "\n### Bruker:\nRett feilene i denne setningen: " + s.strip() + "\n### NorskMate:\n"
kw = {}
if prec in ("fp8", "fp8_kv8"): kw["quantization"] = "fp8"
if prec == "fp8_kv8": kw["kv_cache_dtype"] = "fp8"
t0 = time.time(); llm = LLM(model=model, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.85, **kw); load_s = time.time() - t0
sp = SamplingParams(temperature=0.0, max_tokens=200, stop=["\n### Bruker:"]); one = SamplingParams(temperature=0.0, max_tokens=1)
prompts = [P(x["source"]) for x in test]
llm.generate(prompts[:8], sp)
t1 = time.time(); outs = llm.generate(prompts, sp); all_s = time.time() - t1
tp = fp = fn = ex = 0
for x, o in zip(test, outs):
    c = corrected(o.outputs[0].text.strip()); hyp = c if c is not None else x["source"].strip()
    g = {e[:3] for e in edits(x["source"].strip(), x["correction"].strip())}; h = {e[:3] for e in edits(x["source"].strip(), hyp)}
    tp += len(g & h); fp += len(h - g); fn += len(g - h); ex += int(hyp == x["correction"].strip())
p, r, f = f05(tp, fp, fn)
lat, ltok = [], 0
for q in prompts[100:130]:
    t2 = time.time(); o = llm.generate([q], sp)[0]; lat.append(time.time() - t2); ltok += len(o.outputs[0].token_ids)
sweep = {}
for b in (1, 8, 32, 128, 512):
    qs = prompts[1000:1000 + b]
    t3 = time.time(); llm.generate(qs, one); ttft = time.time() - t3
    t4 = time.time(); o = llm.generate(qs, sp); dt = time.time() - t4
    sweep[b] = {"time_to_first_token_s": round(ttft, 3), "output_tokens_per_s": round(sum(len(z.outputs[0].token_ids) for z in o) / dt, 1), "s_per_batch": round(dt, 3)}
res = {"name": name, "precision_mode": prec, "data": "ASK-GEC test (4,754)",
       "quality": {"precision": round(p, 4), "recall": round(r, 4), "F0.5": round(f, 4), "exact": round(ex / len(test), 4)},
       "speed": {"load_s": round(load_s, 1), "all_4754_s": round(all_s, 2),
                 "all_4754_output_tokens_per_s": round(sum(len(o.outputs[0].token_ids) for o in outs) / all_s, 1),
                 "single_request_s_mean": round(sum(lat) / len(lat), 3), "single_request_tokens_per_s": round(ltok / sum(lat), 1),
                 "batch_sweep": sweep},
       "gpu": torch.cuda.get_device_name(0)}
json.dump(res, open(os.path.join(out, f"ask_bench_{name}.json"), "w"), indent=1)
print(json.dumps(res), flush=True)

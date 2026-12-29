"""Pick the best v3 checkpoint on the held-out dev_v3.jsonl (190 error + 100 correct ASK-GEC sentences, never trained on).
Each kept adapter is run with vLLM (LoRA on the base model, greedy). Score = share of dev items answered right:
errors -> corrected sentence equals the ASK-GEC correction; correct sentences -> 'Riktig!/Correct!' or returned unchanged.
Half the requests are Norwegian, half English. Writes RUN/dev_selection.json and RUN/best.txt."""
import glob, json, os, re, sys
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
base, run, dev_path = sys.argv[1:4]
ads = sorted(glob.glob(os.path.join(run, "adapter_step*")), key=lambda p: int(p.rsplit("step", 1)[1])) + [os.path.join(run, "adapter")]
best_file = os.path.join(run, "best.txt")
try:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    HEADER = json.load(open(os.path.join(ads[-1], "norskmate_info.json")))["header"]
    dev = [json.loads(l) for l in open(dev_path, encoding="utf-8") if l.strip()]
    us = [(f"Rett feilene i denne setningen: {d['source']}" if i % 2 == 0 else f"Please fix my Norwegian: {d['source']}") for i, d in enumerate(dev)]
    prompts = [HEADER + "\n### Bruker:\n" + u + "\n### NorskMate:\n" for u in us]
    llm = LLM(model=base, dtype="bfloat16", max_model_len=1024, gpu_memory_utilization=0.85, enable_lora=True, max_lora_rank=64, max_loras=1)
    sp = SamplingParams(temperature=0.0, max_tokens=120, stop=["\n### Bruker:"])
    norm = lambda t: " ".join(t.replace("«", "").replace("»", "").replace('"', "").split())
    def right(a, d):
        m = re.search(r"(Rettet setning|Corrected sentence):\s*(.+)", a)
        if m: return norm(m.group(2)) == norm(d["correction"])
        return bool(re.match(r"\s*(Riktig|Correct)!", a)) and d["type"] == "correct"
    res = {}
    for k, a in enumerate(ads):
        outs = llm.generate(prompts, sp, lora_request=LoRARequest(os.path.basename(a), k + 1, a))
        ok = [right(o.outputs[0].text.strip(), d) for o, d in zip(outs, dev)]
        e = [x for x, d in zip(ok, dev) if d["type"] == "error"]; c = [x for x, d in zip(ok, dev) if d["type"] == "correct"]
        res[os.path.basename(a)] = {"all": round(sum(ok) / len(ok), 4), "errors_exact": round(sum(e) / len(e), 4), "correct_kept": round(sum(c) / len(c), 4)}
        print(os.path.basename(a), res[os.path.basename(a)], flush=True)
    best = max(res, key=lambda n: (res[n]["all"], n == "adapter"))
    json.dump({"scores": res, "best": best, "n_dev": len(dev)}, open(os.path.join(run, "dev_selection.json"), "w"), indent=1)
except Exception as ex:   # never block the chain: fall back to the final adapter and say so
    print(f"SELECTION FAILED ({type(ex).__name__}: {ex}); using the final adapter", flush=True)
    json.dump({"error": f"{type(ex).__name__}: {ex}", "best": "adapter"}, open(os.path.join(run, "dev_selection.json"), "w"), indent=1)
    best = "adapter"
open(best_file, "w").write(os.path.join(run, best))
print("best:", best, flush=True)

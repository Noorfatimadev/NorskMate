"""Generate tutor answers for the official ASK-GEC test split (4,754 sentences, never used for training or selection).
One model per process. Usage: python3 ask_test_gen.py NAME MODEL_PATH OUT_DIR   (1 GPU, vLLM, greedy, BF16)
Writes OUT/ask_test_NAME.jsonl with source, correction (reference), answer, hypothesis (corrected sentence; source if 'Riktig!')."""
import json, os, sys
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
from vllm import LLM, SamplingParams
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tutor_post import corrected, is_ok
name, model, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
test = [json.loads(l) for l in open("/cluster/projects/nn12345k/teams/tnn/prod_noor/nm_work/data/raw/ask-gec/test.jsonl", encoding="utf-8") if l.strip()]
HEADER = json.load(open(os.path.join(model, "norskmate_info.json")))["header"]
P = lambda s: HEADER + "\n### Bruker:\nRett feilene i denne setningen: " + s.strip() + "\n### NorskMate:\n"
llm = LLM(model=model, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.85)
outs = llm.generate([P(x["source"]) for x in test], SamplingParams(temperature=0.0, max_tokens=200, stop=["\n### Bruker:"]))
with open(os.path.join(out, f"ask_test_{name}.jsonl"), "w", encoding="utf-8") as f:
    for x, o in zip(test, outs):
        a = o.outputs[0].text.strip(); c = corrected(a)
        hyp = c if c is not None else x["source"].strip()      # 'Riktig!' or unparsable -> no change
        f.write(json.dumps({"source": x["source"].strip(), "correction": x["correction"].strip(), "answer": a, "hypothesis": hyp,
                            "format_ok": c is not None or is_ok(a)}, ensure_ascii=False) + "\n")
print(name, "done", len(test), flush=True)

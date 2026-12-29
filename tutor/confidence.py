"""Confidence rule for missed errors (v4, BF16, 1 GPU). Tuned on dev_v3.jsonl only; the benchmark is scored once with the chosen threshold.
When the tutor answers 'Riktig!/Correct!', compare the log-probability of starting with the correction prefix
('Rettet setning:' / 'Corrected sentence:') vs the OK prefix. If  lp(fix) - lp(ok) > -T  the tutor is asked again with the correction
prefix forced; the forced correction is used unless it equals the input. T is picked on dev (T = -inf means the rule is off).
Usage: python3 confidence.py MODEL DEV_JSONL OUT_DIR"""
import json, math, os, sys
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
from vllm import LLM, SamplingParams
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tutor_post import corrected, is_ok
model, dev_path, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
HEADER = json.load(open(os.path.join(model, "norskmate_info.json")))["header"]
P = lambda u: HEADER + "\n### Bruker:\n" + u + "\n### NorskMate:\n"
llm = LLM(model=model, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.85)
tok = llm.get_tokenizer()
greedy = SamplingParams(temperature=0.0, max_tokens=120, stop=["\n### Bruker:"])
one = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)

def lp_of(prompts, conts):
    full = [p + c for p, c in zip(prompts, conts)]
    outs = llm.generate(full, one); res = []
    for p, f, o in zip(prompts, full, outs):
        n = len(tok(f, add_special_tokens=False)["input_ids"]) - len(tok(p, add_special_tokens=False)["input_ids"])
        ids = o.prompt_token_ids; pl = o.prompt_logprobs
        res.append(sum(pl[i][ids[i]].logprob for i in range(len(ids) - n, len(ids))))
    return res

def run(items):
    """items: dicts with user, lang, src (sentence given), ref (expected corrected sentence; == src for correct ones)."""
    prompts = [P(x["user"]) for x in items]
    g = [o.outputs[0].text.strip() for o in llm.generate(prompts, greedy)]
    okp = ["Riktig!" if x["lang"] == "nb" else "Correct!" for x in items]
    fxp = ["Rettet setning:" if x["lang"] == "nb" else "Corrected sentence:" for x in items]
    lok, lfx = lp_of(prompts, okp), lp_of(prompts, fxp)
    forced = [o.outputs[0].text.strip().split("\n")[0].strip().strip('«»"') for o in llm.generate([p + f for p, f in zip(prompts, fxp)], greedy)]
    for x, a, a1, a2, f in zip(items, g, lok, lfx, forced):
        x.update(greedy=a, lp_ok=a1, lp_fix=a2, forced=f)
    return items

def final(x, T):
    if is_ok(x["greedy"]) and x["lp_fix"] - x["lp_ok"] > -T and x["forced"] != x["src"]:
        return x["forced"]
    c = corrected(x["greedy"])
    return x["src"] if (c is None and is_ok(x["greedy"])) else c

def acc(items, T): return sum(final(x, T) == x["ref"] for x in items) / len(items)

dev = [json.loads(l) for l in open(dev_path, encoding="utf-8") if l.strip()]
dev_items = run([dict(user=(f"Rett feilene i denne setningen: {d['source']}" if i % 2 == 0 else f"Please fix my Norwegian: {d['source']}"),
                      lang="nb" if i % 2 == 0 else "en", src=d["source"], ref=d["correction"], type=d["type"]) for i, d in enumerate(dev)])
grid = [-math.inf] + [x / 4 for x in range(0, 41)]
table = {str(T): {"all": round(acc(dev_items, T), 4),
                  "errors": round(acc([x for x in dev_items if x["type"] == "error"], T), 4),
                  "correct_kept": round(acc([x for x in dev_items if x["type"] == "correct"], T), 4)} for T in grid}
bestT = max(grid, key=lambda T: (table[str(T)]["all"], -T))   # ties -> stricter (smaller) T

B = "/cluster/projects/nn12345k/teams/tnn/tutor_benchmark"
pairs = [json.loads(l) for f in ("tutor_pairs_nob.jsonl", "tutor_pairs_nob_hard.jsonl") for l in open(os.path.join(B, f), encoding="utf-8") if l.strip()]
bench = {"correct": run([dict(user=f"Rett feilene i denne setningen: {p['incorrect']}", lang="nb", src=p["incorrect"], ref=p["correct"]) for p in pairs]),
         "keep": run([dict(user=f"Er denne setningen riktig? {p['correct']}", lang="nb", src=p["correct"], ref=p["correct"]) for p in pairs]),
         "correct_en": run([dict(user=f"Can you correct this Norwegian sentence? {p['incorrect']}", lang="en", src=p["incorrect"], ref=p["correct"]) for p in pairs[::4][:40]])}
res = {"rule": "switch 'Riktig!' to the forced correction if lp(fix) - lp(ok) > -T (tuned on dev_v3 only)",
       "chosen_T": bestT, "dev": {"off": table[str(-math.inf)], "chosen": table[str(bestT)]}, "dev_grid": table,
       "benchmark_off": {k: round(acc(v, -math.inf), 3) for k, v in bench.items()},
       "benchmark_with_rule": {k: round(acc(v, bestT), 3) for k, v in bench.items()}}
json.dump(res, open(os.path.join(out, "confidence.json"), "w"), indent=1)
with open(os.path.join(out, "confidence_items.jsonl"), "w", encoding="utf-8") as f:
    for k, v in [("dev", dev_items)] + list(bench.items()):
        for x in v: f.write(json.dumps({"set": k, **x}, ensure_ascii=False) + "\n")
print(json.dumps({k: v for k, v in res.items() if k != "dev_grid"}), flush=True)

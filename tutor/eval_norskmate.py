"""Evaluate the fine-tuned NorskMate tutor (merged model) with vLLM on 1 GPU.

 1. correction: every tutor-benchmark learner sentence (153), Norwegian request -> exact match of the corrected sentence
 2. no false alarms: the 153 correct versions -> should answer "Riktig!"
 3. English requests: the same correction task asked in English on 40 sentences
 4. explanations: "why is this wrong?" in Norwegian and English (40) -> saved for the hand check
 5. exercises, grammar questions and everyday chat (fixed list of eval prompts) -> saved for the hand check
 6. Nynorsk check: share of Norwegian answers that contain typical Nynorsk words
Outputs in OUT: summary.json, answers.jsonl, hand_check.md
"""
import json, os, re, sys
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
from vllm import LLM, SamplingParams
model, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
info = json.load(open(os.path.join(model, "norskmate_info.json")))
HEADER = info["header"]
B = "/cluster/projects/nn12345k/teams/tnn/tutor_benchmark"
pairs = [json.loads(l) for f in ("tutor_pairs_nob.jsonl", "tutor_pairs_nob_hard.jsonl") for l in open(os.path.join(B, f), encoding="utf-8") if l.strip()]
NYN = re.compile(r"\b(ikkje|eg|kva|korleis|kvifor|berre|noko|nokre|dei|vere|ein|eit|frå|heile|mykje|seier|kvar|desse|sjølv)\b", re.I)
def prompt(u): return HEADER + "\n### Bruker:\n" + u + "\n### NorskMate:\n"
llm = LLM(model=model, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.85)
greedy = SamplingParams(temperature=0.0, max_tokens=200, stop=["\n### Bruker:"])
def run(us, sp=greedy): return [o.outputs[0].text.strip() for o in llm.generate([prompt(u) for u in us], sp)]
def corrected(a):
    m = re.search(r"(Rettet setning|Corrected sentence):\s*(.+)", a)
    return m.group(2).strip() if m else a.split("\n")[0].strip()
rows, S = [], {}
# 1) correction (Norwegian request)
outs = run([f"Rett feilene i denne setningen: {p['incorrect']}" for p in pairs])
ok = [int(corrected(a) == p["correct"]) for a, p in zip(outs, pairs)]
for s in ("basic", "hard"):
    idx = [i for i, p in enumerate(pairs) if ("hard" in p["id"] or "hard" in p.get("set", "")) == (s == "hard")]
S["correction_exact_all"] = round(sum(ok) / len(ok), 3)
rows += [{"task": "correct", "input": p["incorrect"], "reference": p["correct"], "answer": a, "exact": o, "category": p["category"]} for p, a, o in zip(pairs, outs, ok)]
# 2) correct sentences should be accepted
outs = run([f"Er denne setningen riktig? {p['correct']}" for p in pairs])
acc = [int(a.lower().startswith("riktig")) for a in outs]
S["correct_sentence_accepted"] = round(sum(acc) / len(acc), 3)
rows += [{"task": "no_false_alarm", "input": p["correct"], "answer": a, "accepted": x} for p, a, x in zip(pairs, outs, acc)]
# 3) English requests
sub = pairs[::4][:40]
outs = run([f"Can you correct this Norwegian sentence? {p['incorrect']}" for p in sub])
oke = [int(corrected(a) == p["correct"]) for a, p in zip(outs, sub)]
eng = [int(bool(re.search(r"\b(the|is|sentence|Corrected)\b", a))) for a in outs]
S["english_request_correction_exact"] = round(sum(oke) / len(oke), 3); S["english_request_answered_in_english"] = round(sum(eng) / len(eng), 3)
rows += [{"task": "correct_en", "input": p["incorrect"], "reference": p["correct"], "answer": a, "exact": o} for p, a, o in zip(sub, outs, oke)]
# 4) explanations (hand check against the benchmark's rule explanations)
sub = pairs[1::4][:20]
outs_nb = run([f"Hvorfor er denne setningen feil? «{p['incorrect']}»" for p in sub])
outs_en = run([f"Why is this Norwegian sentence wrong? \"{p['incorrect']}\"" for p in sub])
rows += [{"task": "explain_nb", "input": p["incorrect"], "reference_rule": p.get("explanation", ""), "answer": a} for p, a in zip(sub, outs_nb)]
rows += [{"task": "explain_en", "input": p["incorrect"], "reference_rule": p.get("explanation", ""), "answer": a} for p, a in zip(sub, outs_en)]
# 5) exercises, grammar questions, chat (eval prompts only, not used for training)
EVAL = {"exercise": ["Gi meg en liten norskoppgave."] * 5 + ["Give me a short Norwegian exercise."] * 3,
        "grammar": ["Når bruker man «sin» og når bruker man «hans»?", "Heter det en eller ei bok?", "Hva er forskjellen på «da» og «når»?",
                    "When do I put «ikke» before the verb in Norwegian?", "What is the V2 rule in Norwegian?", "Hvorfor sier man «et hus», men «en bil»?"],
        "chat": ["Hei! Hvordan har du det i dag?", "Hva kan jeg gjøre i Oslo en regnværsdag?", "Kan du anbefale en enkel norsk middag?",
                 "Hi! Can we practise some easy Norwegian together?", "What is a good way to learn Norwegian vocabulary?"]}
warm = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=300, stop=["\n### Bruker:"], seed=1)
for task, us in EVAL.items():
    outs = run(us, warm if task == "exercise" else greedy)
    rows += [{"task": task, "input": u, "answer": a} for u, a in zip(us, outs)]
# 6) Nynorsk check on Norwegian free-text answers
nb_answers = [r["answer"] for r in rows if r["task"] in ("explain_nb", "grammar", "chat", "exercise") and not re.search(r"[A-Za-z]+ (the|is|you)\b", r["input"])]
S["nynorsk_share_in_norwegian_answers"] = round(sum(bool(NYN.search(a)) for a in nb_answers) / max(1, len(nb_answers)), 3)
S["n_pairs"] = len(pairs)
json.dump(S, open(os.path.join(out, "summary.json"), "w"), indent=1)
with open(os.path.join(out, "answers.jsonl"), "w", encoding="utf-8") as f:
    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
with open(os.path.join(out, "hand_check.md"), "w", encoding="utf-8") as f:
    f.write("# NorskMate tutor: answers for the hand check\n\n")
    for r in rows:
        if r["task"] in ("explain_nb", "explain_en", "exercise", "grammar", "chat") or (r["task"] == "correct" and rows.index(r) % 8 == 0):
            f.write(f"**[{r['task']}]** {r['input']}\n\n> {r['answer'].replace(chr(10), chr(10) + '> ')}\n\n")
            if r.get("reference_rule"): f.write(f"_Benchmark rule:_ {r['reference_rule']}\n\n")
            if r.get("reference"): f.write(f"_Reference:_ {r['reference']}\n\n")
print(json.dumps(S, indent=1))

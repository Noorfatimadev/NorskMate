"""Build the NorskMate tutor fine-tune dataset from open datasets (CPU only). v3 = v2 + the approved changes listed in the report.

Everything is cleaned against the evaluation data (D3 benchmarks, ASK-GEC test/validation, tutor
benchmark) with the same 13-gram / short-sentence rule, then converted to one chat format.
Output: OUT/train.jsonl (one {"messages": [...], "source": ...} per line), OUT/build_report.txt
"""
import bz2, glob, gzip, json, os, random, re, sys, difflib
import numpy as np
sys.path.insert(0, "/cluster/projects/nn12345k/teams/tnn/NorskMate/data")
import bench_ngrams as bn
import pandas as pd
D = sys.argv[1]; RAW = os.path.join(D, "raw"); OUT = os.path.join(D, "sft"); os.makedirs(OUT, exist_ok=True)
random.seed(7); lines = []
VER = os.environ.get("NM_VERSION", "v4")
# Typical Nynorsk words: text containing one is dropped (Bokmaal only)
NYN = re.compile(r"\b(ikkje|eg|kva|korleis|kvifor|berre|noko|nokre|dei|vere|ein|eit|eitt|frå|heile|mykje|seier|kvar|ho|då|me|desse|sjølv|òg|nynorsk)\b", re.I)
def bokmaal(t): return not NYN.search(t)
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); lines.append(s)
def hf_rev(repo):
    """Hugging Face snapshot (commit) the raw download came from, if the cache still has it."""
    for root in ("/cluster/projects/nn12345k/teams/tnn/analysis/hf_cache/hub", os.path.expanduser("~/.cache/huggingface/hub")):
        f = os.path.join(root, "datasets--" + repo.replace("/", "--"), "refs", "main")
        if os.path.exists(f): return open(f).read().strip()
    return "not in cache"
def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

# ---------- exclusion set (same as step 1)
# Blacklist = all 13-word pieces of the TEST data (pretraining benchmarks + ASK-GEC val/test)
excl = set()
for f in glob.glob("/cluster/projects/nn12345k/teams/tnn/prod_noor/decon/bench/*.npy"):
    excl |= set(np.load(f).tolist())
ask = os.path.join(RAW, "ask-gec")
val, test = jl(os.path.join(ask, "validation.jsonl")), jl(os.path.join(ask, "test.jsonl"))
tb = jl("/cluster/projects/nn12345k/teams/tnn/tutor_benchmark/tutor_pairs_nob.jsonl") + jl("/cluster/projects/nn12345k/teams/tnn/tutor_benchmark/tutor_pairs_nob_hard.jsonl")
for t in [r[k] for r in val + test for k in ("source", "correction")] + [p[k] for p in tb for k in ("incorrect", "correct")]:
    for g in bn.grams(bn.norm_words(t)):
        excl.add(bn.h64(g))
# True if the text shares no 13-word piece with the test data
def clean(text):
    return not any(bn.h64(g) in excl for g in bn.grams(bn.norm_words(text)))
def ok_msgs(msgs):
    return all(clean(m["content"]) for m in msgs)

SOURCES = [
    ("ASK-GEC", "HF ltg/ask-gec (train split only)", "ltg/ask-gec", "CC BY 4.0", "learner essays (ASK corpus), corrections by humans"),
    ("Spraakraadet Q&A", "HF hhval/norwegian_qa (Bokmaal rows)", "hhval/norwegian_qa", "Apache-2.0", "Spraakraadet 'Spraaksporsmaal og svar', collected with their permission"),
    ("Tatoeba", "downloads.tatoeba.org per_language/nob/nob_sentences.tsv.bz2", None, "CC BY 2.0 FR", "Tatoeba volunteers; exercise wrong answers made by a fixed rule"),
    ("OASST1", "HF OpenAssistant/oasst1", "OpenAssistant/oasst1", "Apache-2.0", "human volunteers; NB part machine translated with Helsinki-NLP/opus-mt-en-gmq"),
    ("Dolly-15k", "HF databricks/databricks-dolly-15k", "databricks/databricks-dolly-15k", "CC BY-SA 3.0", "Databricks employees"),
    ("Norwegian-Alpaca", "HF NbAiLab/norwegian-alpaca", "NbAiLab/norwegian-alpaca", "CC BY 4.0", "Stanford Alpaca (model-generated), translated to Bokmaal with gpt-3.5-turbo"),
]
say(f"NorskMate tutor data {VER}")
say("Content is used as in the datasets: only filtered, put into the chat format with fixed template text, and (Tatoeba) turned into exercises by a fixed rule.")
say("\n== Sources")
for name, where, repo, lic, who in SOURCES:
    say(f"- {name}: {where} | license {lic} | snapshot {hf_rev(repo) if repo else 'direct download'} | text by: {who}")
if VER in ("v3", "v4"):
    say(f"\n== Changes v2 -> {VER}")
    for c in ["1. all ASK-GEC error pairs that pass the filters (v2: 800 random); 190 kept aside in dev_v3.jsonl, not trained on",
              f"2. correct ASK-GEC sentences ('Riktig!') = ~{20 if VER == 'v4' else 35}% of the correction examples (v2: 150, v3: 35%); 100 kept aside in dev_v3.jsonl",
              "3. English requests 40% (v2: 30%)",
              "4. answers without the 'Endringer/Changes' line (a diff script adds it at inference)",
              "5. chat/general data halved for every source: OASST1-NB 50, OASST1-EN 100, Alpaca 75, Dolly 75",
              "6. best checkpoint chosen on dev_v3.jsonl (training side, not in this script)"]:
        say("  " + c)
say("")
data, dropped = [], {}
# Keep an example only if it is clean, otherwise count it as dropped
def add(msgs, source):
    if ok_msgs(msgs):
        data.append({"messages": msgs, "source": source})
    else:
        dropped[source] = dropped.get(source, 0) + 1

# ---------- 1) correct learner sentences (ASK-GEC train, already cleaned in step 1)
# PART 1: ASK-GEC (real learner sentences + teacher corrections, train split only)
ask_clean = jl(os.path.join(D, "clean", "ask_gec_train_clean.jsonl"))
# Sentences the teacher changed = errors
err = [r for r in ask_clean if r["source"].strip() != r["correction"].strip() and 3 <= len(r["source"].split()) <= 40]
# Sentences the teacher did not change = already correct
okk = [r for r in ask_clean if r["source"].strip() == r["correction"].strip() and 4 <= len(r["source"].split()) <= 30]
# Request templates; {s} = the learner's sentence
ASK_NB = ["Rett feilene i denne setningen: {s}", "Er denne setningen riktig? {s}", "Kan du rette setningen min? {s}", "Hva er feil her? {s}"]
ASK_EN = ["Can you correct this Norwegian sentence? {s}", "Is this sentence correct Norwegian? {s}", "Please fix my Norwegian: {s}"]
def changes(a, b):
    aw, bw = a.split(), b.split(); out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, aw, bw).get_opcodes():
        if op == "replace": out.append(f"«{' '.join(aw[i1:i2])}» → «{' '.join(bw[j1:j2])}»")
        elif op == "delete": out.append(f"fjern «{' '.join(aw[i1:i2])}»")
        elif op == "insert": out.append(f"legg til «{' '.join(bw[j1:j2])}»")
    return out[:6]
def changes_en(ch):
    return [c.replace("fjern", "remove").replace("legg til", "add") for c in ch]
# Keep only small fixes: >=85% similar, 1-3 edits of at most 2 words
def small_fix(a, b):
    """True if the correction only fixes errors: few, small edits (no rewrites or meaning changes)."""
    if difflib.SequenceMatcher(None, a, b).ratio() < 0.85: return False
    aw, bw = a.split(), b.split(); n = 0
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, aw, bw).get_opcodes():
        if op == "equal": continue
        n += 1
        if op == "replace":
            x, y = " ".join(aw[i1:i2]), " ".join(bw[j1:j2])
            if i2 - i1 > 2 or j2 - j1 > 2 or difflib.SequenceMatcher(None, x.lower(), y.lower()).ratio() < 0.5: return False
        elif (i2 - i1) + (j2 - j1) > 2: return False
    return 1 <= n <= 3
err = [r for r in err if small_fix(r["source"].strip(), r["correction"].strip())]
say(f"ASK-GEC: {len(err):,} corrections left after keeping only small, real error fixes")
say(f"ASK-GEC: {len(okk):,} already-correct sentences available")
if VER in ("v3", "v4"):
    # Dev set: 190 errors + 100 correct put aside, never trained on (to pick the checkpoint)
    rng = random.Random(11)
    err = sorted(err, key=lambda r: (r["source"], r["correction"])); rng.shuffle(err)
    okk = sorted(okk, key=lambda r: r["source"]); rng.shuffle(okk)
    dev = [dict(type="error", source=r["source"].strip(), correction=r["correction"].strip()) for r in err[:190]] + \
          [dict(type="correct", source=r["source"].strip(), correction=r["source"].strip()) for r in okk[:100]]
    err, okk = err[190:], okk[100:]
    with open(os.path.join(OUT, "dev_v3.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in dev)
    say(f"dev_v3.jsonl: {len(dev)} held-out examples (190 errors + 100 correct), never trained on")
# v4: correct sentences = 20% of correction examples (v3 had 35%)
SHARE = 20 if VER == "v4" else 35
N_ERR = len(err) if VER in ("v3", "v4") else min(800, len(err))
N_OK = min(len(okk), round(N_ERR * SHARE / (100 - SHARE))) if VER in ("v3", "v4") else min(150, len(okk))
# Share of Norwegian requests (rest English)
P_NB = 0.6 if VER in ("v3", "v4") else 0.7
say(f"using {N_ERR} error corrections + {N_OK} correct sentences, {int(P_NB*100)}% Norwegian / {100-int(P_NB*100)}% English requests")
# Error pair -> chat: request template -> 'Rettet setning: <teacher correction>'
for r in random.sample(err, N_ERR):
    s, c = r["source"].strip(), r["correction"].strip(); ch = changes(s, c)
    if random.random() < P_NB:
        a = f"Rettet setning: {c}" if VER in ("v3", "v4") else f"Rettet setning: {c}\n\nEndringer: " + "; ".join(ch)
        add([{"role": "user", "content": random.choice(ASK_NB).format(s=s)}, {"role": "assistant", "content": a}], "ask-gec")
    else:
        a = f"Corrected sentence: {c}" if VER in ("v3", "v4") else f"Corrected sentence: {c}\n\nChanges: " + "; ".join(changes_en(ch))
        add([{"role": "user", "content": random.choice(ASK_EN).format(s=s)}, {"role": "assistant", "content": a}], "ask-gec")
# Correct sentence -> 'Riktig! ...'
for r in random.sample(okk, N_OK):
    s = r["source"].strip()
    if random.random() < P_NB:
        add([{"role": "user", "content": random.choice(ASK_NB).format(s=s)}, {"role": "assistant", "content": "Riktig! Setningen er korrekt, det er ingen feil å rette."}], "ask-gec-correct")
    else:
        add([{"role": "user", "content": random.choice(ASK_EN).format(s=s)}, {"role": "assistant", "content": "Correct! The sentence is fine, there is nothing to fix."}], "ask-gec-correct")

# ---------- 2) grammar and usage questions (Spraakraadet Q&A, Bokmaal)
# PART 2: Spraakraadet questions + answers (Bokmaal, 80-2000 characters)
qa = pd.read_csv(glob.glob(os.path.join(RAW, "hhval__norwegian_qa", "*.csv"))[0])
qa = qa[(qa.lang_type == "nob") & qa.question.notna() & qa.answer.notna()]
qa = qa[qa.answer.str.len().between(80, 2000)]
qa = qa[qa.question.astype(str).map(bokmaal) & qa.answer.astype(str).map(bokmaal)]
say(f"Spraakraadet: {len(qa):,} Bokmaal Q&A left after removing Nynorsk")
for _, r in qa.sample(min(600, len(qa)), random_state=7).iterrows():
    add([{"role": "user", "content": str(r.question).strip()}, {"role": "assistant", "content": str(r.answer).strip()}], "sprakradet-qa")

# ---------- 3) exercises from Tatoeba sentences (fill in the missing word / put the words in order)
# PART 3: Tatoeba sentences -> small exercises (fill the gap / word order)
tat = [l.rstrip("\n").split("\t")[-1] for l in bz2.open(os.path.join(RAW, "tatoeba", "nob_sentences.tsv.bz2"), "rt", encoding="utf-8")]
tat = [s for s in tat if 4 <= len(s.split()) <= 10 and clean(s)]
for s in random.sample(tat, min(200, len(tat))):
    words = s.rstrip(".!?").split(); end = s[len(s.rstrip(".!?")):]
    if random.random() < 0.5:
        i = random.choice([k for k in range(len(words)) if len(re.sub(r"\W", "", words[k])) > 2] or [0])
        gap = " ".join(w if k != i else "___" for k, w in enumerate(words)) + end
        ex = f"Fyll inn ordet som mangler:\n\n{gap}"; ans = words[i].strip(",")
    else:
        sh = words[:]
        while sh == words and len(words) > 1: random.shuffle(sh)
        ex = "Sett ordene i riktig rekkefølge:\n\n" + " / ".join(w.strip(",") for w in sh); ans = s
    # Learner answer: 60% right, else a wrong one made by a fixed rule
    right = random.random() < 0.6
    if right:
        user_ans = ans
    elif " " not in ans:   # wrong word form: a typical learner ending mistake
        w = ans
        forms = {w + e for e in ("e", "en", "et", "er", "t")} | {w[:-1]} | {w[:-2]} 
        forms = [f for f in forms if f and f.lower() != w.lower() and len(f) > 1]
        user_ans = random.choice(forms)
    else:                   # word order mistake: two neighbouring words swapped
        ws = ans.rstrip(".!?").split(); k = random.randrange(len(ws) - 1)
        ws[k], ws[k + 1] = ws[k + 1], ws[k]
        user_ans = " ".join(ws) + ans[len(ans.rstrip(".!?")):]
    fb = "Riktig! Bra jobbet." if right else (f"Nesten! Riktig svar er: {ans}" if " " not in ans else f"Nesten, men se på ordstillingen. Riktig rekkefølge er: {ans}")
    add([{"role": "user", "content": "Gi meg en liten norskoppgave."}, {"role": "assistant", "content": ex},
         {"role": "user", "content": user_ans}, {"role": "assistant", "content": fb}], "tatoeba-exercise")

# ---------- 4) conversations: OASST1 translated to Bokmaal + English originals
# PART 4: OASST1 everyday conversations (Bokmaal part is machine-translated)
nbt = os.path.join(D, "conv", "oasst_threads_nb.jsonl")
ODD = re.compile(r"```|\bINT\.|\bdef |\bfunction\b|\bscript\b|\bpoem\b|\blyrics\b|\bSQL\b|\bpython\b", re.I)
ENG = re.compile(r"\b(the|and|you|is|are|of|to|with|that)\b", re.I)
def everyday(t): return all(len(m["content"]) < 900 and not ODD.search(m.get("content_en", m["content"])) for m in t)
def good_nb(t): return all(len(ENG.findall(m["content"])) <= 2 and len(set(m["content"].split())) > 0.4 * max(1, len(m["content"].split())) for m in t)
if os.path.exists(nbt):
    nb_ok = [t for t in jl(nbt) if everyday(t) and good_nb(t)]
    for t in (random.sample(nb_ok, min(50, len(nb_ok))) if VER in ("v3", "v4") else nb_ok):
        if not (everyday(t) and good_nb(t)): continue
        add([{"role": m["role"], "content": m["content"]} for m in t], "oasst1-nb (machine translated)")
en_threads = jl(os.path.join(D, "conv", "oasst_threads_en.jsonl"))
en_threads = [t for t in en_threads if everyday(t)]
for t in random.sample(en_threads, min(100 if VER in ("v3", "v4") else 200, len(en_threads))):
    add(t, "oasst1-en")

# ---------- 5) general instructions: MURI-IT (Norwegian), norwegian-alpaca, Dolly (English)
muri = glob.glob(os.path.join(RAW, "muri_nor", "**", "*.parquet"), recursive=True)
if muri and VER == "v1":
    m = pd.concat([pd.read_parquet(f) for f in muri])
    icol = next(c for c in m.columns if c.lower() in ("input", "instruction")); ocol = next(c for c in m.columns if c.lower() in ("output", "response"))
    m = m[m[ocol].astype(str).str.len().between(50, 2500)]
    for _, r in m.sample(min(150, len(m)), random_state=7).iterrows():
        add([{"role": "user", "content": str(r[icol]).strip()}, {"role": "assistant", "content": str(r[ocol]).strip()}], "muri-it-nor")
# PART 5: Norwegian-Alpaca (75) and Dolly (75) instructions
al = pd.read_json(os.path.join(RAW, "NbAiLab__norwegian-alpaca", "alpaca_data_cleaned_norwegian-bokmaal.json"))
al = al[al.output.astype(str).str.len().between(20, 900)]
al = al[al.output.astype(str).map(bokmaal) & al.instruction.astype(str).map(bokmaal)]
for _, r in al.sample(75 if VER in ("v3", "v4") else 150, random_state=7).iterrows():
    q = str(r.instruction).strip() + (("\n\n" + str(r.input).strip()) if str(r.input).strip() else "")
    add([{"role": "user", "content": q}, {"role": "assistant", "content": str(r.output).strip()}], "norwegian-alpaca")
do = pd.read_json(os.path.join(RAW, "databricks__databricks-dolly-15k", "databricks-dolly-15k.jsonl"), lines=True)
do = do[do.response.astype(str).str.len().between(20, 900) & do.category.isin(["open_qa", "general_qa", "brainstorming", "classification", "closed_qa"])]
for _, r in do.sample(75 if VER in ("v3", "v4") else 150, random_state=7).iterrows():
    q = str(r.instruction).strip() + (("\n\n" + str(r.context).strip()) if str(r.context).strip() else "")
    add([{"role": "user", "content": q}, {"role": "assistant", "content": str(r.response).strip()}], "dolly-15k")

# Shuffle and write train_v4.jsonl + build_report.txt
random.shuffle(data)
with open(os.path.join(OUT, f"train_{VER}.jsonl"), "w", encoding="utf-8") as f:
    f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in data)
cnt = {}
for x in data: cnt[x["source"]] = cnt.get(x["source"], 0) + 1
say(f"total examples: {len(data):,}"); say("per source: " + json.dumps(cnt, ensure_ascii=False))
say("dropped (overlap with eval data): " + json.dumps(dropped, ensure_ascii=False))
shown = set()
for x in data:
    if x["source"] not in shown:
        shown.add(x["source"]); say(f"\n--- example: {x['source']}")
        for m in x["messages"][:4]: say(f"  [{m['role']}] {m['content'][:300]}")
open(os.path.join(OUT, f"build_report_{VER}.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

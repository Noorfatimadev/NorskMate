#!/usr/bin/env python3
"""NorskMate tutor benchmark: three tests of how well a model can act as a Norwegian tutor.

1. pair      - does the model give the correct sentence a higher log-probability than the
               learner error? (summed and per-token normalised)
2. locate    - given only the incorrect sentence, is the word with the highest surprisal
               the erroneous word? (top-1 and top-2; error words come from a diff with the correction)
3. correct   - few-shot prompt "Feil: ... / Riktig: ...", greedy generation; exact match with
               the reference correction.

Usage: python eval_tutor.py MODEL_DIR PAIRS.jsonl OUT_PREFIX
"""
import json, sys, csv, difflib, re
from collections import defaultdict
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir, pairs_path, out_prefix = sys.argv[1:4]
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).to(dev).eval()
start_id = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id

SHOTS = [("Hun har bodd i Bergen i to år siden.", "Hun har bodd i Bergen i to år."),
         ("Jeg drikker ikke melk fordi jeg ikke liker det ikke.", "Jeg drikker ikke melk fordi jeg ikke liker det."),
         ("Hunden vår liker leke ute i snøen.", "Hunden vår liker å leke ute i snøen."),
         ("Han har tre søsken og to katt.", "Han har tre søsken og to katter.")]
PROMPT = "Rett feilen i setningen.\n\n" + "".join(f"Feil: {a}\nRiktig: {b}\n\n" for a, b in SHOTS)

def words(s):
    return [(m.group(), m.start(), m.end()) for m in re.finditer(r"\w+|[^\w\s]", s)]

@torch.no_grad()
def token_logprobs(text):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = [start_id] + enc["input_ids"]
    x = torch.tensor([ids], device=dev)
    lp = torch.log_softmax(model(x).logits[0, :-1].float(), -1).gather(1, x[0, 1:, None]).squeeze(1)
    return lp.tolist(), enc["offset_mapping"]

def score(text):
    lp, _ = token_logprobs(text)
    return sum(lp), len(lp)

def error_word_idx(bad, good):
    wb, wg = [w[0] for w in words(bad)], [w[0] for w in words(good)]
    idx = set()
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=wb, b=wg, autojunk=False).get_opcodes():
        if op in ("replace", "delete"):
            idx.update(range(i1, i2))
        elif op == "insert":   # missing word: the words on both sides of the gap count
            idx.update(i for i in (i1 - 1, i1) if 0 <= i < len(wb))
    return idx

def locate(bad, good):
    lp, offs = token_logprobs(bad)
    ws = words(bad)
    surpr = [0.0] * len(ws)
    for l, (s, e) in zip(lp, offs):
        for k, (_, ws_, we) in enumerate(ws):
            if s < we and e > ws_:
                surpr[k] -= l
                break
    order = sorted(range(len(ws)), key=lambda k: -surpr[k])
    err = error_word_idx(bad, good)
    return order[0] in err, bool(set(order[:2]) & err), ws[order[0]][0]

@torch.no_grad()
def correct(bad):
    ids = tok(PROMPT + f"Feil: {bad}\nRiktig:", add_special_tokens=False)["input_ids"]
    x = torch.tensor([[start_id] + ids], device=dev)
    out = model.generate(x, max_new_tokens=48, do_sample=False, pad_token_id=tok.pad_token_id or start_id)
    return tok.decode(out[0, x.shape[1]:], skip_special_tokens=True).split("\n")[0].strip()

pairs = [json.loads(l) for l in open(pairs_path, encoding="utf-8") if l.strip()]
keys = ["pair_sum", "pair_norm", "locate_top1", "locate_top2", "correct_exact"]
rows, stats = [], defaultdict(lambda: defaultdict(int))
for p in pairs:
    (lc, nc), (li, ni) = score(p["correct"]), score(p["incorrect"])
    t1, t2, top_word = locate(p["incorrect"], p["correct"])
    gen = correct(p["incorrect"])
    r = {"id": p["id"], "category": p["category"], "incorrect": p["incorrect"], "correct": p["correct"],
         "pair_sum": int(lc > li), "pair_norm": int(lc / nc > li / ni), "locate_top1": int(t1), "locate_top2": int(t2),
         "correct_exact": int(gen == p["correct"]), "most_surprising_word": top_word, "generated_correction": gen}
    rows.append(r)
    s = stats[p["category"]]; s["n"] += 1
    for k in keys: s[k] += r[k]

with open(out_prefix + "_pairs.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
n = len(rows)
summary = {"model": model_dir, "pairs_file": pairs_path, "n_pairs": n,
           **{k: round(sum(r[k] for r in rows) / n, 4) for k in keys},
           "per_category": {c: {"n": s["n"], **{k: round(s[k] / s["n"], 3) for k in keys}} for c, s in sorted(stats.items())}}
json.dump(summary, open(out_prefix + "_summary.json", "w"), indent=2, ensure_ascii=False)
print(f"{'category':28s} {'n':>3s} " + " ".join(f"{k:>13s}" for k in keys))
for c, v in summary["per_category"].items():
    print(f"{c:28s} {v['n']:3d} " + " ".join(f"{v[k]:13.3f}" for k in keys))
print(f"{'ALL':28s} {n:3d} " + " ".join(f"{summary[k]:13.3f}" for k in keys))

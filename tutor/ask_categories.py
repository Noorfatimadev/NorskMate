"""Error categories from ASK-GEC itself (real learner sentences, teacher corrections). CPU only.
Each teacher edit (word-level alignment source -> correction) gets a category by a fixed rule; model edits get the same rule.
Per category: precision, recall, F0.5 (edit level, like ERRANT per-type scores) + 1,000x sentence-bootstrap 95% CI, for v2 and v4.
Categories (rule-based, no text written by anyone):
  word_order      : the edit region holds the same words in a different order
  punct_case      : only punctuation or upper/lower case differs
  word_ending     : one word -> one word, same beginning (>= 3 shared letters), different ending (inflection: noun/adjective/verb endings)
  spelling        : one word -> one word, very similar letters (similarity >= 0.75) but not only the ending
  missing_word    : words added by the teacher
  extra_word      : words removed by the teacher
  determiner      : one determiner/article -> another (en/ei/et, den/det/de, min/mitt/mi/mine, ...): mostly gender/number
  preposition     : one preposition -> another (i/på/til/med/...)
  word_choice     : one word -> a different word
  multi_word      : larger rewrites (several words replaced)
Usage: python3 ask_categories.py  -> eval/analysis/ask_categories.json (+ used by analysis.py)"""
import difflib, json, os, random, string
D = "/cluster/projects/nn12345k/teams/tnn/prod_noor/nm_work"
P = set(string.punctuation) | {"«", "»", "–", "—", "…"}
DET = {"en", "ei", "et", "den", "det", "de", "denne", "dette", "disse", "min", "mi", "mitt", "mine", "din", "di", "ditt", "dine",
       "sin", "si", "sitt", "sine", "vår", "vårt", "våre", "hans", "hennes", "deres", "noen", "noe", "ingen", "intet", "all", "alt", "alle"}
PREP = {"i", "på", "til", "med", "av", "for", "fra", "om", "ved", "hos", "under", "over", "etter", "mot", "uten", "mellom", "gjennom", "blant", "rundt", "bak", "foran"}
def strip_p(w): return "".join(ch for ch in w if ch not in P).lower()
def cat(a_seg, b_seg):
    if a_seg and b_seg and sorted(strip_p(w) for w in a_seg) == sorted(strip_p(w) for w in b_seg) and len(a_seg) == len(b_seg) > 1 \
       and [strip_p(w) for w in a_seg] != [strip_p(w) for w in b_seg]:
        return "word_order"
    if [strip_p(w) for w in a_seg] == [strip_p(w) for w in b_seg] and (a_seg or b_seg) and len(a_seg) == len(b_seg):
        return "punct_case"
    if not a_seg: return "missing_word"
    if not b_seg: return "extra_word"
    if len(a_seg) == 1 and len(b_seg) == 1:
        x, y = strip_p(a_seg[0]), strip_p(b_seg[0])
        if x in DET and y in DET: return "determiner"
        if x in PREP and y in PREP: return "preposition"
        k = 0
        while k < min(len(x), len(y)) and x[k] == y[k]: k += 1
        if k >= 3 and (k >= len(x) - 3 or k >= len(y) - 3): return "word_ending"
        if difflib.SequenceMatcher(None, x, y).ratio() >= 0.75: return "spelling"
        return "word_choice"
    return "multi_word"
def edits(a, b):
    """Word-level edits; adjacent delete+insert of the same words are merged into one word-order edit."""
    aw, bw = a.split(), b.split(); out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, aw, bw, autojunk=False).get_opcodes():
        if op != "equal": out.append((i1, i2, " ".join(bw[j1:j2]), cat(aw[i1:i2], bw[j1:j2])))
    # pure reordering spread over several opcodes -> one word_order edit over the changed window
    p = 0
    while p < min(len(aw), len(bw)) and aw[p] == bw[p]: p += 1
    s = 0
    while s < min(len(aw), len(bw)) - p and aw[-1 - s] == bw[-1 - s]: s += 1
    am, bm = aw[p:len(aw) - s], bw[p:len(bw) - s]
    if len(out) > 1 and am and sorted(strip_p(w) for w in am) == sorted(strip_p(w) for w in bm):
        return [(p, len(aw) - s, " ".join(bm), "word_order")]
    return out
CATS = ["word_order", "word_ending", "determiner", "preposition", "spelling", "missing_word", "extra_word", "word_choice", "punct_case", "multi_word"]
def f05(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 1.0; r = tp / (tp + fn) if tp + fn else 1.0
    return p, r, (1.25 * p * r / (0.25 * p + r) if p + r else 0.0)
def run():
    R = random.Random(29); NB = 1000; out = {}
    for v in ("v2", "v4"):
        rows = [json.loads(l) for l in open(os.path.join(D, "eval", "ask_test", f"ask_test_{v}.jsonl"), encoding="utf-8")]
        per = []   # per sentence: {cat: [tp, fp, fn]}
        for x in rows:
            g = {e[:3]: e[3] for e in edits(x["source"], x["correction"])}
            h = {e[:3]: e[3] for e in edits(x["source"], x["hypothesis"])}
            c = {k: [0, 0, 0] for k in CATS}
            for e, k in g.items(): c[k][0 if e in h else 2] += 1
            for e, k in h.items():
                if e not in g: c[k][1] += 1
            per.append(c)
        n = len(rows); idx = [[R.randrange(n) for _ in range(n)] for _ in range(NB)]
        def score(k, ids):
            tp = sum(per[i][k][0] for i in ids); fp = sum(per[i][k][1] for i in ids); fn = sum(per[i][k][2] for i in ids)
            return f05(tp, fp, fn), tp, fp, fn
        out[v] = {}
        for k in CATS:
            (p, r, f), tp, fp, fn = score(k, range(n))
            bs = sorted(score(k, ids)[0][2] for ids in idx)
            out[v][k] = {"teacher_edits": tp + fn, "model_edits": tp + fp, "correct_edits": tp, "precision": round(p, 3), "recall": round(r, 3),
                         "F0.5": round(f, 3), "F0.5_95CI": [round(bs[25], 3), round(bs[974], 3)]}
    return out
if __name__ == "__main__":
    o = run(); os.makedirs(os.path.join(D, "eval", "analysis"), exist_ok=True)
    json.dump(o, open(os.path.join(D, "eval", "analysis", "ask_categories.json"), "w"), indent=1)
    for k in CATS: print(k, o["v2"][k]["teacher_edits"], o["v2"][k]["F0.5"], o["v4"][k]["F0.5"], o["v4"][k]["F0.5_95CI"])

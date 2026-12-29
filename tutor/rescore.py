"""Re-score an eval folder (answers.jsonl) with the v3 answer rule: a correct sentence counts as accepted when the
tutor says 'Riktig!/Correct!' OR returns it unchanged. Also builds the 'Endringer' line from a word diff (as at inference).
Writes EVAL/rescored.json. Usage: python3 rescore.py EVAL_DIR [EVAL_DIR ...]"""
import difflib, json, os, re, sys
norm = lambda t: " ".join((t or "").replace("«", "").replace("»", "").replace('"', "").split())
def corrected(a):
    m = re.search(r"(Rettet setning|Corrected sentence):\s*(.+)", a or "")
    return norm(m.group(2)) if m else None
def endringer(a, b):
    aw, bw = a.split(), b.split(); out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, aw, bw).get_opcodes():
        if op == "replace": out.append(f"«{' '.join(aw[i1:i2])}» → «{' '.join(bw[j1:j2])}»")
        elif op == "delete": out.append(f"fjern «{' '.join(aw[i1:i2])}»")
        elif op == "insert": out.append(f"legg til «{' '.join(bw[j1:j2])}»")
    return out
for ev in sys.argv[1:]:
    rows = [json.loads(l) for l in open(os.path.join(ev, "answers.jsonl"), encoding="utf-8") if l.strip()]
    nfa = [r for r in rows if r["task"] == "no_false_alarm"]
    acc = [bool(re.match(r"\s*(Riktig|Correct)!", r["answer"])) or corrected(r["answer"]) == norm(r["input"]) for r in nfa]
    cor = [r for r in rows if r["task"] == "correct"]; en = [r for r in rows if r["task"] == "correct_en"]
    noop = sum(1 for r in cor if re.search(r"«([^»]+)» → «\1»", r["answer"]))
    ex = [{"input": r["input"], "corrected": corrected(r["answer"]), "Endringer (diff)": endringer(r["input"], corrected(r["answer"]) or r["input"])} for r in cor[:5]]
    out = {"correction_exact": round(sum(bool(r.get("exact")) for r in cor) / len(cor), 3),
           "correct_sentence_accepted (Riktig or unchanged)": round(sum(acc) / len(acc), 3),
           "correct_sentence_accepted (only Riktig, old rule)": round(sum(bool(re.match(r"\s*(Riktig|Correct)!", r["answer"])) for r in nfa) / len(nfa), 3),
           "english_request_correction_exact": round(sum(bool(r.get("exact")) for r in en) / max(1, len(en)), 3),
           "model_written_noop_changes": noop, "n": {"correct": len(cor), "no_false_alarm": len(nfa), "correct_en": len(en)},
           "diff_examples": ex}
    json.dump(out, open(os.path.join(ev, "rescored.json"), "w"), indent=1, ensure_ascii=False)
    print(ev, json.dumps({k: v for k, v in out.items() if k != "diff_examples"}), flush=True)

"""NorskMate tutor post-processing (used at inference, in the demo and for re-scoring).
The model writes only 'Rettet setning: X' / 'Corrected sentence: X' or 'Riktig! ...' / 'Correct! ...'.
This code adds the change list from a word diff, and shows moved words as one word-order change."""
import difflib, re

def corrected(answer):
    m = re.search(r"(Rettet setning|Corrected sentence):\s*(.+)", answer or "")
    return m.group(2).strip().strip('«»"') if m else None

def is_ok(answer):
    return bool(re.match(r"\s*(Riktig|Correct)!", answer or ""))

def changes(a, b, lang="nb"):
    """Word-level changes from sentence a to b. A pure reordering is reported once as word order."""
    aw, bw = a.split(), b.split()
    p = 0
    while p < min(len(aw), len(bw)) and aw[p] == bw[p]: p += 1
    s = 0
    while s < min(len(aw), len(bw)) - p and aw[-1 - s] == bw[-1 - s]: s += 1
    am, bm = aw[p:len(aw) - s], bw[p:len(bw) - s]
    WO, ADD, DEL = ("Ordstilling", "legg til", "fjern") if lang == "nb" else ("Word order", "add", "remove")
    if am and sorted(w.lower().strip(".,!?") for w in am) == sorted(w.lower().strip(".,!?") for w in bm):
        return [f"{WO}: «{' '.join(am)}» → «{' '.join(bm)}»"]
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, aw, bw).get_opcodes():
        if op == "replace": out.append(f"«{' '.join(aw[i1:i2])}» → «{' '.join(bw[j1:j2])}»")
        elif op == "delete": out.append(f"{DEL} «{' '.join(aw[i1:i2])}»")
        elif op == "insert": out.append(f"{ADD} «{' '.join(bw[j1:j2])}»")
    return out

def present(user_sentence, answer, lang="nb"):
    """Final text shown to the learner."""
    c = corrected(answer)
    if c is None or is_ok(answer) or c == user_sentence.strip():
        return "Riktig! Setningen er korrekt." if lang == "nb" else "Correct! The sentence is fine."
    head = "Rettet setning" if lang == "nb" else "Corrected sentence"
    tail = "Endringer" if lang == "nb" else "Changes"
    return f"{head}: {c}\n\n{tail}: " + "; ".join(changes(user_sentence.strip(), c, lang))

if __name__ == "__main__":
    for a, b in [("I går jeg spiste fisk til middag.", "I går spiste jeg fisk til middag."),
                 ("Vi ikke har tid nå.", "Vi har ikke tid nå."),
                 ("Jeg liker den rød bilen.", "Jeg liker den røde bilen."),
                 ("Han skrev en brev.", "Han skrev et brev."),
                 ("Jeg vet ikke hvor bor han.", "Jeg vet ikke hvor han bor.")]:
        print(a, "->", changes(a, b))

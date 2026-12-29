"""NorskMate pre-training corpus builder (D3).

Streams one HPLT 4.0 shard (JSON lines on stdin, already decompressed) and writes:
  OUT_DIR/LANG/NAME.jsonl.zst      all kept documents  (mixture A pool)
  OUT_DIR/LANG/NAME.edu.jsonl.zst  kept Norwegian documents that pass the educational filter
                                    (used to up-weight educational data in mixtures B1/B2)
  OUT_DIR/stats/LANG__NAME.json    counts per filtering step + contamination examples

Steps per document
  1. parse / basic sanity        (drop unparsable, empty or < MIN_CHARS characters)
  2. random sampling             (English only: keep with probability SAMPLE_RATE, deterministic on doc id)
  3. benchmark decontamination   (drop if any normalized word 13-gram, or a whole short benchmark
                                  sentence, matches the benchmark n-gram set from bench_ngrams.py)
  4. educational flag            (bsc-edu >= EDU_BSC  or  propella-4b educational_value in EDU_PROPELLA)

HPLT 4.0 'clean' is already language-identified, filtered (filter == keep) and deduplicated
(cluster_size gives the number of near-duplicates removed), so we do not re-run those steps.

Usage: zstd -dc SHARD | python3 build_corpus.py LANG NAME OUT_DIR BENCH_NGRAMS.npy NCPU
Env:   SAMPLE_RATE (default 1.0), SEED, MIN_CHARS, EDU_BSC, EDU_PROPELLA
"""
import collections
import hashlib
import json
import os
import re
import subprocess
import sys
from multiprocessing import Pool

import numpy as np

N = int(os.environ.get("NGRAM_N", 13))
MIN_WORDS = int(os.environ.get("NGRAM_MIN", 8))
MIN_CHARS = int(os.environ.get("MIN_CHARS", 200))
SAMPLE_RATE = float(os.environ.get("SAMPLE_RATE", 1.0))
SEED = os.environ.get("SEED", "norskmate")
EDU_BSC = float(os.environ.get("EDU_BSC", 2.5))
EDU_PROPELLA = set(os.environ.get("EDU_PROPELLA", "high").split(","))
WORD = re.compile(r"\w+", re.UNICODE)
SENT = re.compile(r"(?<=[.!?])\s+|\n+")

BENCH = None
LANG = None


def h64(s):
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little", signed=True)


def keep_sample(doc_id):
    if SAMPLE_RATE >= 1.0:
        return True
    x = int.from_bytes(hashlib.blake2b((SEED + str(doc_id)).encode(), digest_size=8).digest(), "little")
    return x / 2**64 < SAMPLE_RATE


def contaminated(text):
    """Return the first matching benchmark n-gram (string) or None."""
    words = WORD.findall(text.lower())
    for i in range(len(words) - N + 1):
        g = " ".join(words[i:i + N])
        if h64(g) in BENCH:
            return g
    # short benchmark items (e.g. NoCoLA sentences) are stored as whole sentences
    for sent in SENT.split(text):
        w = WORD.findall(sent.lower())
        if MIN_WORDS <= len(w) < N:
            g = " ".join(w)
            if h64(g) in BENCH:
                return g
    return None


def is_edu(d):
    try:
        if d.get("bsc-edu") is not None and float(d["bsc-edu"]) >= EDU_BSC:
            return True
    except (TypeError, ValueError):
        pass
    p = d.get("propella-4b") or {}
    return isinstance(p, dict) and p.get("educational_value") in EDU_PROPELLA


def init(bench_path, lang):
    global BENCH, LANG
    BENCH = set(np.load(bench_path).tolist()) if bench_path != "none" else set()
    LANG = lang


def work(lines):
    c = collections.Counter()
    out, edu, examples = [], [], []
    for line in lines:
        c["docs_in"] += 1
        try:
            d = json.loads(line)
        except Exception:
            c["drop_unparsable"] += 1
            continue
        text = d.get("text") or ""
        if len(text) < MIN_CHARS:
            c["drop_short"] += 1
            continue
        if not keep_sample(d.get("id")):
            c["drop_sampling"] += 1
            continue
        g = contaminated(text)
        if g is not None:
            c["drop_contaminated"] += 1
            c["chars_contaminated"] += len(text)
            if len(examples) < 5:
                examples.append({"id": d.get("id"), "match": g[:200]})
            continue
        rec = {"id": d.get("id"), "lang": LANG, "text": text,
               "bsc_edu": d.get("bsc-edu"), "finepdfs_edu": d.get("finepdfs-edu"),
               "propella_edu": (d.get("propella-4b") or {}).get("educational_value")
               if isinstance(d.get("propella-4b"), dict) else None}
        s = json.dumps(rec, ensure_ascii=False)
        out.append(s)
        c["docs_kept"] += 1
        c["chars_kept"] += len(text)
        if LANG != "eng_Latn" and is_edu(d):
            edu.append(s)
            c["docs_edu"] += 1
            c["chars_edu"] += len(text)
    return c, out, edu, examples


def chunks(stream, n=500):
    buf = []
    for line in stream:
        buf.append(line)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf


def zwriter(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return subprocess.Popen(["zstd", "-q", "-f", "-T4", "-o", path], stdin=subprocess.PIPE)


def main():
    lang, name, out_dir, bench, ncpu = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
    main_w = zwriter(os.path.join(out_dir, lang, name + ".jsonl.zst"))
    edu_w = zwriter(os.path.join(out_dir, lang, name + ".edu.jsonl.zst")) if lang != "eng_Latn" else None
    total, examples = collections.Counter(), []
    with Pool(ncpu, initializer=init, initargs=(bench, lang)) as pool:
        for k, (c, out, edu, ex) in enumerate(pool.imap(work, chunks(sys.stdin.buffer), chunksize=4)):
            total.update(c)
            if out:
                main_w.stdin.write(("\n".join(out) + "\n").encode("utf-8"))
            if edu and edu_w:
                edu_w.stdin.write(("\n".join(edu) + "\n").encode("utf-8"))
            if len(examples) < 20:
                examples.extend(ex[: 20 - len(examples)])
            if k % 2000 == 0:
                print(name, dict(total), flush=True)
    for w in (main_w, edu_w):
        if w:
            w.stdin.close()
            w.wait()
    stats = dict(lang=lang, name=name, sample_rate=SAMPLE_RATE, min_chars=MIN_CHARS, ngram_n=N,
                 edu_rule=f"bsc-edu>={EDU_BSC} or propella educational_value in {sorted(EDU_PROPELLA)}",
                 counts=dict(total), contamination_examples=examples)
    os.makedirs(os.path.join(out_dir, "stats"), exist_ok=True)
    json.dump(stats, open(os.path.join(out_dir, "stats", f"{lang}__{name}.json"), "w"), indent=1, ensure_ascii=False)
    print("DONE", name, dict(total), flush=True)


if __name__ == "__main__":
    main()

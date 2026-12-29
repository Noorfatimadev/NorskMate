"""Draw the ~10B-word training subset (README "Training Data", issue #9) from the decontaminated pool.

Deterministic random sampling per shard: a document is kept iff blake2b(SEED + id) / 2^64 < rate.
Reads  POOL/LANG/NAME.jsonl.zst, writes  OUT/LANG/NAME.jsonl.zst (train), OUT/LANG/NAME.valid.jsonl.zst
(held-out validation: sampled docs whose second hash < VAL_RATE, default 0.0005) and OUT/stats/LANG__NAME.json
(documents, words = whitespace-separated tokens, characters).

Usage: python3 make_subset.py POOL OUT LANG NAME RATE
"""
import hashlib
import json
import os
import subprocess
import sys

pool, out, lang, name, rate = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5])
SEED = os.environ.get("SEED", "norskmate-train10B")
VAL_RATE = float(os.environ.get("VAL_RATE", 0.0005))
os.makedirs(os.path.join(out, lang), exist_ok=True)
os.makedirs(os.path.join(out, "stats"), exist_ok=True)
src = subprocess.Popen(["zstd", "-dc", os.path.join(pool, lang, name + ".jsonl.zst")], stdout=subprocess.PIPE)
dst = subprocess.Popen(["zstd", "-q", "-f", "-T4", "-o", os.path.join(out, lang, name + ".jsonl.zst")],
                       stdin=subprocess.PIPE)
val = subprocess.Popen(["zstd", "-q", "-f", "-o", os.path.join(out, lang, name + ".valid.jsonl.zst")],
                       stdin=subprocess.PIPE)
c = dict(docs_in=0, docs=0, words=0, chars=0, valid_docs=0, valid_words=0)
for line in src.stdout:
    c["docs_in"] += 1
    d = json.loads(line)
    x = int.from_bytes(hashlib.blake2b((SEED + str(d["id"])).encode(), digest_size=8).digest(), "little")
    if x / 2**64 >= rate:
        continue
    v = int.from_bytes(hashlib.blake2b(("valid" + str(d["id"])).encode(), digest_size=8).digest(), "little")
    if v / 2**64 < VAL_RATE:
        val.stdin.write(line)
        c["valid_docs"] += 1
        c["valid_words"] += len(d["text"].split())
        continue
    dst.stdin.write(line)
    c["docs"] += 1
    c["words"] += len(d["text"].split())
    c["chars"] += len(d["text"])
for w in (dst, val):
    w.stdin.close()
    w.wait()
src.wait()
json.dump(dict(lang=lang, name=name, rate=rate, seed=SEED, **c),
          open(os.path.join(out, "stats", f"{lang}__{name}.json"), "w"), indent=1)
print("DONE", lang, name, c, flush=True)

"""Build a set of hashed n-grams from evaluation benchmarks (for decontaminating pre-training data).

Reads every parquet/json/jsonl/csv file of the given Hugging Face hub-cache dataset folders
(e.g. hf_cache/hub/datasets--ltg--nocola), collects all string fields, normalizes them and stores
64-bit hashes of word n-grams.

* texts with >= N words  -> all N-grams (default N=13, the usual decontamination setting)
* texts with MIN..N-1 words -> the whole text as one "gram" (catches short NoCoLA sentences)
* shorter texts are ignored (too generic, e.g. answer options like "Oslo")

Usage: python3 bench_ngrams.py OUT.npy DATASET_DIR [DATASET_DIR ...]
"""
import glob
import json
import os
import re
import sys
import hashlib

import numpy as np

N = int(os.environ.get("NGRAM_N", 13))
MIN_WORDS = int(os.environ.get("NGRAM_MIN", 8))
LANG_FILTER = re.compile(os.environ.get("LANG_FILTER", r"nob|nno|nor|eng|english|norw"), re.I)
WORD = re.compile(r"\w+", re.UNICODE)


def norm_words(text):
    return WORD.findall(text.lower())


def h64(s):
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little", signed=True)


def grams(words):
    if len(words) >= N:
        return [" ".join(words[i:i + N]) for i in range(len(words) - N + 1)]
    if len(words) >= MIN_WORDS:
        return [" ".join(words)]
    return []


def iter_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from iter_strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from iter_strings(v)
    elif hasattr(obj, "tolist"):
        yield from iter_strings(obj.tolist())


def iter_records(path):
    if path.endswith(".parquet"):
        import pandas as pd
        for rec in pd.read_parquet(path).to_dict("records"):
            yield rec
    elif path.endswith(".jsonl") or path.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            head = f.read(1)
            f.seek(0)
            if head == "[":
                yield from json.load(f)
            else:
                for line in f:
                    line = line.strip()
                    if line:
                        yield json.loads(line)
    elif path.endswith(".csv") or path.endswith(".tsv"):
        import pandas as pd
        for rec in pd.read_csv(path, sep="\t" if path.endswith(".tsv") else ",").to_dict("records"):
            yield rec


def main():
    out, dirs = sys.argv[1], sys.argv[2:]
    hashes, report = set(), {}
    for d in dirs:
        files = [p for p in glob.glob(os.path.join(d, "**", "*"), recursive=True)
                 if os.path.isfile(p) and p.endswith((".parquet", ".jsonl", ".json", ".csv", ".tsv"))]
        # multilingual benchmarks (e.g. belebele): keep only Norwegian/English files
        if "belebele" in d.lower():
            files = [p for p in files if LANG_FILTER.search(os.path.basename(p)) or LANG_FILTER.search(os.path.dirname(p).split(os.sep)[-1])]
        n_texts = n_grams = 0
        for p in files:
            try:
                for rec in iter_records(p):
                    for s in iter_strings(rec):
                        g = grams(norm_words(s))
                        if g:
                            n_texts += 1
                            n_grams += len(g)
                            hashes.update(h64(x) for x in g)
            except Exception as e:  # unreadable metadata files etc.
                print("skip", p, type(e).__name__, file=sys.stderr)
        report[os.path.basename(d.rstrip("/"))] = dict(files=len(files), texts=n_texts, ngrams=n_grams)
        print(os.path.basename(d.rstrip("/")), report[os.path.basename(d.rstrip("/"))], flush=True)
    arr = np.array(sorted(hashes), dtype=np.int64)
    np.save(out, arr)
    json.dump(dict(n=N, min_words=MIN_WORDS, unique_hashes=len(arr), datasets=report),
              open(os.path.splitext(out)[0] + ".json", "w"), indent=1)
    print("saved", len(arr), "unique n-gram hashes ->", out)


if __name__ == "__main__":
    main()

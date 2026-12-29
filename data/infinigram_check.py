"""Benchmark contamination check against web-scale corpora with the infini-gram mini API.

Follows the infini-gram mini paper's definition: a benchmark item is considered *contaminated*
if >= 80% of its 50-character substrings occur in the indexed corpus. HPLT is built from Common
Crawl / Internet Archive crawls, so an item that appears in a Common Crawl index is at risk of
also being in our pre-training data.

For each benchmark folder (Hugging Face hub cache layout) we sample up to K items, split each
into non-overlapping 50-char windows (to limit API calls), query their counts and report the
share of items whose windows are >= 80% found.

Usage: python3 infinigram_check.py OUT.json K DATASET_DIR [DATASET_DIR ...]
Env:   INDEX (default v2_dclm_all), FIELD_HINT (regex of column names to use)
"""
import glob
import json
import os
import random
import re
import sys
import time
import urllib.request

API = "https://api.infini-gram-mini.io/"
INDEX = os.environ.get("INDEX", "v2_dclm_all")
WIN = 50
FIELD_HINT = re.compile(os.environ.get("FIELD_HINT", r"sentence|text|passage|question|context|good|correct|premise"), re.I)
LANG_FILTER = re.compile(r"nob|nno|nor", re.I)


def count(q, tries=4):
    body = json.dumps({"index": INDEX, "query_type": "count", "query": q}).encode()
    for t in range(tries):
        try:
            req = urllib.request.Request(API, data=body, headers={"Content-Type": "application/json"})
            r = json.loads(urllib.request.urlopen(req, timeout=60).read())
            if "error" not in r:
                return int(r["count"])
        except Exception:
            pass
        time.sleep(2 * (t + 1))
    return None


def items(d):
    import pandas as pd
    files = [p for p in glob.glob(os.path.join(d, "**", "*.parquet"), recursive=True)]
    if "belebele" in d.lower():
        files = [p for p in files if LANG_FILTER.search(os.path.basename(p))]
    out = []
    for p in files:
        df = pd.read_parquet(p)
        cols = [c for c in df.columns if FIELD_HINT.search(c)]
        for c in cols:
            out += [s for s in df[c].tolist() if isinstance(s, str) and len(s) >= WIN]
    return sorted(set(out))


def main():
    out, k, dirs = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    random.seed(0)
    report = {"index": INDEX, "window_chars": WIN, "threshold": 0.8, "datasets": {}}
    for d in dirs:
        name = os.path.basename(d.rstrip("/")).replace("datasets--", "")
        its = items(d)
        sample = random.sample(its, min(k, len(its)))
        dirty, scored, examples = 0, 0, []
        for s in sample:
            wins = [s[i:i + WIN] for i in range(0, len(s) - WIN + 1, WIN)]
            cs = [count(w) for w in wins]
            cs = [c for c in cs if c is not None]
            if not cs:
                continue
            scored += 1
            frac = sum(1 for c in cs if c > 0) / len(cs)
            if frac >= 0.8:
                dirty += 1
                if len(examples) < 5:
                    examples.append(s[:200])
        report["datasets"][name] = dict(items_total=len(its), sampled=len(sample), scored=scored,
                                        contaminated=dirty, rate=(dirty / scored if scored else None),
                                        examples=examples)
        print(name, report["datasets"][name]["rate"], f"({dirty}/{scored})", flush=True)
        json.dump(report, open(out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()

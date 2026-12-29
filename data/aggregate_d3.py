"""Summarize the D3 corpus build: per-language counts after each step + token estimates.

Token estimates use the measured characters-per-token ratio of our 32k tokenizer
(analysis/data_inventory: hplt stats with nob_eng_bpe_32k) per language.

Usage: python3 aggregate_d3.py CORPUS_DIR [STATS_32K_DIR] > d3_counts.md
"""
import collections
import glob
import json
import os
import sys

corpus = sys.argv[1]
ref = sys.argv[2] if len(sys.argv) > 2 else "/cluster/projects/nn12345k/teams/tnn/analysis/stats_nobeng32k"

# chars per token per language from the earlier full inventory
cpt = {}
acc = collections.defaultdict(lambda: [0, 0])
for f in glob.glob(os.path.join(ref, "*.json")):
    lang = os.path.basename(f).split("__")[0]
    d = json.load(open(f))
    acc[lang][0] += d.get("chars", 0)
    acc[lang][1] += d.get("tokens", 0)
for lang, (c, t) in acc.items():
    if t:
        cpt[lang] = c / t

tot = collections.defaultdict(collections.Counter)
shards = collections.Counter()
examples = []
for f in sorted(glob.glob(os.path.join(corpus, "stats", "*.json"))):
    s = json.load(open(f))
    tot[s["lang"]].update(s["counts"])
    shards[s["lang"]] += 1
    examples += [dict(lang=s["lang"], shard=s["name"], **e) for e in s.get("contamination_examples", [])[:2]]

rows = []
print("| Language | Shards | Docs in | Dropped (short) | Dropped (sampling) | Dropped (benchmark overlap) | Docs kept | Est. tokens kept | Edu docs | Est. edu tokens |")
print("|---|---|---|---|---|---|---|---|---|---|")
G = collections.Counter()
for lang in sorted(tot):
    c = tot[lang]
    r = cpt.get(lang, 3.5)
    tk, te = c["chars_kept"] / r, c["chars_edu"] / r
    G.update(dict(docs_in=c["docs_in"], kept=c["docs_kept"], tok=tk, edu=c["docs_edu"], tedu=te))
    print(f"| {lang} | {shards[lang]} | {c['docs_in']:,} | {c['drop_short']:,} | {c['drop_sampling']:,} | "
          f"{c['drop_contaminated']:,} | {c['docs_kept']:,} | {tk/1e9:.2f}B | {c['docs_edu']:,} | {te/1e9:.2f}B |")
print(f"| **total** | {sum(shards.values())} | {G['docs_in']:,} | | | | {G['kept']:,} | {G['tok']/1e9:.2f}B | {G['edu']:,} | {G['tedu']/1e9:.2f}B |")
print()
print("chars/token used:", {k: round(v, 2) for k, v in cpt.items()})
print()
print("Example benchmark matches (first per shard):")
for e in examples[:15]:
    print(f"- {e['lang']}/{e['shard']} doc {e['id']}: \"{e['match'][:120]}\"")

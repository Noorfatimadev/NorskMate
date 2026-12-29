"""Plot the token distribution over educational-quality scores per language (D3, Part A).

Input: per-shard inventory stats (analysis/stats_nobeng32k/*.json, key 'ht' = tokens per 'signal|score' bin).
Output: results/edu_distributions.png
Usage: python3 plot_edu.py STATS_DIR OUT.png
"""
import collections
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

stats, out = sys.argv[1], sys.argv[2]
agg = collections.defaultdict(collections.Counter)
tot = collections.Counter()
for f in glob.glob(os.path.join(stats, "*.json")):
    lang = os.path.basename(f).split("__")[0]
    d = json.load(open(f))
    tot[lang] += d["tokens"]
    agg[lang].update(d["ht"])

langs = [l for l in ["nob_Latn", "nno_Latn", "eng_Latn"] if l in tot]
names = {"nob_Latn": "Bokmål", "nno_Latn": "Nynorsk", "eng_Latn": "English (2 WDS-10 files)"}
colors = {"nob_Latn": "#1f6feb", "nno_Latn": "#2da44e", "eng_Latn": "#bf8700"}
signals = [("bsc-edu", "bsc-edu (0–5)"), ("finepdfs-edu", "finepdfs-edu (0–5)"), ("jql_gemma_sf_b", "JQL gemma (0–5)")]
fig, axes = plt.subplots(1, 4, figsize=(20, 4.2))
for ax, (sig, title) in zip(axes, signals):
    for lang in langs:
        pts = sorted((float(k.split("|")[1]), v) for k, v in agg[lang].items()
                     if k.startswith(sig + "|") and k.split("|")[1] != "None")
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [100 * p[1] / tot[lang] for p in pts]
        ax.plot(xs, ys, label=names[lang], color=colors[lang])
    ax.axvline(2.5, color="grey", ls="--", lw=1)
    ax.set_title(title)
    ax.set_xlabel("score (bins of 0.1)")
    ax.set_ylabel("% of tokens")
    ax.legend(fontsize=8)
cats = ["none", "minimal", "basic", "moderate", "high"]
w = 0.8 / max(1, len(langs))
for j, lang in enumerate(langs):
    vals = [100 * agg[lang].get(f"propella_edu|{c}", 0) / tot[lang] for c in cats]
    if sum(vals) == 0:
        continue
    axes[3].bar([i + j * w for i in range(len(cats))], vals, width=w, label=names[lang], color=colors[lang])
axes[3].set_xticks([i + w / 2 for i in range(len(cats))])
axes[3].set_xticklabels(cats)
axes[3].set_title("propella-4b educational value")
axes[3].set_ylabel("% of tokens")
axes[3].legend(fontsize=8)
fig.suptitle("HPLT 4.0 token distribution over quality signals (dashed line: edu threshold 2.5 used for the B1/B2 subset)")
fig.tight_layout()
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
fig.savefig(out, dpi=120)
print("saved", out)

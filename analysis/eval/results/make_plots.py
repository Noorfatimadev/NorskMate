# Learning-curve plots + CSV from results/*/*/results_*.json.
# Put this file in analysis/eval/results/ and run: python3 make_plots.py
# Needs matplotlib (pip install matplotlib).
# Output (next to this file): learning_curves.png, summary.csv
# Metric: acc for ncb and nocola_zero, acc_norm for the other NorEval tasks.
import csv, glob, json, os, re
import matplotlib.pyplot as plt

D = os.path.dirname(os.path.abspath(__file__))
TOKENS_PER_STEP = 256 * 4096  # global batch x sequence length
COOLDOWN_START = 52937
TASKS = {
    "ncb": "NCB",
    "norcommonsenseqa_nob_p0": "NorCommonsenseQA nob",
    "norcommonsenseqa_nno_p0": "NorCommonsenseQA nno",
    "noropenbookqa_nob_p0": "NorOpenBookQA nob",
    "nrk_quiz_qa_nob_p0": "NRK quiz nob",
    "norbelebele_p0": "NorBelebele (chance = 25)",
    "nocola_zero": "NoCoLA",
}

# Load scores and standard errors (in %)
rows = {}
for f in sorted(glob.glob(os.path.join(D, "*", "*", "results_*.json"))):  # latest run wins
    ck = os.path.basename(os.path.dirname(f))
    for t, m in json.load(open(f))["results"].items():
        k = "acc_norm" if t != "ncb" and "acc_norm,none" in m else "acc"
        se = m.get(f"{k}_stderr,none")
        rows.setdefault(ck, {})[t] = (m[f"{k},none"] * 100, se * 100 if isinstance(se, (int, float)) else 0)


def step(ck):
    m = re.search(r"(\d+)$", ck)
    return int(m.group(1)) if m else None


curve = sorted((step(ck), ck) for ck in rows if step(ck) is not None)
refs = sorted(ck for ck in rows if step(ck) is None)  # e.g. m4-1b-5b

# CSV (opens in Excel / Google Sheets)
with open(os.path.join(D, "summary.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["checkpoint", "step", "tokens_B"] + list(TASKS.values()))
    for ck in refs + [c for _, c in curve]:
        s = step(ck)
        w.writerow([ck, s if s else "", f"{s * TOKENS_PER_STEP / 1e9:.1f}" if s else ""]
                   + [f"{rows[ck][t][0]:.2f}" if t in rows[ck] else "" for t in TASKS])

# Plots: one panel per task
fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), layout="constrained")
for ax, (t, name) in zip(axes.flat, TASKS.items()):
    pts = [(s * TOKENS_PER_STEP / 1e9, *rows[ck][t]) for s, ck in curve if t in rows[ck]]
    if pts:
        x, y, e = zip(*pts)
        ax.errorbar(x, y, yerr=e, marker="o", ms=3, lw=1.2, capsize=2, color="tab:blue", label="tnn 7B")
    ax.axvspan(COOLDOWN_START * TOKENS_PER_STEP / 1e9, curve[-1][0] * TOKENS_PER_STEP / 1e9,
               color="orange", alpha=0.15, label="cooldown")
    for i, ck in enumerate(refs):
        if t in rows[ck]:
            ax.axhline(rows[ck][t][0], ls="--", lw=1, color=f"C{i + 2}", label=ck)
    if t == "norbelebele_p0":
        ax.axhline(25, ls=":", lw=1, color="grey", label="chance")
    ax.set_title(name, fontsize=10)
    ax.set_xlabel("tokens seen (B)", fontsize=8)
    ax.set_ylabel("accuracy (%)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.3)

# Last panel: legend only
handles, labels = axes.flat[0].get_legend_handles_labels()
axes.flat[-1].axis("off")
axes.flat[-1].legend(handles, labels, loc="center", fontsize=10)
fig.suptitle("tnn 7B learning curves, NorEval v1.1 + NoCoLA (0-shot)", fontsize=12)
fig.savefig(os.path.join(D, "learning_curves.png"), dpi=200)
print("Wrote learning_curves.png and summary.csv")

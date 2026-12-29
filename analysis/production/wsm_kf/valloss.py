# Validation loss of HF models on the fixed token set (make_valset.py), on CPU, split into shards.
# Usage:
#   python valloss.py MODEL_DIR SHARD NSHARDS   -> loss per sequence for one shard, saved as <model>.<shard>of<n>.npy
#   python valloss.py --summary                 -> table of all models whose shards are complete        
import glob, os, re, sys, time
import numpy as np

RES = "/cluster/projects/nn12345k/teams/tnn/eval/wsm_kf/valloss"
VALSET = "/cluster/projects/nn12345k/teams/tnn/eval/wsm_kf/valset.npz"
REF = "kalman"
os.makedirs(RES, exist_ok=True)
V = np.load(VALSET)
lang = V["lang"]
share = dict(zip(V["share_lang"].tolist(), V["share"].tolist()))

if sys.argv[1] != "--summary":
    import torch
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    path, shard, n = sys.argv[1].rstrip("/"), int(sys.argv[2]), int(sys.argv[3])
    name = os.path.basename(path)
    idx = np.array_split(np.arange(len(lang)), n)[shard]
    tok = torch.from_numpy(V["tokens"][idx].astype(np.int64))
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).eval()
    losses, t0 = [], time.time()
    with torch.inference_mode():
        for i in range(len(tok)):
            x = tok[i:i + 1]
            logits = model(x[:, :-1]).logits.float()
            losses.append(torch.nn.functional.cross_entropy(logits[0], x[0, 1:]).item())
            if i % 8 == 7 or i == len(tok) - 1:
                s = (time.time() - t0) / (i + 1)
                print(f"{name} shard {shard}/{n}: {i + 1}/{len(tok)} seqs, {s:.1f} s/seq, ~{s * (len(tok) - i - 1) / 60:.0f} min left", flush=True)
    np.save(f"{RES}/{name}.{shard}of{n}.npy", np.array(losses))
    sys.exit(0)

# Summary: join the shards of each model, per language and blend-weighted, paired difference to REF.
runs = {}
for f in glob.glob(f"{RES}/*of*.npy"):
    name, shard, n = re.match(r"(.+)\.(\d+)of(\d+)\.npy$", os.path.basename(f)).groups()
    runs.setdefault((name, int(n)), {})[int(shard)] = np.load(f)
full = {name: np.concatenate([s[i] for i in range(n)]) for (name, n), s in runs.items() if len(s) == n}
for (name, n), s in runs.items():
    if len(s) < n:
        print(f"{name}: {len(s)} of {n} shards done")
weighted = lambda l: sum(share[L] * l[lang == L].mean() for L in share)
ref = full.get(REF)
print(f"\n{'model':16s} {'weighted':>9s} " + " ".join(f"{L:>7s}" for L in share) + f"   diff vs {REF} (+- SE)")
for name, l in sorted(full.items(), key=lambda kv: weighted(kv[1])):
    line = f"{name:16s} {weighted(l):9.4f} " + " ".join(f"{l[lang == L].mean():7.4f}" for L in share)
    if ref is not None and name != REF:
        d = {L: l[lang == L] - ref[lang == L] for L in share}
        se = np.sqrt(sum((share[L] * d[L].std(ddof=1)) ** 2 / len(d[L]) for L in share))
        line += f"   {sum(share[L] * d[L].mean() for L in share):+.4f} +- {se:.4f}"
    print(line)

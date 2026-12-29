
# Merge the 17 stable-phase checkpoints (46,986 ... 52,937) with a scalar Kalman filter.
# Pass 1: per tensor, estimate lambda = Q/R from the autocovariance of checkpoint differences.
# Pass 2: write the merged models (each = weighted sum of the 17 checkpoints).
# Usage: python3 merge.py [HF_DIR] [OUT_DIR]
import csv, json, math, os, re, shutil, sys
from contextlib import ExitStack
import torch
from safetensors import safe_open
from safetensors.torch import save_file

HF = sys.argv[1] if len(sys.argv) > 1 else "/cluster/work/projects/nn12345k/<user>/wsm_kf/hf"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/cluster/work/projects/nn12345k/<user>/wsm_kf/merged"
ITERS = [46986 + 382 * i for i in range(16)] + [52937]
DT = [b - a for a, b in zip(ITERS, ITERS[1:])]        # 15 x 382, then 221
NE = 16                                               # evenly spaced checkpoints used for estimation
CH = 2**22                                            # elements per chunk
SHARD = 4 * 2**30                                     # bytes per output shard
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))


def weights(lam):
    """Scalar filter in units of R (R=1, Q=lam per 382 iterations), unrolled to weights c_k."""
    if math.isinf(lam):
        return [0.0] * (len(ITERS) - 1) + [1.0]
    K, P = [1.0], 1.0                      # first checkpoint as is, P^ = R
    for dt in DT:
        Pbar = P + lam * dt / 382          # time update
        P = Pbar / (Pbar + 1)              # K = Pbar/(Pbar+R), and P^ = K R
        K.append(P)
    c, keep = [0.0] * len(K), 1.0          # c_k = K_k * prod_{j>k} (1-K_j)
    for i in reversed(range(len(K))):
        c[i], keep = K[i] * keep, keep * (1 - K[i])
    return c


def lam_from(c0, c1):
    """lambda = -1/rho - 2 with rho = c1/c0, clamped to [0, inf]."""
    if c0 <= 0:
        return 0.0
    rho = c1 / c0
    return math.inf if rho >= 0 else 0.0 if rho <= -0.5 else -1 / rho - 2


# known cases.
assert all(abs(x - 1 / 17) < 1e-12 for x in weights(0.0))
assert weights(1e12)[-1] > 0.999
assert all(abs(sum(weights(l)) - 1) < 1e-12 for l in (0, 0.01, 0.1, 1, math.inf))
for l in (0, 0.1, 1):
    print(f"lambda={l}: newest 5 weights", [round(x, 3) for x in weights(l)[::-1][:5]])

# Sums needed for the statistics: (key, how to compute from the 15 differences d / detrended e).
LAGS = {"s0": (0, "d"), "s1": (1, "d"), "s2": (2, "d"), "s3": (3, "d"),
        "a0": (0, "a"), "a1": (1, "a"), "b0": (0, "b"), "b1": (1, "b")}


def sums(Z):
    """Autocovariance sums of checkpoint differences, chunked, in float64."""
    S = {k: 0.0 for k in LAGS}
    N = {k: 0 for k in LAGS}
    for i in range(0, Z.shape[1], CH):
        z = Z[:NE, i:i + CH].double()
        d = z[1:] - z[:-1]                                     # 15 differences
        src = {"d": d, "a": d[:7], "b": d[8:]}  # a/b: checkpoints 1-8 and 9-16
        for k, (lag, s) in LAGS.items():
            x = src[s]
            S[k] += (x[lag:] * x[:len(x) - lag]).sum().item()
            N[k] += x[lag:].numel()
    return S, N


with ExitStack() as es:
    files = [es.enter_context(safe_open(f"{HF}/it{i}/model.safetensors", "pt")) for i in ITERS]
    names = list(files[0].keys())
    assert all(set(f.keys()) == set(names) for f in files), "tensor names differ between checkpoints"

    def load(name):
        t0 = files[0].get_tensor(name)
        Z = torch.empty(len(files), t0.numel(), dtype=t0.dtype)
        Z[0] = t0.reshape(-1)
        for j, f in enumerate(files[1:], 1):
            Z[j] = f.get_tensor(name).reshape(-1)
        return Z, t0.shape

    # Pass 1: statistics and lambda per tensor.
    rows, tot = [], {}
    for n, name in enumerate(names):
        Z, shape = load(name)
        S, N = sums(Z)
        for k in S:
            tot.setdefault(k, [0.0, 0])
            tot[k][0] += S[k]; tot[k][1] += N[k]
        m = {k: S[k] / N[k] for k in S}
        rows.append(dict(name=name, numel=Z.shape[1], rms_step=math.sqrt(m["s0"]),
                         rho1=m["s1"] / m["s0"] if m["s0"] else 0, rho2=m["s2"] / m["s0"] if m["s0"] else 0,
                         rho3=m["s3"] / m["s0"] if m["s0"] else 0, lam=lam_from(m["s0"], m["s1"]),
                         lam_half1=lam_from(m["a0"], m["a1"]),
                         lam_half2=lam_from(m["b0"], m["b1"])))
        print(f"[{n + 1}/{len(names)}] {name} lam={rows[-1]['lam']:.4g} rho1={rows[-1]['rho1']:.3f} rho2={rows[-1]['rho2']:.3f}", flush=True)
    g = {k: v[0] / v[1] for k, v in tot.items()}
    lam_g = lam_from(g["s0"], g["s1"])
    print(f"global (pooled) lambda={lam_g:.4g} rho1={g['s1'] / g['s0']:.3f} rho2={g['s2'] / g['s0']:.3f} "
          f"halves={lam_from(g['a0'], g['a1']):.4g}/{lam_from(g['b0'], g['b1']):.4g}")

    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/lambda_stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    by_type = {}
    for r in rows:
        by_type.setdefault(re.sub(r"\.\d+\.", ".*.", r["name"]), []).append(r["lam"])
    print("median lambda per tensor type:")
    for t, v in sorted(by_type.items()):
        v = sorted(v)
        print(f"  {t:60s} n={len(v):3d} median={v[len(v) // 2]:.4g} min={v[0]:.4g} max={v[-1]:.4g}")

    # Pass 2: merged models.
    lam_t = {r["name"]: r["lam"] for r in rows}
    models = {"kalman": lambda nm: lam_t[nm], "global": lambda nm: lam_g, "mean": lambda nm: 0.0,
              "ema0.01": lambda nm: 0.01, "ema0.1": lambda nm: 0.1, "ema1": lambda nm: 1.0}

    class Writer:
        def __init__(self, path):
            self.path, self.buf, self.size, self.n, self.map, self.total = path, {}, 0, 0, {}, 0
            os.makedirs(path, exist_ok=True)

        def add(self, name, t):
            self.buf[name] = t
            self.size += t.numel() * t.element_size()
            if self.size >= SHARD:
                self.flush()

        def flush(self):
            if not self.buf:
                return
            self.n += 1
            fn = f"model-{self.n:05d}.safetensors"
            save_file(self.buf, f"{self.path}/{fn}", metadata={"format": "pt"})
            self.map.update({k: fn for k in self.buf})
            self.total += self.size
            self.buf, self.size = {}, 0

        def close(self, template):
            self.flush()
            json.dump({"metadata": {"total_size": self.total}, "weight_map": self.map},
                      open(f"{self.path}/model.safetensors.index.json", "w"), indent=2)
            for fn in os.listdir(template):
                if not fn.startswith("model"):
                    shutil.copy(f"{template}/{fn}", self.path)

    writers = {m: Writer(f"{OUT}/{m}") for m in models}
    for n, name in enumerate(names):
        Z, shape = load(name)
        for m, lam in models.items():
            c = torch.tensor(weights(lam(name)), dtype=torch.float32)[:, None]
            out = torch.empty(Z.shape[1], dtype=Z.dtype)
            for i in range(0, Z.shape[1], CH):
                out[i:i + CH] = (c * Z[:, i:i + CH].float()).sum(0).to(Z.dtype)
            writers[m].add(name, out.reshape(shape))
        print(f"merged [{n + 1}/{len(names)}] {name}", flush=True)
    for wr in writers.values():
        wr.close(f"{HF}/it{ITERS[-1]}")
print("done:", OUT)

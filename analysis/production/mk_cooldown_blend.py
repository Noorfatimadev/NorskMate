# Cooldown data mix for the 7B model: the production blend (55% No / 45% En) with a share of each
# Norwegian variety moved to its educational subset (bsc-edu >= 2.5 or propella high, PII-masked).
# Env: EDU_FRAC (default 0.2, as ablation B2), NNO_MULT (default 1; 2 = double Nynorsk weight).
import os, glob, sys
EDU_FRAC = float(os.environ.get("EDU_FRAC", "0.2"))
NNO_MULT = float(os.environ.get("NNO_MULT", "1"))
EDU = "/cluster/projects/nn12345k/teams/tnn/data/edu96k"
base = [(float(w), p) for w, p in (l.split() for l in open(os.path.expanduser("~/prod/andre_blend.txt")) if l.strip())]
lang = lambda p: "nob" if "/nob/" in p else "nno" if "/nno/" in p else "eng"
tot = {l: sum(w for w, p in base if lang(p) == l) for l in ("nob", "nno", "eng")}
target = {"nno": tot["nno"] * NNO_MULT, "eng": tot["eng"]}
target["nob"] = tot["nob"] + tot["nno"] - target["nno"]
out = []
for w, p in base:
    l = lang(p)
    out.append((w * target[l] / tot[l] * (1 if l == "eng" else 1 - EDU_FRAC), p))
for l in ("nob", "nno"):
    bins = sorted(glob.glob(f"{EDU}/{l}/*.edu_text_document.bin"))
    assert bins, f"no edu files for {l} in {EDU}"
    sizes = [os.path.getsize(b) for b in bins]
    out += [(target[l] * EDU_FRAC * s / sum(sizes), b[:-4]) for b, s in zip(bins, sizes)]
T = sum(w for w, _ in out)
for w, p in out:
    print(f"{w / T:.9f} {p}")
share = lambda f: sum(w for w, p in out if f(p)) / T
print(f"EDU_FRAC={EDU_FRAC} NNO_MULT={NNO_MULT}: nob {share(lambda p: '/nob/' in p):.3f} (edu {share(lambda p: '/nob/' in p and '.edu' in p):.3f}), "
      f"nno {share(lambda p: '/nno/' in p):.3f} (edu {share(lambda p: '/nno/' in p and '.edu' in p):.3f}), eng {share(lambda p: '/eng/' in p):.3f}, files {len(out)}", file=sys.stderr)

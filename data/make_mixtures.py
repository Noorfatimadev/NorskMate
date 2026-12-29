"""Write the Megatron data-blend files for the data-mixture ablations (mixtures A, B1, B2).

A  : the given pool at its natural proportions (weight = tokens of each .bin). With NO_SHARE set
     (e.g. NO_SHARE=0.55 for the production run on the full pool), English files are down-weighted
     so that Norwegian makes up exactly NO_SHARE of the sampled tokens.
B1 : like A, but 10% of the Norwegian token mass comes from the educational subset
     (bsc-edu >= 2.5 or propella educational_value = high); the rest of the Norwegian
     pool is down-weighted so the Norwegian / English split stays the same as in A.
B2 : the same with 20%.

Weights are token counts (.bin size / bytes per token; the token dtype is read from the .idx header,
uint16 for vocabularies < 65,500 and int32 above), so Megatron samples each file in proportion to its weight.
POOL and EDU may be the same directory: pool files are all *_text_document.bin except *.valid and *.edu. Output lines: "<weight> <prefix>", one per file.

Usage: [NO_SHARE=0.55] python3 make_mixtures.py POOL_MEGATRON_DIR EDU_MEGATRON_DIR OUT_DIR
"""
import glob
import json
import os
import sys

sub_dir, edu_dir, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
EDU_SHARES = {"B1": 0.10, "B2": 0.20}
NO_SHARE = float(os.environ["NO_SHARE"]) if os.environ.get("NO_SHARE") else None


# Megatron indexed-dataset dtype codes -> bytes per token
DTYPE_BYTES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 8, 7: 4, 8: 2}


def bytes_per_token(prefix):
    with open(prefix + ".idx", "rb") as f:
        head = f.read(18)
    assert head[:9] == b"MMIDIDX\x00\x00", prefix
    return DTYPE_BYTES[head[17]]


def files(root, pattern):
    out = []
    for b in sorted(glob.glob(os.path.join(root, "*", pattern))):
        lang = os.path.basename(os.path.dirname(b))
        out.append((lang, b[:-4], os.path.getsize(b) // bytes_per_token(b[:-4])))
    return out


pool = [f for f in files(sub_dir, "*_text_document.bin") if ".valid" not in f[1] and ".edu" not in f[1]]
edu = files(edu_dir, "*.edu_text_document.bin")
no = [f for f in pool if f[0] != "eng_Latn"]
en = [f for f in pool if f[0] == "eng_Latn"]
T_no = sum(t for _, _, t in no)
T_en = sum(t for _, _, t in en)
T_edu = sum(t for _, _, t in edu)

# English weight factor: 1.0 = natural proportions
EN_F = 1.0 if NO_SHARE is None else (T_no * (1 - NO_SHARE) / NO_SHARE) / T_en

os.makedirs(out_dir, exist_ok=True)
summary = dict(norwegian_tokens=T_no, english_tokens=T_en, edu_tokens=T_edu,
               natural_norwegian_share=T_no / (T_no + T_en), target_norwegian_share=NO_SHARE,
               english_weight_factor=round(EN_F, 4), mixtures={})


def write(name, rows):
    with open(os.path.join(out_dir, name + ".txt"), "w") as f:
        for w, p in rows:
            f.write("%.6f %s\n" % (w, p))


write("A", [(t / 1e9, p) for _, p, t in no] + [(EN_F * t / 1e9, p) for _, p, t in en])
summary["mixtures"]["A"] = dict(edu_share_of_norwegian=None, files=len(pool))

for name, s in EDU_SHARES.items():
    rows = [((1 - s) * t / 1e9, p) for _, p, t in no]
    rows += [(s * T_no * t / T_edu / 1e9, p) for _, p, t in edu]
    rows += [(EN_F * t / 1e9, p) for _, p, t in en]
    # edu documents seen per epoch of the Norwegian slice, relative to their size
    summary["mixtures"][name] = dict(edu_share_of_norwegian=s, files=len(rows),
                                     edu_upsampling=round(s * T_no / T_edu, 3))
    write(name, rows)

json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))

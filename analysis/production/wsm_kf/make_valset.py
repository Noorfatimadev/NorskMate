# Fixed validation token set for WSM experiment
# Takes documents from valdation part of --split 99,1,0 (split from train_7b.slurm)
# sampled per language in proportion to the blend weights, cut into sequences of 4096+1 tokens.
# Usage: python3 make_valset.py [TRAIN_SLURM] [OUT.npz]


import re, struct, sys
import numpy as np

SLURM = sys.argv[1] if len(sys.argv) > 1 else "/cluster/projects/nn12345k/teams/tnn/train_7b.slurm"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/cluster/projects/nn12345k/teams/tnn/eval/wsm_kf/valset.npz" # needs to be changed if used by other people 
SPLIT = (99, 1, 0)
SEQ = 4096
NSEQ = 512                                            # sequences per language (~2.1M tokens)
DTYPES = {1: np.uint8, 2: np.int8, 3: np.int16, 4: np.int32, 5: np.int64, 6: np.float64, 7: np.float32, 8: np.uint16}


def read_idx(prefix):
    "Megatron IndexedDataset .idx: header, then int32 lengths, int64 byte pointers, ... (split is by sequence)."
    with open(prefix + ".idx", "rb") as f:
        assert f.read(9) == b"MMIDIDX\x00\x00", prefix
        assert struct.unpack("<Q", f.read(8))[0] == 1
        dtype = DTYPES[struct.unpack("<B", f.read(1))[0]]
        nseq, ndoc = struct.unpack("<QQ", f.read(16))
        off = f.tell()
    lengths = np.memmap(prefix + ".idx", np.int32, "r", off, (nseq,))
    pointers = np.memmap(prefix + ".idx", np.int64, "r", off + 4 * nseq, (nseq,))
    return dtype, lengths, pointers


def valid_range(n):
    "Same arithmetic as megatron-core 0.17.1" 
    v = (np.array(SPLIT, dtype=np.float64) / np.sum(SPLIT)).tolist()
    return int(round(v[0] * float(n))), int(round((v[0] + v[1]) * float(n)))


block = re.search(r'\nDATA_PATH="\\\n(.*?_text_document)"', open(SLURM).read(), re.S).group(1)
blend = [(float(w), p) for w, p in re.findall(r"([0-9][0-9.eE+-]*)\s+(\S+_text_document)", block)]
assert blend and not any("$" in p for _, p in blend), "could not parse DATA_PATH"
lang = lambda p: "nob" if "/nob/" in p else "nno" if "/nno/" in p else "eng"
total = sum(w for w, _ in blend)
share = {L: sum(w for w, p in blend if lang(p) == L) / total for L in ("nob", "nno", "eng")}
print(f"{len(blend)} files, language shares {share}")


rng = np.random.default_rng(0)
tokens, langs = [], []
for L in share:
    files = [(w, p) for w, p in blend if lang(p) == L]
    W = sum(w for w, _ in files)
    for w, p in files:
        k = int(round(NSEQ * w / W))
        if k == 0:
            continue
        dtype, lengths, pointers = read_idx(p)
        a, b = valid_range(len(lengths))
        data = np.memmap(p + ".bin", dtype, "r")
        need, got, buf = k * (SEQ + 1), 0, []
        for d in rng.permutation(np.arange(a, b)):
            start = int(pointers[d]) // np.dtype(dtype).itemsize
            buf.append(np.array(data[start:start + int(lengths[d])]))
            got += len(buf[-1])
            if got >= need:
                break
        k2 = min(k, got // (SEQ + 1))
        if k2 < k:
            print(f"WARNING {p}: only {k2} of {k} sequences in the validation split")
        tokens.append(np.concatenate(buf)[:k2 * (SEQ + 1)].astype(np.int32).reshape(k2, SEQ + 1))
        langs += [L] * k2
        print(f"{L} {p.split('/')[-1]}: valid docs {a}-{b} of {len(lengths)}, {k2} sequences")

tokens = np.concatenate(tokens)
np.savez(OUT, tokens=tokens, lang=np.array(langs), share_lang=np.array(list(share)), share=np.array(list(share.values())))
print(f"saved {tokens.shape} ({tokens.size / 1e6:.1f}M tokens) to {OUT}")




# Stream HPLT jsonl (stdin) -> doc/token counts + edu-score histograms + samples
# Usage: zstd -dc FILE.jsonl.zst | python3 hplt_stats.py OUT.json NAME NCPU   (env TOK = HF tokenizer dir)
import sys, json, os, hashlib, collections
from multiprocessing import Pool
TOK = os.environ.get('TOK', '/cluster/projects/nn12345k/teams/tnn/HF_model')
SIGNALS = ['bsc-edu', 'finepdfs-edu']
tok = None
def init():
    global tok
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK)
def b(x):
    return None if x is None else round(min(max(float(x), 0.0), 5.0) * 10) / 10
def work(lines):
    r = dict(docs=0, tokens=0, chars=0, cluster=0, bad=0, hd=collections.Counter(), ht=collections.Counter(), samples={})
    docs = []
    for l in lines:
        try: docs.append(json.loads(l))
        except Exception: r['bad'] += 1
    texts = [d.get('text') or '' for d in docs]
    ids = tok(texts, add_special_tokens=False)['input_ids']
    for d, t, i in zip(docs, texts, ids):
        n = len(i); r['docs'] += 1; r['tokens'] += n; r['chars'] += len(t)
        r['cluster'] += int(d.get('cluster_size') or 1)
        keys = []
        for s in SIGNALS:
            keys.append((s, b(d.get(s))))
        p = d.get('propella-4b') or {}
        keys.append(('propella_edu', p.get('educational_value')))
        keys.append(('propella_quality', p.get('content_quality')))
        j = d.get('jql') or {}
        keys.append(('jql_gemma_sf_b', b(j.get('gemma-sf-b'))))
        for k in keys:
            kk = f'{k[0]}|{k[1]}'
            r['hd'][kk] += 1; r['ht'][kk] += n
            if k[0] in ('bsc-edu', 'finepdfs-edu', 'propella_edu') and int(hashlib.md5(str(d.get('id')).encode()).hexdigest(), 16) % 200 == 0:
                sk = kk if k[0] == 'propella_edu' else f'{k[0]}|{int(k[1]) if k[1] is not None else None}'
                lst = r['samples'].setdefault(sk, [])
                if len(lst) < 3: lst.append({'id': d.get('id'), 'u': d.get('u'), 'score': k[1], 'text': t[:700]})
    return r
def chunks(f, n=1000):
    buf = []
    for l in f:
        buf.append(l)
        if len(buf) == n: yield buf; buf = []
    if buf: yield buf
if __name__ == '__main__':
    out, name, ncpu = sys.argv[1], sys.argv[2], int(sys.argv[3])
    T = dict(name=name, docs=0, tokens=0, chars=0, cluster=0, bad=0, hd=collections.Counter(), ht=collections.Counter(), samples={})
    with Pool(ncpu, initializer=init) as pool:
        for k, r in enumerate(pool.imap_unordered(work, chunks(sys.stdin.buffer), chunksize=2)):
            for x in ('docs', 'tokens', 'chars', 'cluster', 'bad'): T[x] += r[x]
            T['hd'].update(r['hd']); T['ht'].update(r['ht'])
            for sk, lst in r['samples'].items():
                L = T['samples'].setdefault(sk, [])
                L.extend(lst[: max(0, 8 - len(L))])
            if k % 2000 == 0: print(name, T['docs'], T['tokens'], flush=True)
    json.dump(T, open(out, 'w'), ensure_ascii=False)
    print('DONE', name, T['docs'], T['tokens'], T['bad'])

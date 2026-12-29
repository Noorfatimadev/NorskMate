# Aggregate per-file HPLT stats -> results/hplt_counts.csv, results/edu_hist.csv, results/edu_samples.md, results/hplt_summary.json
import json, glob, os, collections, csv
W = '/cluster/projects/nn12345k/teams/tnn/analysis'; os.makedirs(f'{W}/results', exist_ok=True)
rows = []; lang = collections.defaultdict(lambda: collections.Counter())
for sub, tok in [('stats', 'bokmaal-0.6B_32k'), ('stats_nobeng32k', 'nob_eng_bpe_32k')]:
    for f in sorted(glob.glob(f'{W}/{sub}/*__*.json')):
        T = json.load(open(f)); l, part = T['name'].split('__')
        rows.append(dict(tokenizer=tok, lang=l, file=part, docs=T['docs'], tokens=T['tokens'], chars=T['chars'], cluster_size_sum=T['cluster'], bad=T['bad']))
        for k in ('docs', 'tokens', 'chars', 'cluster'): lang[(tok, l)][k] += T[k]
with open(f'{W}/results/hplt_counts.csv', 'w') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
H = collections.defaultdict(lambda: [0, 0]); samples = collections.defaultdict(list)
for f in sorted(glob.glob(f'{W}/stats_nobeng32k/*__*.json')):
    T = json.load(open(f)); l = T['name'].split('__')[0]
    for k, v in T['hd'].items(): H[(l, k)][0] += v
    for k, v in T['ht'].items(): H[(l, k)][1] += v
    for k, v in T['samples'].items():
        if len(samples[(l, k)]) < 4: samples[(l, k)].extend(v[: 4 - len(samples[(l, k)])])
with open(f'{W}/results/edu_hist.csv', 'w') as fh:
    w = csv.writer(fh); w.writerow(['lang', 'signal', 'bucket', 'docs', 'tokens'])
    for (l, k), (d, t) in sorted(H.items()):
        s, b = k.split('|'); w.writerow([l, s, b, d, t])
with open(f'{W}/results/edu_samples.md', 'w') as fh:
    fh.write('# HPLT 4.0 samples per edu-score bucket (1-in-200 hash sample, first 700 chars)\n')
    for (l, k), v in sorted(samples.items()):
        fh.write(f'\n## {l} {k}\n')
        for s in v: fh.write(f"\n- **{s['score']}** {s['u']}\n\n  > " + s['text'].replace('\n', ' ')[:700] + '\n')
json.dump({f'{t}|{l}': dict(c) for (t, l), c in lang.items()}, open(f'{W}/results/hplt_summary.json', 'w'), indent=1)
print('ok', len(rows))

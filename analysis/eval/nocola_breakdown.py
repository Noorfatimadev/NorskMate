# Per-error-type NoCoLA accuracy from lm-eval --log_samples output.
# Usage: python3 nocola_breakdown.py <results dir>
import json, sys, glob, collections
for f in sorted(glob.glob(sys.argv[1] + '/**/samples_nocola_zero_*.jsonl', recursive=True)):
    c = collections.Counter(); n = collections.Counter()
    for l in open(f):
        d = json.loads(l); e = d['doc'].get('error', '?')
        n[e] += 1; c[e] += d['acc']
    tot = sum(n.values())
    res = {'file': f, 'total': tot, 'acc': round(sum(c.values()) / tot, 4), 'by_error': {e: [n[e], round(c[e] / n[e], 4)] for e in sorted(n, key=lambda k: -n[k])}}
    print(json.dumps(res))

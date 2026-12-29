# Extract loss/LR/throughput scalars from all scaling runs' tensorboard dirs -> one JSON
# Usage: python3 tb_extract.py /cluster/work/projects/nn12345k/<user>/scaling OUT.json   (run inside the nlpl container)
import glob, json, os, sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
root = sys.argv[1]; out = {}
for run in sorted(os.listdir(root)):
    R = {}
    for f in sorted(glob.glob(f'{root}/{run}/tensorboard/**/events.out.tfevents.*', recursive=True)):
        sub = os.path.basename(os.path.dirname(f))
        try:
            ea = EventAccumulator(f, size_guidance={'scalars': 0}); ea.Reload()
        except Exception as e:
            R.setdefault('_errors', []).append(str(e)); continue
        for tag in ea.Tags().get('scalars', []):
            if any(k in tag.lower() for k in ('loss', 'throughput', 'tflop', 'learning-rate', 'tokens', 'batch-size')):
                R.setdefault(tag, {}).setdefault(sub, [[e.step, e.value] for e in ea.Scalars(tag)])
    out[run] = R
json.dump(out, open(sys.argv[2], 'w'))
print({r: sorted(v.keys()) for r, v in out.items()})

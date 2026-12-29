import glob, re, collections, os
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
A="/cluster/work/projects/nn12345k/<user>/megaton_models/7b/tensorboard"
N="/cluster/work/projects/nn12345k/noorfa/megaton_models"
L=os.path.expanduser("~/Megatron-LM-core_v0.17.1/logs")
def tb(d):
    ea=EventAccumulator(d,size_guidance={"scalars":0}); ea.Reload()
    t=[x for x in ea.Tags()["scalars"] if x.strip()=="lm loss"]
    return {e.step:e.value for e in ea.Scalars(t[0])} if t else {}
def log(pat):
    out={}
    for f in glob.glob(L+"/"+pat):
        for line in open(f,errors="ignore"):
            m=re.search(r"iteration\s+(\d+)/.*?lm loss: ([0-9.E+-]+)",line)
            if m: out[int(m.group(1))]=float(m.group(2))
    return out
seg={}
seg["noor1"]=tb("/cluster/projects/nn12345k/teams/tnn/prod_noor/stint_25838_35144/tensorboard/tnn7b-2637062")
seg["noor2"]=log("tnn7b-2683812-*.out")
seg["cd1"]=log("tnn7b-cd-2688956-*.out")
ext={}
for j in (3052082,3071045,3146749): ext.update(tb(A+"/YoYoMa-%d"%j))
seg["ext"]={s:v for s,v in ext.items() if s<=70506}
seg["cd2"]={s:v for s,v in tb(N+"/7b_cd2/tensorboard/tnn7b-cd3-3198040").items() if s>70506}
def bins(d,B):
    g=collections.defaultdict(list)
    for s,v in d.items(): g[(s-1)//B].append(v)
    return [((k*B+B//2),sum(v)/len(v)) for k,v in sorted(g.items()) if len(v)>=B//5]
for n,d in seg.items():
    print("#",n,len(d),min(d) if d else -1,max(d) if d else -1,("max %.2f"%max(d.values())) if d else "")
for n,d in seg.items():
    print(n+": "+" ".join("(%d,%.3f)"%p for p in bins(d,500)))
for n,s0 in (("cd1",52937),("cd2",70506)):
    print(n+"rel: "+" ".join("(%d,%.3f)"%(x-s0,y) for x,y in bins(seg[n],200)))

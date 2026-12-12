"""V9 pixel-only evaluation of the runtime-teacher encoders and ROI ONNX.
Candidate sets come from enc.json map unions, not the annotated species.
The development split 78000 was used in prior ROI construction. 98800 is an
earlier held-out replay, not a new recording. 195000 first seen by this replay;
its first 240 frames were used as negative samples in earlier detector v2.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
import sys,pathlib,json,time,functools,hashlib
import cv2,numpy as np
from ort_native import Runtime
HERE=pathlib.Path(__file__).resolve().parent;ROOT=pathlib.Path('/tmp/dq9scale-v9')
sys.path.extend(['/mnt/data/dq9_dynamic_teacher','/mnt/data/dq9_lighting_nn'])
from verify import bank,rgbtensor
import data, evaluate as ev
IDS={'wollo':[1,23,32,56,57,63],'ruins':[4,7,20,30,43],'elafita':[5,12,26,29,33,60,80,142,144]}
COUNTS={78000:1800,98800:1800,195000:3600}
def scene(s,f):
    if s==78000:return 'wollo'
    if s==98800:return 'wollo' if f<100350 else 'ruins' if f>=100440 else None
    return 'elafita' if f>=195920 else None
@functools.lru_cache(maxsize=64)
def image(s,f):
    p=ROOT/(str(s) if s!=195000 else '195000-long')/f'frame-{max(s+1,f):06}.ppm'
    im=cv2.imread(str(p));assert im is not None,p
    return im[192:,:,::-1].copy()
def clip(s,f):return np.stack([image(s,f-20),image(s,f-10),image(s,f)])
def getlabels():
    g,t,_=data.labels();g=[r for r in g if r['seq'] in (78000,98800) and r['frame']<=r['seq']+COUNTS[r['seq']]];t=[r for r in t if r['frame']<=r['seq']+COUNTS[r['seq']]]
    fresh=json.loads((HERE/'visual195000.json').read_text()) if (HERE/'visual195000.json').exists() else []
    return g+fresh,t
def oracle(g,t):
    idx={(r['seq'],r['frame'],o[0]):o[2:] for r in t for o in r['objects']};out=[]
    for r in g:
        for o in r['objects']:
            if o[0]<0:continue
            s,f=r['seq'],r['frame'];out.append(dict(seq=s,frame=f,truth=o[0],box=o[1:],clip=np.repeat(data.roi(image(s,f),o[1:])[None],3,axis=0),type='grid'))
    for r in t:
        s,f=r['seq'],r['frame']
        for k,sid,*b in r['objects']:
            if sid<0:continue
            hist=[idx.get((s,f-d,k)) for d in (20,10,0)]
            if any(a is None for a in hist):continue
            out.append(dict(seq=s,frame=f,truth=sid,box=b,clip=np.stack([data.roi(image(s,f-d),a) for d,a in zip((20,10,0),hist)]),type='temporal'))
    return out
def encode(rt,x):
    # Bound memory for large banks.
    return np.concatenate([rt.run({'roi_frames':a},['embedding'])['embedding'] for a in np.array_split(x,max(1,(len(x)+127)//128))])
def teach(rt,x,v):
    z=encode(rt,x[v]);out=np.zeros((*v.shape,z.shape[1]),np.float32);out[v]=z;return out
def match(rt,q,z,v,ids):return rt.run(dict(query_embedding=q,teacher_embedding=z,teacher_valid=v,candidate_ids=np.asarray(ids,np.int64)),['candidate_scores','species_id','best_score'])
def report(items,model,matcher,banks):
    out=[]
    for name,ids in IDS.items():
        rr=[o for o in items if scene(o['seq'],o['frame'])==name]
        if not rr:continue
        x,v,z=banks[name];q=encode(model,rgbtensor([o['clip'] for o in rr]));y=match(matcher,q,z,v,ids)
        for o,ss,p,sc in zip(rr,y['candidate_scores'],y['species_id'],y['best_score']):
            a=np.sort(ss);out.append(dict(**{k:v for k,v in o.items() if k!='clip'},pred=int(p),best=float(sc),margin=float(a[-1]-a[-2]),scores=ss.tolist(),candidates=ids))
    return out
def main():
    cv2.setNumThreads(1);g,t=getlabels();_,_,rows=data.labels();bgs=data.training_backgrounds(rows,np.random.default_rng(482),128)
    raw={};large={};t0=time.perf_counter()
    for name,ids in IDS.items():
        x,v=bank(ids,bgs,482);x2,v2=bank(ids,bgs,991);raw[name]=(x,v);large[name]=(np.concatenate([x,x2],1),np.concatenate([v,v2],1));print('teacher',name,int(v.sum()),int(v2.sum()),flush=True)
    items=oracle(g,t);matcher=Runtime(HERE/'match_vectors.onnx',2);result={};models={'prior768':pathlib.Path('/mnt/data/dq9_dynamic_teacher/encoder.onnx'),**{str(d):HERE/f'encoder_{d}.onnx' for d in (768,1536,3072)}}
    # Test held-out synthetic pose/lighting not used in projection, candidate
    # restricted. These are controls, not a substitute for real footage.
    from compare_lighting import paste
    lit=pathlib.Path('/tmp/dq9lightingatlas');rng=np.random.default_rng(7021);sim={}
    for name,ids in IDS.items():
        a=[];truth=[]
        for sid in ids:
            for j in range(2):
                p=lit/f'test-{sid}-{j}.npz'
                if not p.exists():continue
                rgba=np.load(p)['rgba'];
                for _ in range(4):
                    # Real screenshots from a separate replay as backgrounds.
                    f=int(rng.integers(98900,100300));cx=int(rng.integers(24,232));cy=int(rng.integers(24,168));bg=data.region(clip(98800,f),cx,cy,32,32);a.append(paste(rgba,bg,rng,'lit'));truth.append(sid)
        sim[name]=(rgbtensor(a),np.array(truth))
    for key,p in models.items():
        model=Runtime(p,2);entry={};result[key]=entry
        for size,bankset in [('base',raw),('double',large)]:
            banks={name:(x,v,teach(model,x,v)) for name,(x,v) in bankset.items()};r=report(items,model,matcher,banks);sims={}
            for name,(x,truth) in sim.items():
                _,v,z=banks[name];q=encode(model,x);pred=match(matcher,q,z,v,IDS[name])['species_id'];sims[name]={'n':len(truth),'correct':int((pred==truth).sum())}
            entry[size]={'real':r,'synthetic':sims,'summary':{f'{s}-{typ}':{'n':len(rr),'correct':sum(o['truth']==o['pred'] for o in rr)} for s in COUNTS for typ in ['grid','temporal'] if (rr:=[o for o in r if o['seq']==s and o['type']==typ])}}
            print(key,size,entry[size]['summary'],sims,flush=True)
        model.close();(HERE/'scale_metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    matcher.close()
if __name__=='__main__':main()
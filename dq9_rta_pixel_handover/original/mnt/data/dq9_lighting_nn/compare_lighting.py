"""Controlled stage-2 comparison: same ROM keys, backgrounds and 768D net.
Unlit augmentation vs DQ9 .bats lit rendering vs mixed. No gradient updates.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','3');os.environ.setdefault('OMP_NUM_THREADS','3')
import pathlib,json,time,cv2,numpy as np
import data,evaluate as ev
from species_capacity import fit,export
from ort_native import Runtime
OUT=pathlib.Path(__file__).parent;LIT=pathlib.Path('/tmp/dq9lightingatlas');OLD=pathlib.Path('/tmp/dq9clipatlas')

def paste(a,b,rng,mode):
    # New lit RGB uses no extra random color/fog; same geometrical transform.
    if mode=='unlit':return data.paste(a,b,rng,False)[0]
    h,w=a.shape[1:3];size=24;sc=rng.uniform(.74,.94)*size/max(h,w);sw=max(3,round(w*sc));sh=max(3,round(h*sc));center=np.array([12.,12.])+rng.uniform(-.025,.025,2)*size
    canvas=np.stack([cv2.resize(x,(size,size),interpolation=cv2.INTER_AREA) for x in b]);x=int(round(center[0]-sw/2));y=int(round(center[1]-sh/2));x0=max(x,0);y0=max(y,0);x1=min(x+sw,size);y1=min(y+sh,size)
    for j,im in enumerate(a):
        # alpha premultiplication prevents black borders from downsampling.
        aa=im[:,:,3:4].astype(np.float32)/255;prem=np.concatenate([im[:,:,2::-1]*aa,aa],axis=2);sp=cv2.resize(prem,(sw,sh),interpolation=cv2.INTER_AREA)[y0-y:y1-y,x0-x:x1-x];p=canvas[j,y0:y1,x0:x1];p[:]=np.rint(np.clip(p*(1-sp[:,:,3:])+sp[:,:,:3],0,255)).astype(np.uint8)
    return canvas

def main():
    cv2.setNumThreads(1);t=time.perf_counter();meta=json.loads((LIT/'meta.json').read_text());old=json.loads((OLD/'meta.json').read_text());grid,detail,rows=data.labels();fresh=json.loads((OUT/'new_labels.json').read_text());rng=np.random.default_rng(1515);bg=data.training_backgrounds(rows,rng,1600);keys=[];ids=[]
    for sid,v in meta['classes'].items():
        if sid not in old['classes']:continue
        for key in v['clips']:
            if (OLD/(key+'.npz')).exists():keys.append(key);ids.append(int(sid))
    ids=np.array(ids);classes=np.unique(ids);n=len(ids);print('paired common keys',n,'classes',len(classes),flush=True)
    # Shared random backgrounds/transforms across models. Repeated observations
    # of a single real monster count as observations, not independent subjects.
    seeds=rng.integers(0,2**32,(n,2));bgi=rng.integers(0,len(bg),(n,2));held=ev.oracle([r for r in grid if r['seq']==98800],rows);new=ev.oracle([r for r in fresh if r['seq'] in (160000,200000)],rows);real=held+new
    temporal=[o for o in ev.oracle([dict(r,objects=[v[1:] for v in r['objects']]) for r in detail if r['seq']==98800],rows) if o['temporal']];static=[dict(o,clip=np.repeat(o['clip'][-1:],3,axis=0)) for o in temporal];negative=[r for r in fresh if r['seq'] in (125000,140000)];test=[];rng=np.random.default_rng(91832)
    for sid in classes:
        for j in range(2):
            f=LIT/f'test-{sid}-{j}.npz'
            if not f.exists():continue
            a=np.load(f)['rgba'];r=negative[int(rng.integers(len(negative)))];b=data.region(data.clip(r['seq'],r['frame']),int(rng.integers(16,240)),int(rng.integers(16,176)),32,32);test.append(dict(species=int(sid),clip=paste(a,b,rng,'lit'),temporal=True))
    result=dict(common_keys=n,classes=len(classes),heldout_lit_clips=len(test),models={})
    paths=[('previous',pathlib.Path('/mnt/data/dq9_capacity/species_768.onnx'))]
    for mode in ('unlit','lit','mixed'):
        X=np.empty((n,2,3,1728),np.float32);start=time.perf_counter()
        for i,key in enumerate(keys):
            a=np.load(OLD/(key+'.npz'))['rgba'];l=np.load(LIT/(key+'.npz'))['rgba']
            for j in range(2):
                m='unlit' if mode=='unlit' or (mode=='mixed' and j==0) else 'lit';p=paste(a if m=='unlit' else l[j],bg[bgi[i,j]],np.random.default_rng(seeds[i,j]),m);X[i,j]=p.transpose(0,3,1,2).reshape(3,1728)/255.
        prep=time.perf_counter()-start;params=fit(X,ids);del X
        p=OUT/f'species_{mode}.onnx';b=export(params,p);b.update(prep_seconds=prep,solve_seconds=params[-1],samples=n*2);del params;result['models'][mode]={'build':b};paths.append((mode,p));print(mode,b,flush=True)
    for mode,p in paths:
        rt=Runtime(p,threads=2);m=result['models'].setdefault(mode,{})
        for name,items in [('real98800',held),('real_new',new),('real_all',real),('real_temporal',temporal),('real_last_only',static),('novel_pose_lighting',test)]:
            m[name]=ev.class_report(rt,items,classes);print(mode,name,m[name].get('top1'),m[name].get('n'),m[name].get('top5'),flush=True)
        rt.close();(OUT/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('total seconds',time.perf_counter()-t,flush=True)
if __name__=='__main__':main()
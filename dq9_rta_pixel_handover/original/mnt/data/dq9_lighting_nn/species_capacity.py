"""Increase spatial and temporal representation from 12x12 / 256 to
24x24 / 768. Shared spatial PCA followed by paired-background generalized
eigendecomposition. All weights calculated from ROM clips, no optimizer.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','3');os.environ.setdefault('OMP_NUM_THREADS','3')
import pathlib,json,time
import numpy as np,cv2,scipy.linalg
import data,evaluate as ev
from graph import Graph
from ort_native import Runtime
OUT=pathlib.Path(__file__).parent
def project(X,dim):
    # Shared per-frame linear projection: preserves finer spatial samples.
    # Fit on means of paired clips only, using bounded deterministic subset.
    a=X.mean(axis=1,dtype=np.float32).reshape(-1,1728);mu=a.mean(0);a-=mu;cov=a.T@a/len(a);e,V=scipy.linalg.eigh(cov,subset_by_index=[1728-dim,1727]);V=V[:,::-1].copy();del a,cov
    z=((X.reshape(-1,1728)-mu)@V).reshape(len(X),2,3*dim);return V,mu,z
def fit(X,ids):
    t=time.perf_counter();V,mu,Z=project(X,512);del X
    M=Z.mean(1);D=(Z[:,0]-Z[:,1])/np.sqrt(2);m=M.mean(0);A=M-m;G=A.T@A/len(A);N=D.T@D/len(D);N.flat[::N.shape[0]+1]+=.003
    e,W=scipy.linalg.eigh(G,N,subset_by_index=[G.shape[0]-768,G.shape[0]-1],driver='gvx');W=(W[:,::-1]*np.sqrt(np.maximum(e[::-1],0)/(np.maximum(e[::-1],0)+.35))).astype(np.float32);bias=-m@W
    Q=M@W+bias;Q/=np.maximum(np.linalg.norm(Q,axis=1,keepdims=True),1e-6);classes=np.unique(ids);p=[];counts=[];max_count=max(np.unique(ids,return_counts=True)[1])
    for sid in classes:
        q=Q[ids==sid];counts.append(len(q));p.extend(np.concatenate([q,np.repeat(q[:1],max_count-len(q),axis=0)]))
    print('species solve',time.perf_counter()-t,flush=True);return V,mu,W,bias,np.asarray(p,np.float32).T.copy(),classes,time.perf_counter()-t
def export(params,path):
    V,mu,W,bias,Q,classes,sec=params;g=Graph('DQ9TemporalSpeciesNativeResolution');op=g.op;C=g.constant
    for k,v in [('spatial',V),('spatial_bias',-mu@V),('temporal',W),('bias',bias),('prototypes',Q),('species_ids',classes)]:g.c(k,v)
    x=op('Reshape','roi_frames',C(np.array([-1,3,1728],np.int64)));x=op('Add',op('MatMul',x,'spatial'),'spatial_bias');x=op('Flatten',x,axis=1);z=op('Add',op('MatMul',x,'temporal'),'bias');norm=op('Sqrt',op('Max',op('ReduceSum',op('Mul',z,z),C(np.array([1],np.int64)),keepdims=1),C(np.float32(1e-8))));z=op('Div',z,norm);q=op('Reshape',op('MatMul',z,'prototypes'),C(np.array([0,len(classes),Q.shape[1]//len(classes)],np.int64)));op('ReduceMax',q,axes=[2],keepdims=0,out='species_scores');op('Gather','species_ids',op('ArgMax','species_scores',axis=1,keepdims=0),axis=0,out='species_id')
    return g.save(path,[('roi_frames',['batch',9,24,24])],[('species_scores',['batch',len(classes)]),('species_id',['batch'],7)])
def main():
    cv2.setNumThreads(1);t=time.perf_counter();rng=np.random.default_rng(1515);grid,detail,rows=data.labels();meta=json.loads((data.ATLAS/'meta.json').read_text());bg=data.training_backgrounds(rows,rng,1600);ids=[];keys=[];n=sum(len(v['clips']) for v in meta['classes'].values());X=np.empty((n,2,3,1728),np.float32);i=0
    for sid,v in meta['classes'].items():
        for key in v['clips']:
            rgba=np.load(data.ATLAS/(key+'.npz'))['rgba'];ids.append(int(sid));keys.append(key)
            for j in range(2):
                p,b=data.paste(rgba,bg[rng.integers(len(bg))],rng,False);X[i,j]=p.transpose(0,3,1,2).reshape(3,1728)/255.
            i+=1
    print('species data',X.shape,time.perf_counter()-t,flush=True);ids=np.asarray(ids);params=fit(X,ids);del X
    p=OUT/'species_768.onnx';m=export(params,p);m.update(samples=n*2,classes=len(params[-2]),projection=768,spatial=512,solve_seconds=params[-1]);del params
    # Same independent real evaluation scenes and same truth ROIs for both.
    fresh=json.loads((OUT/'new_labels.json').read_text());held=ev.oracle([r for r in grid if r['seq']==98800],rows);new=ev.oracle([r for r in fresh if r['seq']==200000],rows);details=[dict(r,objects=[v[1:] for v in r['objects']]) for r in detail if r['seq']==98800];temporal=[o for o in ev.oracle(details,rows) if o['temporal']];static=[dict(o,clip=np.repeat(o['clip'][-1:],3,axis=0)) for o in temporal]
    # New backgrounds and random orientations, same pose bank (not unseen poses).
    negatives=[r for r in fresh if r['seq'] in (125000,140000)];rng=np.random.default_rng(1729);sim=[]
    for sid,v in meta['classes'].items():
        for j in range(2):
            rgba=np.load(data.ATLAS/(rng.choice(v['clips'])+'.npz'))['rgba'];r=negatives[int(rng.integers(len(negatives)))];b=data.region(data.clip(r['seq'],r['frame']),int(rng.integers(16,240)),int(rng.integers(16,176)),32,32);q,_=data.paste(rgba,b,rng,False);sim.append(dict(species=int(sid),clip=q,temporal=True))
    classes=np.array([o['id'] for o in json.loads((OUT/'species_ids.json').read_text())]);res=dict(build=m,models={})
    for path in [pathlib.Path('/mnt/data/dq9_two_onnx/species.onnx'),p]:
        rt=Runtime(path,threads=2);metrics={k:ev.class_report(rt,v,classes) for k,v in [('heldout98800',held),('heldout200000',new),('true_temporal',temporal),('same_last_frame',static),('synthetic_new_background',sim)]};times=[]
        for o in held:
            t=time.perf_counter();ev.classifier(rt,[o['clip']]);times.append(time.perf_counter()-t)
        metrics['ms_median']=1000*float(np.median(times));res['models'][path.stem]=metrics;rt.close();print(path.name,{k:(v['top1'],v['n'],v.get('wollo_only_top1')) for k,v in metrics.items() if isinstance(v,dict)},flush=True)
    (OUT/'species_capacity_metrics.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':main()
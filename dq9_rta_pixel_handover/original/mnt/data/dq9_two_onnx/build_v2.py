"""Analytic alternative: bounded RBF detector and paired-background invariance.
The architecture remains two end-to-end ONNX models; no old proposals or SGD.
All v2 extra supervision comes from previously unused 150000/155000/170000/
190000/195000 clips and visual 78000 labels, not evaluation clips.
"""
import pathlib,json,time,collections
import numpy as np,cv2,scipy.linalg
from data import *
from build import OUT,export_detector,solve
from graph import Graph

def extra_negatives(rows,rng):
    X=[]
    # Reviewed lower-screen sheets: no visible wild monsters at these 20 timestamps.
    extra=[dict(seq=s,frame=f,objects=[],ignore=[]) for s in (150000,155000,170000,190000,195000) for f in range(s+60,s+300,60)]
    for r in extra:
        ims=clip(r['seq'],r['frame'])
        for i in range(420):
            k=int(rng.choice(SCALES));cx=int(rng.integers(0,256));cy=int(rng.integers(0,192));X.append(flat(region(ims,cx,cy,k,P)))
    # Hard negatives from v1 predictions on already visually annotated 78000 only.
    p=json.loads((OUT/'v1/predictions.json').read_text(encoding='utf-8'));hard=0
    for r in p:
        if (r['seq'],r['frame']) not in rows or r['seq']!=78000:continue
        l=rows[(r['seq'],r['frame'])];ims=clip(r['seq'],r['frame'])
        for d in r['detections']:
            x,y,w,h=d['box'];mx=x+w/2;my=y+h/2
            if any(iou(d['box'],v[1:])>.1 for v in l['objects']):continue
            for j in range(24):
                k=int(rng.choice(SCALES));cx=mx+rng.uniform(-.17,.17)*k;cy=my+rng.uniform(-.17,.17)*k
                if clean(l,cx,cy,k):X.append(flat(region(ims,cx,cy,k,P)));hard+=1
    (OUT/'extra_visual_training.json').write_text(json.dumps(extra,indent=2),encoding='utf-8')
    return np.array(X,np.float32),hard

def detector(X,Y,w,motion,nreal,rng):
    mu=X.mean(0);C=X-mu;e,V=np.linalg.eigh(C.T@C/len(C));idx=np.argsort(e)[-96:][::-1];A=(V[:,idx]/np.sqrt(e[idx]+.003)).astype(np.float32);a=-mu@A;Z=X@A+a;pos=Y[:,0]>0
    # Balanced centres drawn directly from positive/negative real/synthetic samples.
    real=np.arange(len(X))<nreal;extras=np.arange(len(X))>=len(X)-int((w==3.5).sum());p=[]
    for mask,n in [(pos&real,256),(pos&~real,256),(~pos&real,224),(~pos&~real&~extras,128),(extras,160)]:
        ids=np.flatnonzero(mask)
        if len(ids):p.extend(rng.choice(ids,min(n,len(ids)),replace=False))
    Q=Z[p].copy();temp=42.;B=(2*Q.T/temp).astype(np.float32);b=(-np.sum(Q*Q,axis=1)/temp).astype(np.float32);H=np.exp(np.minimum(Z@B+b-(Z*Z).sum(1)[:,None]/temp,0))
    weights=w.copy();weights[pos]*=weights[~pos].sum()/weights[pos].sum();W0,c0=solve(H,Y[:,:1],weights,.00015);W1,c1=solve(H[pos],Y[pos,1:5],w[pos],.0003);sel=pos&motion;W2,c2=solve(H[sel],Y[sel,5:7],w[sel],.0004)
    return (A,a,B,b,np.concatenate([W0,W1,W2],1),np.concatenate([c0,c1,c2])),temp,dict(samples=len(X),positive=int(pos.sum()),motion=int(sel.sum()),hidden=len(p))

def species_pair(U,y,meta):
    # Each ROM clip has two differently composited observations. Learn a space
    # with high between-clip signal and low within-clip (background) variation.
    X=U.reshape(-1,2,U.shape[1]);M=X.mean(1);D=(X[:,0]-X[:,1])/np.sqrt(2);mu=M.mean(0);C=M-mu;G=C.T@C/len(C);N=D.T@D/len(D);N.flat[::N.shape[0]+1]+=.003
    e,V=scipy.linalg.eigh(G,N,subset_by_index=[G.shape[0]-256,G.shape[0]-1],driver='gvx');A=(V[:,::-1]*np.sqrt(np.maximum(e[::-1],0)/(np.maximum(e[::-1],0)+.35))).astype(np.float32);a=-mu@A;Q=M@A+a;Q/=np.maximum(np.linalg.norm(Q,axis=1,keepdims=True),1e-6)
    ids=y[::2];classes=np.unique(ids);Qp=[];counts=[]
    for sid in classes:
        q=Q[ids==sid];counts.append(len(q));Qp.extend(np.concatenate([q,np.repeat(q[:1],48-len(q),axis=0)]))
    return A,a,np.asarray(Qp,np.float32).T.copy(),classes,counts

def export_pair(params,path):
    A,a,Q,classes,counts=params;g=Graph('DQ9TemporalSpeciesPairedBackgroundRBF');op=g.op;C=g.constant
    for k,v in [('A',A),('a',a),('prototypes',Q),('species_ids',classes)]:g.c(k,v)
    x=op('Flatten',op('AveragePool','roi_frames',kernel_shape=[2,2],strides=[2,2]),axis=1);z=op('Add',op('MatMul',x,'A'),'a');norm=op('Sqrt',op('Max',op('ReduceSum',op('Mul',z,z),C(np.array([1],np.int64)),keepdims=1),C(np.float32(1e-8))));z=op('Div',z,norm);q=op('MatMul',z,'prototypes');q=op('Reshape',q,C(np.array([0,len(classes),48],np.int64)));op('ReduceMax',q,axes=[2],keepdims=0,out='species_scores');op('Gather','species_ids',op('ArgMax','species_scores',axis=1,keepdims=0),axis=0,out='species_id')
    return g.save(path,[('roi_frames',['batch',9,24,24])],[('species_scores',['batch',len(classes)]),('species_id',['batch'],7)])

def main():
    cv2.setNumThreads(1);rng=np.random.default_rng(20261211);t=time.perf_counter();grid,detail,rows=labels();meta=json.loads((ATLAS/'meta.json').read_text(encoding='utf-8'));(X,Y,w,motion,nreal),(U,y),preview=synthetic_data(rows,ATLAS,rng);extra,hard=extra_negatives(rows,rng);X=np.concatenate([X,extra]);Y=np.concatenate([Y,np.zeros((len(extra),7),np.float32)]);w=np.r_[w,np.full(len(extra),3.5,np.float32)];motion=np.r_[motion,np.zeros(len(extra),bool)];seconds=time.perf_counter()-t;print('data',X.shape,U.shape,'extra',len(extra),'hard',hard,seconds,flush=True)
    t=time.perf_counter();p,temp,d=detector(X,Y,w,motion,nreal,rng);d['solve_seconds']=time.perf_counter()-t;d['real_samples']=nreal+len(extra);d['hard_negatives']=hard;d.update(export_detector(p,OUT/'detect_track.onnx',temp));print('detector',d,flush=True);del X,Y,w,motion,p,extra
    t=time.perf_counter();p=species_pair(U,y,meta);s=dict(samples=len(U),classes=len(p[3]),views=sum(p[4]),features=p[0].shape[1],solve_seconds=time.perf_counter()-t);s.update(export_pair(p,OUT/'species.onnx'));print('species',s,flush=True)
    (OUT/'build_metrics.json').write_text(json.dumps(dict(detector=d,species=s,data_seconds=seconds,gradient_updates=0,gpu_seconds=0,variant='bounded RBF detector and paired-background class prototypes'),indent=2),encoding='utf-8')

if __name__=='__main__':main()
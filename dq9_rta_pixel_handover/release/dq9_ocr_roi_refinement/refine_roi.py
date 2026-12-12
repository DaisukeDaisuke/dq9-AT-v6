"""Closed-form residual edit of the existing scale-specific ONNX ROI heads.

No gradients, no use of emulator RAM, no frame-specific inference rules.
The original shape, tracking and teacher encoder are preserved. This variant
only changes the first output row of k64_W and k64_bias.
"""
import argparse, hashlib, json, pathlib, sys
import cv2
import numpy as np
from scipy.linalg import solve

SCALES=(16,32,64)
FEATURES=('v2521','v2543','v2565')
HEADS=('v2522','v2544','v2566')

def load_support(kit):
    sys.path.insert(0,str(pathlib.Path(kit)/'mnt/data/dq9_dynamic_scale'))
    from prior_build import fields
    from proto import bs,vi,value
    from ort_native import Runtime
    return fields,bs,vi,value,Runtime

def tensors(graph,fields):
    out={}
    for k,v in fields(graph):
        if k!=5:continue
        a=list(fields(v));name=next(x.decode() for i,x in a if i==8)
        dtype={1:'<f4',7:'<i8',9:'?'}[next(x for i,x in a if i==2)]
        out[name]=np.frombuffer(next(x for i,x in a if i==9),dtype).reshape([x for i,x in a if i==1]).copy()
    return out

def make_trace(model,out,kit):
    fields,bs,vi,value,_=load_support(kit)
    original=next(v for k,v in fields(model.read_bytes()) if k==7)
    a=tensors(original,fields);ns=[v for k,v in fields(original) if k==1][:92]
    # Keep only the part required to obtain exact activations in ORT.
    used=set(x.decode() for n in ns for k,x in fields(n) if k==1)
    g=b''.join(bs(1,x) for x in ns)+bs(2,'ROI dense head trace')
    g+=b''.join(bs(5,t) for k,t in fields(original) if k==5 and next(x.decode() for i,x in fields(t) if i==8) in used)
    g+=bs(11,value('frames',[1,9,192,256]))
    for scale,name,head in zip(SCALES,FEATURES,HEADS):
        h,w=192//(scale//4)+1,256//(scale//4)+1
        g+=bs(12,value(name,[1,a[f'k{scale}_W'].shape[1],h,w]))+bs(12,value(head,[1,5,h,w]))
    g+=bs(12,value('v49',[4231,7]))
    out.write_bytes(vi(1,8)+bs(7,g)+bs(8,vi(2,13)))
    return a

def clip(folder,f):
    ims=[]
    for n in (f-20,f-10,f):
        im=cv2.imread(str(folder/f'frame-{n}.ppm'))
        if im is None or im.shape!=(384,256,3):raise ValueError(f'missing native frame {n}')
        ims.append(im[192:,:,::-1])
    return np.stack(ims).transpose(0,3,1,2).reshape(1,9,192,256).astype(np.float32)/255

def iou(a,b):
    a=np.asarray(a);b=np.asarray(b);inter=np.maximum(0,np.minimum(a[...,:2]+a[...,2:],b[:2]+b[2:])-np.maximum(a[...,:2],b[:2])).prod(-1)
    return inter/np.maximum(1e-6,a[...,2:].prod(-1)+b[2:].prod()-inter)

def boxes(anchors,head):
    k=anchors[:,2];cx=anchors[:,0]+k*head[:,1];cy=anchors[:,1]+k*head[:,2]
    w=k*np.clip(head[:,3],.15,1.4);h=k*np.clip(head[:,4],.15,1.4)
    x=np.clip(cx-w/2,0,256);y=np.clip(cy-h/2,0,192)
    return np.c_[x,y,np.clip(cx+w/2,0,256)-x,np.clip(cy+h/2,0,192)-y]

def edit(model,out,changes,kit):
    fields,bs,vi,_,_=load_support(kit);parts=[]
    for k,v in fields(model.read_bytes()):
        if k!=7:parts.append(vi(k,v) if isinstance(v,int) else bs(k,v));continue
        graph=[]
        for i,x in fields(v):
            if i==5:
                f=list(fields(x));name=next(y.decode() for j,y in f if j==8)
                if name in changes:x=b''.join(vi(j,y) if isinstance(y,int) else bs(j,changes[name].astype('<f4').tobytes() if j==9 else y) for j,y in f)
            graph.append(vi(i,x) if isinstance(x,int) else bs(i,x))
        parts.append(bs(k,b''.join(graph)))
    out.write_bytes(b''.join(parts))

def fit(kit,model,frames,labels,out,lam=.01):
    out.mkdir(parents=True,exist_ok=True);_,_,_,_,Runtime=load_support(kit)
    trace=out/'trace.onnx';a=make_trace(model,trace,kit);rt=Runtime(trace,2)
    labels=json.loads(labels.read_text(encoding='utf-8'));data={k:[] for k in SCALES}
    for row in labels['train']+labels.get('regression',[]):
        y=rt.run({'frames':clip(frames,row['frame'])},list(FEATURES)+list(HEADS))
        for scale,feat,head in zip(SCALES,FEATURES,HEADS):
            h=y[head][0].transpose(1,2,0).reshape(-1,5);x=y[feat][0].transpose(1,2,0).reshape(len(h),-1)
            anc=a['anchors'][a['anchors'][:,2]==scale];b=boxes(anc,h)
            ov=np.max([iou(b,o[1:]) for o in row['objects']],axis=0) if row['objects'] else np.zeros(len(b))
            pos=(ov>=.45);neg=(ov<.08)
            # Mine current hard misses/false positives. Include preservation
            # examples around the old decision boundary; don't edit box heads.
            pi=np.flatnonzero(pos);ni=np.flatnonzero(neg);ni=ni[np.argsort(-h[ni,0])[:80]]
            if len(pi):pi=pi[np.argsort(-(h[pi,0]+ov[pi]*.5))[:1]]
            sel=np.r_[pi,ni]
            if not len(sel):continue
            scores=h[sel,0];ispos=pos[sel]
            target=np.where(ispos,np.maximum(.76-scores,0),np.minimum(.48-scores,0))
            weight=np.ones(len(sel));weight[(~ispos)&(scores>.625)]=12
            if row['frame'] in {r['frame'] for r in labels.get('regression',[])}:weight[(~ispos)&(scores>.625)]=60
            data[scale].append((x[sel],target,ispos,weight))
    rt.close();changes={};stats={}
    for scale in SCALES:
        xx=np.concatenate([r[0] for r in data[scale]]);target=np.concatenate([r[1] for r in data[scale]]);pos=np.concatenate([r[2] for r in data[scale]])
        x=np.c_[xx,np.ones(len(xx))].astype(np.float64)
        # Per-class balance and small ridge displacement from original head.
        weight=np.concatenate([r[3] for r in data[scale]])
        d=np.where(pos,.25/max(1,pos.sum()),.75/max(1,(~pos).sum()))*weight;d/=d.sum()
        X=x*np.sqrt(d[:,None]);Y=target*np.sqrt(d)
        delta=X.T@solve(X@X.T+np.eye(len(X))*lam,Y,assume_a='pos') if len(X)<x.shape[1] else solve(X.T@X+np.eye(x.shape[1])*lam,X.T@Y,assume_a='pos')
        if scale!=64:delta[:]=0
        w=a[f'k{scale}_W'].copy();bias=a[f'k{scale}_bias'].copy();w[0,:,0,0]+=delta[:-1].astype(np.float32);bias[0]+=np.float32(delta[-1]);changes[f'k{scale}_W']=w;changes[f'k{scale}_bias']=bias
        stats[str(scale)]={'positive':int(pos.sum()),'negative':int((~pos).sum()),'delta_l2':float(np.linalg.norm(delta))}
    edit(model,out/'refined.onnx',changes,kit)
    # Export the same numeric edit to detector and raw teacher variants if supplied separately.
    np.savez(out/'head_patch.npz',**changes)
    (out/'fit.json').write_text(json.dumps({'lambda':lam,'scales':stats,'base_sha256':hashlib.sha256(model.read_bytes()).hexdigest(),'new_sha256':hashlib.sha256((out/'refined.onnx').read_bytes()).hexdigest(),'gradient_updates':0},indent=2),encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kit',type=pathlib.Path,required=True);p.add_argument('--model',type=pathlib.Path,required=True);p.add_argument('--frames',type=pathlib.Path,required=True);p.add_argument('--labels',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);p.add_argument('--lambda',dest='lam',type=float,default=.01);a=p.parse_args();fit(a.kit,a.model,a.frames,a.labels,a.out,a.lam)
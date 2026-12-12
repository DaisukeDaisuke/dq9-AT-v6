"""Directly expand the existing local RBF initializers; unchanged ONNX nodes.

Paired foreground/background centers have opposite output coefficients.
Compute coefficients once by a regularized linear system. No gradients,
new postprocessing, timestamp rules, or changes to the original builders.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import cv2
from scipy.linalg import solve
from baseline import P,K,Runtime,clip,boxes,state,detections,suppress
from refine_roi import tensors,iou
from build_open import fields,bs,vi,value,names
from proto import tensor

S=(16,32,64)
U=('v2508','v2530','v2552')
H=('v2522','v2544','v2566')
RAW=('v2507','v2529','v2551')
TAU=83.19999694824219
FIT=(20,30,35,40,50,60,75,150,175,235,245,275,285,425)
VAL=(15,55,180,325)
TEST=(470,535,615,655,665,705,710,735,750)
SRC='rta_refined_detector.onnx'

def graph(p):
    return next(v for k,v in fields(p.read_bytes()) if k==7)

def trace(path,outputs):
    g=graph(P/SRC)
    ns=[v for k,v in fields(g) if k==1]
    needed=set(outputs); sel=[]
    for n in reversed(ns):
        ins,outs=names(n)
        if needed.intersection(outs):
            sel.append(n);needed.update(ins)
    new=b''.join(bs(1,n) for n in reversed(sel))+bs(2,'direct basis trace')
    new+=b''.join(bs(5,t) for k,t in fields(g) if k==5 and next(x.decode() for i,x in fields(t) if i==8) in needed)
    new+=bs(11,value('frames',[1,9,192,256]))
    for s,u,h in zip(S,U,H):
        for key,c in ((u,128),(h,5)):
            if key in outputs:new+=bs(12,value(key,[1,c,192//(s//4)+1,256//(s//4)+1]))
    for s,key in zip(S,RAW):
        if key in outputs:new+=bs(12,value(key,[1,54,192//(s//4)+4,256//(s//4)+4]))
    path.write_bytes(vi(1,8)+bs(7,new)+bs(8,vi(2,13)))

def flat(v):
    return v[0].transpose(1,2,0).reshape(-1,v.shape[1])

def load(t):
    return np.fromfile(P/f'clips/{t}.raw',np.uint8).reshape(-1,192,512,3)

def rows():
    d=json.loads((P/'open_labels.json').read_text(encoding='utf-8'))
    return d['dev']+d['final_holdout']

def raw_flat(v):
    # Exactly the 54x4x4 receptive field of the original local U conv.
    z=np.lib.stride_tricks.sliding_window_view(v[0],(4,4),axis=(1,2))
    return z.transpose(1,2,0,3,4).reshape(-1,54*4*4)

def gather(atlas,raw=False):
    rng=np.random.default_rng(7294)
    a=tensors(graph(P/SRC),fields)
    keys=RAW if raw else U
    prefix='raw_basis' if raw else 'basis'
    trace(P/f'{prefix}_trace_fit.onnx',keys+H)
    trace(P/f'{prefix}_trace_local.onnx',keys)
    rt=Runtime(P/f'{prefix}_trace_fit.onnx',2)
    local=Runtime(P/f'{prefix}_trace_local.onnx',2)
    flatten=raw_flat if raw else flat
    dim=864 if raw else 128
    anc={s:a['anchors'][a['anchors'][:,2]==s] for s in S}
    data={s:[] for s in S};realpair={s:[] for s in S}
    synth={s:[] for s in S}; background=[]
    for t in FIT:
        im=load(t)
        for _,i,gt in [r for r in rows() if r[0]==t]:
            x=clip(im,i);y=rt.run({'frames':x},list(keys+H))
            if not gt:background.append((t,i,x))
            for s,u,h in zip(S,keys,H):
                z=flatten(y[u]);v=flat(y[h]);b=boxes(anc[s],v)
                ov=np.asarray([iou(b,o[1:]) for o in gt]).reshape(-1,len(b))
                q=ov.max(0) if len(ov) else np.zeros(len(b))
                # Keep every high-score anchor and a representative background
                # sample; unlabeled areas are preservation, not hard negatives.
                keep=np.unique(np.r_[np.flatnonzero(v[:,0]>=.35),rng.choice(len(z),min(192,len(z)),replace=False)])
                good=[]
                for o in ov:
                    best=np.argsort(-o)[:3]
                    best=best[o[best]>=.30]
                    good.extend(best.tolist())
                    for j in best[:1]:
                        bad=np.flatnonzero((q<.08)&(np.linalg.norm(anc[s][:,:2]-anc[s][j,:2],axis=1)<s*1.5))
                        if len(bad):
                            k=bad[np.argmin(((z[bad]-z[j])**2).sum(1))]
                            realpair[s].append((z[j],z[k]))
                good=np.unique(good).astype(int)
                keep=np.union1d(keep,good)
                pos=np.isin(keep,good)
                target=np.where(pos,np.maximum(.76-v[keep,0],0),0)
                data[s].append((z[keep],v[keep,0],target,pos))
        print('real',t,flush=True)
    if not background:raise RuntimeError('no background clips')
    meta=json.loads((atlas/'meta.json').read_text(encoding='utf-8'))
    provenance=[]
    for si,s in enumerate(S):
        # 11 species x 4 yaw views x 2 real backgrounds.
        for sid,cl in sorted(meta['classes'].items(),key=lambda q:int(q[0])):
            pose_keys=[k for k in cl['clips'] if '-stand-' in k and k.rsplit('-',1)[1] in ('0','2','4','6')][:4]
            if len(pose_keys)!=4:raise RuntimeError(f'insufficient poses {sid}: {pose_keys}')
            for key in pose_keys:
                with np.load(atlas/(key+'.npz'),allow_pickle=False) as f:rgba=f['rgba']
                for rep in range(2):
                    t,i,x=background[int(rng.integers(len(background)))]
                    base=x.copy()
                    # Use the true feature grid; no target timestamps or ROIs
                    # are inputs to the resulting model.
                    cand=np.flatnonzero((anc[s][:,0]>=s/2)&(anc[s][:,0]<=256-s/2)&
                         (anc[s][:,1]>=s/2+12)&(anc[s][:,1]<=192-s/2)&
                         ((anc[s][:,0]<80)|(anc[s][:,0]>176)))
                    j=int(rng.choice(cand));cx,cy=anc[s][j,:2]
                    side=round(s*(.70 if rep==0 else .95))
                    h,w=rgba.shape[1:3];ww=max(1,round(w*side/max(w,h)));hh=max(1,round(h*side/max(w,h)))
                    xx=int(cx)-ww//2;yy=int(cy)-hh//2
                    pos=base.copy()
                    for k in range(3):
                        a0=rgba[k,:,:,3:4].astype(np.float32)/255
                        c0=rgba[k,:,:,:3][:,:,::-1].astype(np.float32)/255*a0
                        v=cv2.resize(np.concatenate([c0,a0],2),(ww,hh),interpolation=cv2.INTER_AREA)
                        v=v.transpose(2,0,1)
                        sl=pos[0,k*3:k*3+3,yy:yy+hh,xx:xx+ww]
                        sl[:]=sl*(1-v[3:])+v[:3]
                    zp=flatten(local.run({'frames':pos},[keys[si]])[keys[si]])[j]
                    zn=flatten(local.run({'frames':base},[keys[si]])[keys[si]])[j]
                    synth[s].append((zp,zn))
                    provenance.append([s,int(sid),key,t,i,j,side])
        print('ROM pairs',s,len(synth[s]),flush=True)
    rt.close();local.close()
    result={}
    for s in S:
        for k,v in zip(('z','old','target','pos'),zip(*data[s])):
            result[f'{s}_{k}']=np.concatenate(v)
        result[f'{s}_rom']=np.asarray(synth[s],np.float32)
        result[f'{s}_real']=np.asarray(realpair[s],np.float32).reshape(-1,2,dim)
    np.savez_compressed(P/f'{prefix}_fit_data.npz',**result)
    (P/f'{prefix}_fit_provenance.json').write_text(json.dumps(dict(gradient_updates=0,fit_intervals=FIT,validation=VAL,test=TEST,pairs=provenance),indent=2),encoding='utf-8')

def kernel(z,c):
    z=np.asarray(z,np.float32);c=np.asarray(c,np.float32)
    dist=np.maximum((z*z).sum(1)[:,None]+(c*c).sum(1)[None,:]-2*z@c.T,0)
    return np.exp(-dist/TAU)

def design(z,pairs):
    return kernel(z,pairs[:,0])-kernel(z,pairs[:,1])

def calculate(mode,lam):
    a=tensors(graph(P/SRC),fields)
    with np.load(P/'basis_fit_data.npz',allow_pickle=False) as f:
        data=dict(f)
    weights={};stats={}
    for s in S:
        p=f'{s}_';z,old,target,pos=(data[p+k] for k in ('z','old','target','pos'))
        rom,real=data[p+'rom'],data[p+'real']
        pairs=rom if mode=='rom' else np.concatenate([rom,real])
        x=design(z,pairs)
        xp=design(rom[:,0],pairs);xn=design(rom[:,1],pairs)
        # Preserve all old anchor outputs except explicit positive targets.
        # Paired synthesis targets are differences, not absolute labels for
        # a background crop that might itself contain an unknown actor.
        w=np.where(pos, .25/max(1,pos.sum()), .75/max(1,(~pos).sum()))
        # High scoring baseline candidates are especially important to keep.
        w[(~pos)&(old>=.45)]*=3
        w=w/w.sum()
        X=np.concatenate([x*np.sqrt(w[:,None]),(xp-xn)*np.sqrt(.15/len(rom)),xn*np.sqrt(.1/len(rom))]).astype(np.float64)
        Y=np.r_[target*np.sqrt(w),np.full(len(rom),.30*np.sqrt(.15/len(rom))),np.zeros(len(rom))]
        coeff=solve(X.T@X+lam*np.eye(X.shape[1]),X.T@Y,assume_a='pos')
        B=a[f'k{s}_B'];b=a[f'k{s}_b'];W=a[f'k{s}_W']
        centers=np.concatenate([pairs[:,0],pairs[:,1]])
        weights[f'k{s}_B']=np.concatenate([B,(2*centers/TAU)[:,:,None,None].astype(np.float32)])
        weights[f'k{s}_b']=np.r_[b,-(centers*centers).sum(1)/TAU].astype(np.float32)
        extra=np.zeros((5,len(centers),1,1),np.float32)
        extra[0,:,0,0]=np.r_[coeff,-coeff]
        # Original last five features are the temporal head; keep them last.
        weights[f'k{s}_W']=np.concatenate([W[:,:len(B)],extra,W[:,len(B):]],axis=1)
        dz=x@coeff
        stats[str(s)]=dict(rom_pairs=len(rom),real_pairs=len(real),bases_added=len(centers),positive_count=int(pos.sum()),preserve_count=int((~pos).sum()),pair_distance_median=float(np.median(np.linalg.norm(rom[:,0]-rom[:,1],axis=1))),coeff_l2=float(np.linalg.norm(coeff)),mean_positive_change=float(dz[pos].mean()) if pos.any() else None,negative_abs_p95=float(np.quantile(abs(dz[~pos]),.95)),synthetic_contrast=float(np.mean((xp-xn)@coeff)))
    return weights,stats

def export(src,dst,weights,strength=1.):
    g=graph(src); orig=tensors(g,fields)
    repl={}
    for k,v in weights.items():
        v=v.copy()
        if k.endswith('_W'):
            n=orig[k].shape[1]-5
            v[:,n:-5]*=strength
        repl[k]=v
    parts=[]
    for k,v in fields(src.read_bytes()):
        if k!=7:parts.append(vi(k,v) if isinstance(v,int) else bs(k,v));continue
        gg=[]
        for j,x in fields(v):
            if j==5:
                name=next(y.decode() for l,y in fields(x) if l==8)
                if name in repl:x=tensor(name,repl[name])
            gg.append(vi(j,x) if isinstance(x,int) else bs(j,x))
        parts.append(bs(k,b''.join(gg)))
    dst.write_bytes(b''.join(parts))
    new=graph(dst)
    if [x for k,x in fields(g) if k==1]!=[x for k,x in fields(new) if k==1]:
        raise RuntimeError('graph nodes changed')
    before={next(y.decode() for l,y in fields(x) if l==8):x for k,x in fields(g) if k==5}
    after={next(y.decode() for l,y in fields(x) if l==8):x for k,x in fields(new) if k==5}
    if set(before)!=set(after) or set(k for k in before if before[k]!=after[k])!=set(repl):
        raise RuntimeError('unexpected initializer changes')

def evaluate(path,groups):
    rt=Runtime(path,2);results={}
    for name,ts in groups.items():
        rec=[]
        for t in ts:
            im=load(t)
            rr=[r for r in rows() if r[0]==t] if t!=248.6 else [[t,2,[[-1,190,106,24,42]]]]
            for _,i,gt in rr:
                y=rt.run(dict(frames=clip(im,i),threshold=np.array([.625],np.float32),**state()),['boxes','scores','valid'])
                ds=suppress(detections(y));unmatched=set(range(len(gt)))
                for q in ds:
                    j=max(unmatched,key=lambda j:iou(q['box'],gt[j][1:]),default=None)
                    if j is not None and iou(q['box'],gt[j][1:])>=.3:unmatched.remove(j)
                b=y['boxes'].copy();b[:,2:]-=b[:,:2]
                rec.append(dict(t=t,i=i,tp=len(gt)-len(unmatched),fp=len(ds)-len(gt)+len(unmatched),fn=len(unmatched),ious=[float(iou(b,o[1:]).max()) for o in gt],detections=ds))
        all_iou=[v for r in rec for v in r['ious']]
        results[name]=dict(**{k:sum(r[k] for r in rec) for k in ('tp','fp','fn')},frames=len(rec),top96=float(np.mean(all_iou)) if all_iou else None,records=rec)
    rt.close()
    return results

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fit',action='store_true');ap.add_argument('--evaluate',action='store_true')
    ap.add_argument('--atlas',type=Path,default=P/'basis_atlas')
    opt=ap.parse_args()
    if opt.fit:gather(opt.atlas)
    summary={}
    groups=dict(validation=VAL,test=TEST,review=[248.6])
    if opt.evaluate:
        summary['base']=evaluate(P/SRC,groups)
        print('base',{k:{x:v[x] for x in ('tp','fp','fn','top96')} for k,v in summary['base'].items()},flush=True)
    for mode in ('rom','mixed'):
        for lam in (.0005,.005):
            key=f'{mode}_{lam}'
            wp=P/f'basis_{key}.npz'
            if opt.fit:
                weights,stat=calculate(mode,lam)
                np.savez_compressed(wp,**weights)
                (P/f'basis_{key}_stats.json').write_text(json.dumps(stat,indent=2),encoding='utf-8')
            else:
                with np.load(wp,allow_pickle=False) as f:weights=dict(f)
            for strength in (.25,.5,1.):
                name=f'basis_{key}_{strength}'
                path=P/(name+'.onnx')
                export(P/SRC,path,weights,strength)
                if opt.evaluate:
                    summary[name]=evaluate(path,groups)
                    print(name,{k:{x:v[x] for x in ('tp','fp','fn','top96')} for k,v in summary[name].items()},flush=True)
    if opt.evaluate:(P/'direct_basis_audit.json').write_text(json.dumps(summary,ensure_ascii=False,allow_nan=False),encoding='utf-8')

if __name__=='__main__':main()
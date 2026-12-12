"""Directly construct an external-ROI matcher preserving the real-domain adapter.

The foreground head is a class-balanced, regularized linear solve, not
gradient learning. It competes with background; species cosine scores
retain their own semantics. All real fit sources are the original fit split.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import cv2
from scipy.linalg import solve
from species_common import (P,K,Runtime,ENC,HOLD,fields,bs,vi,node,tensor,value,
                            crop,embeddings,visible,iou,read,proposals)
from species_common import Classifier as Base

WEIGHTS='species_adapted_weights.npz'
MODEL='species_adapted.onnx'

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)
def adapter():
    g=next(v for k,v in fields((P/'open_rta_refined.onnx').read_bytes()) if k==7)
    for k,v in fields(g):
        if k!=5:continue
        f=list(fields(v));name=next(x.decode() for k,x in f if k==8)
        if name=='real_domain_adapter':
            return np.frombuffer(next(x for k,x in f if k==9),'<f4').reshape(768,768).copy()
    raise ValueError('Original domain adapter not found')

def fit(atlas):
    rng=np.random.default_rng(826)
    A=adapter();enc=Runtime(P/ENC,2)
    data=json.loads((P/'open_labels.json').read_text(encoding='utf-8'))
    train=[r for r in data['dev'] if r[0] not in HOLD]
    prior=json.loads((P/'species_fit_provenance.json').read_text(encoding='utf-8'))
    raw_bg=[];positives=[];neg=[];meta=[]
    for t,i,gt in train:
        im=read(t)[i,:,256:]
        # Jitter around whole visible annotation, not fragments. -1 labels
        # are allowed for foreground but never for a species target.
        for o in gt:
            b=visible(o[1:]);x,y,ww,hh=b
            for dx,dy,sz in [(0,0,1),(-.08,0,1),(0,.08,1),(.06,-.06,1.12)]:
                c=visible([x+dx*ww+(1-sz)*ww/2,y+dy*hh+(1-sz)*hh/2,ww*sz,hh*sz])
                if min(c[2:])>2:positives.append(crop(im,c));meta.append([t,i,o[0],c.tolist()])
        for _ in range(6):
            s=int(rng.choice([16,24,32,48]));x=int(rng.integers(0,256-s));y=int(rng.integers(36,192-s));b=np.array([x,y,s,s])
            if any(iou(b[None],visible(o[1:]))[0]>0 for o in gt):continue
            raw_bg.append(cv2.resize(im[y:y+s,x:x+s],(24,24),interpolation=cv2.INTER_AREA)[:,:,::-1])
    for t,i,src,b in prior['negative_crops']:
        neg.append(crop(read(t)[i,:,256:],b))
    # Full historical teacher triples, unchanged, not subsampled.
    raw=[];ids=[]
    with np.load(P/'backup/teacher/bank.npz',allow_pickle=False) as z:
        off=0
        for sid,n in zip(z['ids'],z['valid'].sum(1)):
            raw.extend(z['x'][off:off+n].astype(np.float32)/255);off+=n
            ids.extend([int(sid)]*int(n))
    # Additional teacher classes: real ROM animation frames composited
    # against a shared background. Include repeated pose as a single-frame view.
    md=json.loads((atlas/'meta.json').read_text(encoding='utf-8'))
    synthetic=[]; paired=[]
    for sid,cl in sorted(md['classes'].items(),key=lambda kv:int(kv[0])):
        for key in cl['clips'][::2]:
            with np.load(atlas/(key+'.npz'),allow_pickle=False) as ar: aa=ar['rgba']
            union=np.max(aa[:,:,:,3],axis=0);x,y,ww,hh=cv2.boundingRect(union)
            if min(ww,hh)<=0:continue
            aa=aa[:,y:y+hh,x:x+ww]
            for j in range(3):
                b=raw_bg[int(rng.integers(len(raw_bg)))].astype(np.float32)
                scale=rng.uniform(18,22)/max(ww,hh);sw=max(1,round(ww*scale));sh=max(1,round(hh*scale))
                x=(24-sw)//2;y=(24-sh)//2
                frames=[]; gain=float(rng.uniform(.8,1.14))
                for a in aa:
                    alpha=a[:,:,3:4].astype(np.float32)/255
                    u=cv2.resize(np.concatenate([a[:,:,2::-1]*alpha,alpha],2),(sw,sh),interpolation=cv2.INTER_AREA)
                    im=b.copy();im[y:y+sh,x:x+sw]=np.clip(im[y:y+sh,x:x+sw]*(1-u[:,:,3:])+u[:,:,:3]*gain,0,255)
                    frames.append(im.transpose(2,0,1))
                x3=np.concatenate(frames).astype(np.float32)/255
                if j==0:x3=np.tile(x3[6:9],(3,1,1))
                raw.append(x3);ids.append(int(sid))
                synthetic.append(x3);paired.append(np.tile(b.transpose(2,0,1),(3,1,1))/255)
    ids=np.asarray(ids,np.int64); z=embeddings(enc,np.asarray(raw,np.float32))
    # Direct foreground solve. Treat synthetic pairs as contrast, not independent
    # real labels. Real unmatched proposal crops are weak negatives.
    pos=unit(embeddings(enc,np.asarray(positives,np.float32))@A)
    neg=unit(embeddings(enc,np.asarray(neg,np.float32))@A)
    syn=unit(embeddings(enc,np.asarray(synthetic,np.float32))@A)
    pair=unit(embeddings(enc,np.asarray(paired,np.float32))@A)
    enc.close()
    # Fit per category to equal total weights; explicit background target.
    X=np.concatenate([pos,neg,syn,pair]).astype(np.float64)
    y=np.r_[np.ones(len(pos)),np.zeros(len(neg)),np.ones(len(syn)),np.zeros(len(pair))]
    weight=np.repeat([.30/len(pos),.30/len(neg),.20/len(syn),.20/len(pair)],[len(pos),len(neg),len(syn),len(pair)])
    X=np.c_[X,np.ones(len(X))]
    diff=np.c_[syn-pair,np.zeros(len(syn))].astype(np.float64)
    gram=X.T@(weight[:,None]*X)+.10/len(diff)*(diff.T@diff)
    rhs=X.T@(weight*y)+.10*diff.mean(0)
    reg=np.eye(X.shape[1])*.01;reg[-1,-1]=1e-6
    coef=solve(gram+reg,rhs,assume_a='pos').astype(np.float32)
    unique=np.unique(ids);count=[int((ids==i).sum()) for i in unique]
    # Keep all views and mask padding. Different view counts are explicit.
    bank=np.zeros((len(unique),max(count),z.shape[1]),np.float32)
    valid=np.zeros(bank.shape[:2],bool)
    for k,sid in enumerate(unique):
        q=z[ids==sid];bank[k,:len(q)]=q;valid[k,:len(q)]=True
    np.savez_compressed(P/WEIGHTS,ids=unique,bank=bank,valid=valid,adapter=A,foreground=coef)
    (P/'species_adapted_fit.json').write_text(json.dumps(dict(gradient_updates=0,fit_intervals=sorted({r[0] for r in train}),positive_crops=meta,weak_negatives=len(neg),synthetic_pairs=len(syn),view_counts=dict(zip(map(int,unique),count)),ridge=.01),indent=2),encoding='utf-8')

def export(path=P/MODEL):
    with np.load(P/WEIGHTS,allow_pickle=False) as w:ids,bank,valid,A,c=(w[k] for k in ('ids','bank','valid','adapter','foreground'))
    g=next(v for k,v in fields((P/ENC).read_bytes()) if k==7)
    ns=[v for k,v in fields(g) if k==1]
    ini={'sa_A':A,'sa_eps':np.array(1e-8,np.float32),'sa_ax':np.array([1],np.int64),
         'sa_floor':np.array(-2,np.float32),'sa_flat_shape':np.array([-1,768],np.int64),
         'sa_n':np.array([-1],np.int64),
         'sa_w':c[:-1,None].copy(),'sa_b':np.array([c[-1]],np.float32)}
    ns.extend([node('MatMul',['embedding','sa_A'],'sa_a'),
               node('Mul',['sa_a','sa_a'],'sa_sq'),
               node('ReduceSum',['sa_sq','sa_ax'],'sa_norm2',keepdims=1),
               node('Max',['sa_norm2','sa_eps'],'sa_safe'),
               node('Sqrt',['sa_safe'],'sa_norm'),
               node('Div',['sa_a','sa_norm'],'sa_q'),
               node('Reshape',['teacher_embedding','sa_flat_shape'],'sa_flat_bank'),
               node('Transpose',['sa_flat_bank'],'sa_bank',perm=[1,0]),
               node('MatMul',['sa_q','sa_bank'],'sa_dot'),
               node('Shape',['teacher_valid'],'sa_bank_shape'),
               node('Concat',['sa_n','sa_bank_shape'],'sa_shape',axis=0),
               node('Reshape',['sa_dot','sa_shape'],'sa_views'),
               node('Where',['teacher_valid','sa_views','sa_floor'],'sa_mask'),
               node('ReduceMax',['sa_mask'],'candidate_scores',axes=[2],keepdims=0),
               node('MatMul',['sa_q','sa_w'],'sa_raw_foreground'),
               node('Add',['sa_raw_foreground','sa_b'],'sa_fg2'),
               node('Squeeze',['sa_fg2','sa_ax'],'foreground')])
    graph=b''.join(bs(1,n) for n in ns)+bs(2,'External ROI adapted teacher and direct foreground head')
    graph+=b''.join(bs(5,v) for k,v in fields(g) if k==5)
    graph+=b''.join(bs(5,tensor(k,v)) for k,v in ini.items())
    graph+=bs(11,value('roi_frames',['N',9,24,24]))
    graph+=bs(11,value('teacher_embedding',['C','V',768]))+bs(11,value('teacher_valid',['C','V'],9))
    graph+=bs(12,value('candidate_scores',['N','C']))+bs(12,value('foreground',['N']))
    path.write_bytes(vi(1,8)+bs(7,graph)+bs(8,vi(2,13)))
    print('adapted classifier',hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)

class Adapted(Base):
    def __init__(self,extra_banks=()):
        with np.load(P/WEIGHTS,allow_pickle=False) as w:
            bank={int(i):w['bank'][k,w['valid'][k]].copy() for k,i in enumerate(w['ids'])}
        if extra_banks:
            from replay_ocr import Banks
            enc=Runtime(P/ENC,2)
            try:
                extra=Banks(enc,extra_banks); ids=sorted(extra.rows)
                if ids:
                    (v,z),missing=extra.get(ids)
                    if missing:raise ValueError(f'Invalid extra bank: {missing}')
                    for k,i in enumerate(ids):
                        bank[i]=np.concatenate([bank[i],z[k,v[k]]]) if i in bank else z[k,v[k]].copy()
            finally:enc.close()
        self.ids=sorted(bank); width=max(map(len,bank.values()))
        self.bank=np.zeros((len(bank),width,768),np.float32);self.valid=np.zeros((len(bank),width),bool)
        for k,i in enumerate(self.ids):
            n=len(bank[i]);self.bank[k,:n]=bank[i];self.valid[k,:n]=True
        self.rt=Runtime(P/MODEL,2)
    def scores(self,im,ds):
        if not ds:return
        x=np.stack([q['_crop'] if '_crop' in q else crop(im,q['box']) for q in ds])
        y=self.rt.run({'roi_frames':x,'teacher_embedding':self.bank,'teacher_valid':self.valid},['candidate_scores','foreground'])
        for q,s,fg in zip(ds,y['candidate_scores'],y['foreground']):
            q.update(candidate_scores={str(i):float(v) for i,v in zip(self.ids,s)},foreground=float(fg),background_similarity=1-float(fg))
    def decide(self,q,allowed,min_similarity=.20,min_margin=.025,bg_margin=0.):
        missing=sorted(set(allowed)-set(self.ids));q['missing_species']=missing
        ranks=sorted(((int(k),s) for k,s in q['candidate_scores'].items() if int(k) in allowed),key=lambda x:-x[1])
        if not ranks:q.update(species=None,status='missing-teachers');return
        sid,best=ranks[0]
        rival=max([s for k,s in q['candidate_scores'].items() if int(k)!=sid],default=-2.)
        fg=1-q['background_similarity'];gap=fg-.5
        # Scores of two different heads are not subtracted from each other.
        known=not missing and best>=min_similarity and best-rival>=min_margin and gap>=bg_margin
        q.update(similarity=best,margin=best-rival,foreground=fg,background_gap=gap,
                 unknown_score=max(min_similarity,rival+min_margin),
                 species=sid if known else None,status='known' if known else ('missing-teachers' if missing else 'unknown'))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--fit',action='store_true');ap.add_argument('--atlas',type=Path,default=P/'vision_atlas');a=ap.parse_args()
    if a.fit:fit(a.atlas)
    export()
"""Shared external-ROI classification. Zero gradient updates.

The detector's proposal score and ROM hint are diagnostics, never votes.
A single-frame crop is repeated only to satisfy the historical encoder shape.
Actual distinct-time observations are aggregated by the host, not fabricated.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
from baseline import P, K, Runtime, clip, state
from build_open import fields,bs,vi,node,tensor,value
from vision_quality import HOLD, visible, iou, read

N=96
ENC='generated/mnt/data/dq9_dynamic_teacher/encoder.onnx'
WEIGHTS='species_common_weights.npz'
MODEL='species_common.onnx'

def crop(im,b):
    # b is visible xywh in native pixels. Explicit border behavior.
    x,y,w,h=map(float,b)
    side=max(4,w,h)*1.12
    cx=x+w/2; cy=y+h/2
    u=(np.arange(24,dtype=np.float32)+.5)*side/24-side/2
    mx,my=np.meshgrid(u+cx-.5,u+cy-.5)
    rgb=cv2.remap(im,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[:,:,::-1]
    return np.tile(rgb.transpose(2,0,1),(3,1,1)).astype(np.float32)/255

def crops(im,boxes):
    return np.stack([crop(im,b) for b in boxes]) if len(boxes) else np.zeros((0,9,24,24),np.float32)

def embeddings(enc,x):
    return np.concatenate([enc.run({'roi_frames':x[i:i+128]},['embedding'])['embedding'] for i in range(0,len(x),128)])

def proposals(det,rom,a,i,mix=True):
    y=det.run(dict(frames=clip(a,i),threshold=np.array([.625],np.float32),**state()),['boxes','scores','valid'])
    b=y['boxes'].copy();b[:,2:]-=b[:,:2]
    out=[]
    for j in range(64 if mix else 96):
        q=visible(b[j])
        if min(q[2:])>=2 and np.isfinite(q).all():
            out.append(dict(box=q.tolist(),source='roi',proposal_score=float(y['scores'][j]),old_valid=bool(y['valid'][j]),species_hint=None))
    if mix:
        rgb=a[i,:,256:,::-1].transpose(2,0,1)[None].astype(np.float32)/255
        y=rom.run({'frame':rgb},['boxes','scores','species_hint'])
        for j in range(32):
            q=visible(y['boxes'][j])
            if min(q[2:])>=2 and np.isfinite(q).all():
                out.append(dict(box=q.tolist(),source='rom',proposal_score=float(y['scores'][j]),old_valid=False,species_hint=int(y['species_hint'][j])))
    return out

def fit(atlas):
    # Neither HOLD nor final_holdout nor the 249 s review are used in weights.
    rng=np.random.default_rng(395)
    labels=json.loads((P/'open_labels.json').read_text(encoding='utf-8'))
    train=[r for r in labels['dev'] if r[0] not in HOLD]
    det=Runtime(P/'rta_refined_detector.onnx',2); rom=Runtime(P/'vision_rom_proposal.onnx',2)
    enc=Runtime(P/ENC,2)
    neg=[]; bg=[]; provenance=[]
    try:
        for t,i,gt in train:
            a=read(t); im=a[i,:,256:]
            boxes=np.asarray([visible(o[1:]) for o in gt],float).reshape(-1,4)
            # Mine both proposal paths. A low overlap alone is not enough:
            # reject any candidate whose expanded crop intersects an annotated object.
            ds=proposals(det,rom,a,i)
            for q in ds:
                x,y,w,h=q['box']; side=max(4,w,h)*1.12
                sq=np.array([x+w/2-side/2,y+h/2-side/2,side,side])
                if any(iou(sq[None],b)[0]>0 for b in boxes):continue
                # Labels may be incomplete; these are weak non-target examples.
                # Keep diverse positions, limit the number per frame/path.
                if sum(v[0]==t and v[1]==i and v[2]==q['source'] for v in provenance)>=8:continue
                neg.append(crop(im,q['box']));provenance.append((t,i,q['source'],q['box']))
            # Background for synthetic ROM composites, sampled only from fit.
            for _ in range(8):
                s=int(rng.choice([20,32,48]));x=int(rng.integers(0,256-s));y=int(rng.integers(36,192-s))
                b=np.array([x,y,s,s])
                if any(iou(b[None],o)[0]>0 for o in boxes):continue
                bg.append(cv2.resize(im[y:y+s,x:x+s],(24,24),interpolation=cv2.INTER_AREA)[:,:,::-1])
        # existing bank stays untouched; use current-frame view of every pose.
        xs=[]; ys=[]
        with np.load(P/'backup/teacher/bank.npz',allow_pickle=False) as a:
            ids=a['ids']; count=a['valid'].sum(1); off=0
            for sid,n in zip(ids,count):
                x=a['x'][off:off+n,6:9].astype(np.float32)/255;off+=n
                xs.extend(np.tile(x,(1,3,1,1)));ys.extend([int(sid)]*int(n))
        # Add missing species and additional views from actual alpha renderer.
        # Same foreground over several fit-only backgrounds, and paired
        # background crops, without optimizing the encoder.
        meta=json.loads((atlas/'meta.json').read_text(encoding='utf-8'))
        for sid,cl in sorted(meta['classes'].items(),key=lambda x:int(x[0])):
            for key in cl['clips'][::2]:
                with np.load(atlas/(key+'.npz'),allow_pickle=False) as ar: raw=ar['rgba'][2]
                x,y,ww,hh=cv2.boundingRect(raw[:,:,3])
                if min(ww,hh)<1:continue
                raw=raw[y:y+hh,x:x+ww]; alpha=raw[:,:,3:4].astype(np.float32)/255
                prem=np.concatenate([raw[:,:,2::-1].astype(np.float32)*alpha,alpha],2)
                for j in range(4):
                    b=bg[int(rng.integers(len(bg)))].copy().astype(np.float32)
                    s=rng.uniform(18,23)/max(ww,hh); sw=max(1,round(ww*s)); sh=max(1,round(hh*s))
                    u=cv2.resize(prem,(sw,sh),interpolation=cv2.INTER_AREA)
                    x=(24-sw)//2;y=(24-sh)//2
                    gain=float(rng.uniform(.78,1.17))
                    b[y:y+sh,x:x+sw]=np.clip(b[y:y+sh,x:x+sw]*(1-u[:,:,3:])+u[:,:,:3]*gain,0,255)
                    xs.append(np.tile(b.transpose(2,0,1),(3,1,1))/255);ys.append(int(sid))
        # Record original model and explicit competitive background prototypes.
        # No assumed posterior probabilities; nearest prototype similarities.
        x=np.asarray(xs,np.float32);y=np.asarray(ys,np.int64)
        pos=embeddings(enc,x)
        neg=embeddings(enc,np.asarray(neg,np.float32))
        ids=np.unique(y)
        counts=[int((y==i).sum()) for i in ids]
        # Equal-size deterministic sample per class avoids max-score advantage.
        size=min(128,min(counts))
        bank=np.stack([pos[rng.choice(np.flatnonzero(y==i),size,replace=False)] for i in ids])
        np.savez_compressed(P/WEIGHTS,ids=ids,bank=bank,background=neg)
        (P/'species_fit_provenance.json').write_text(json.dumps(dict(gradient_updates=0,fit_frames=len(train),fit_intervals=sorted({r[0] for r in train}),heldout=sorted(HOLD),ids=ids.tolist(),views_per_species=size,negatives=len(neg),negative_crops=provenance,weak_negative_labels=True),ensure_ascii=False,indent=2),encoding='utf-8')
    finally:
        det.close();rom.close();enc.close()

def export(path=P/MODEL,weights=P/WEIGHTS):
    with np.load(weights,allow_pickle=False) as z: ids,bank,bg=z['ids'],z['bank'],z['background']
    g=next(v for k,v in fields((P/ENC).read_bytes()) if k==7)
    ns=[v for k,v in fields(g) if k==1]
    ini={'sc_bank':bank.reshape(-1,bank.shape[-1]).T.copy(),
         'sc_background':bg.T.copy(),'sc_shape':np.array([-1,len(ids),bank.shape[1]],np.int64)}
    ns.extend([node('MatMul',['embedding','sc_bank'],'sc_dot'),
               node('Reshape',['sc_dot','sc_shape'],'sc_views'),
               node('ReduceMax',['sc_views'],'candidate_scores',axes=[2],keepdims=0),
               node('MatMul',['embedding','sc_background'],'sc_bg'),
               node('ReduceMax',['sc_bg'],'background_similarity',axes=[1],keepdims=0)])
    graph=b''.join(bs(1,n) for n in ns)+bs(2,'Shared ROI competitive teacher classifier')
    graph+=b''.join(bs(5,v) for k,v in fields(g) if k==5)
    graph+=b''.join(bs(5,tensor(k,v)) for k,v in ini.items())
    graph+=bs(11,value('roi_frames',['N',9,24,24]))
    graph+=bs(12,value('candidate_scores',['N',len(ids)]))+bs(12,value('background_similarity',['N']))
    path.write_bytes(vi(1,8)+bs(7,graph)+bs(8,vi(2,13)))
    print('shared classifier',hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)

class Classifier:
    def __init__(self):
        self.ids=np.load(P/WEIGHTS,allow_pickle=False)['ids'].tolist()
        self.rt=Runtime(P/MODEL,2)
    def close(self):self.rt.close()
    def scores(self,im,ds):
        if not ds:return
        y=self.rt.run({'roi_frames':crops(im,[q['box'] for q in ds])},['candidate_scores','background_similarity'])
        for q,s,bg in zip(ds,y['candidate_scores'],y['background_similarity']):
            q.update(candidate_scores={str(i):float(v) for i,v in zip(self.ids,s)},background_similarity=float(bg))
    def decide(self,q,allowed,min_similarity=.20,min_margin=.025,bg_margin=.0):
        missing=sorted(set(allowed)-set(self.ids))
        q['missing_species']=missing
        # Keep competing scores even when no species can be committed.
        ranks=sorted(((int(k),s) for k,s in q['candidate_scores'].items() if int(k) in allowed),key=lambda x:-x[1])
        if not ranks:q.update(species=None,status='missing-teachers');return
        sid,best=ranks[0]
        # Non-route teachers remain competitors, not forced known IDs.
        rival=max([s for k,s in q['candidate_scores'].items() if int(k)!=sid],default=-2.)
        margin=best-rival
        gap=best-q['background_similarity']
        q.update(similarity=best,margin=margin,background_gap=gap,unknown_score=max(min_similarity,rival+min_margin,q['background_similarity']+bg_margin))
        known=not missing and best>=min_similarity and margin>=min_margin and gap>=bg_margin
        q.update(species=sid if known else None,status='known' if known else ('missing-teachers' if missing else 'unknown'))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--fit',action='store_true');ap.add_argument('--atlas',type=Path,default=P/'vision_atlas');a=ap.parse_args()
    if a.fit:fit(a.atlas)
    export()
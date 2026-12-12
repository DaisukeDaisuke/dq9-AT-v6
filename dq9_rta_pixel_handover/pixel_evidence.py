"""Zero-gradient pixel hypothesis verifier. Diagnostic until independently calibrated.
One fixed observed patch and weight mask per proposal, shared by all hypotheses.
Template bank reconstructed from the stored projection weights, not learned.
"""
import argparse, hashlib, json
from pathlib import Path
import cv2
import numpy as np
from scipy.special import logsumexp
from baseline import P, Runtime
from build_open import bs, vi, node, tensor, value

D=768
TAU=.003
MODEL='pixel_evidence.onnx'

def templates():
    with np.load(P/'vision_rom_weights.npz',allow_pickle=False) as z:
        U,F,ids=z['U'],z['F'],z['ids']
    a=np.clip(1-U/U.max(1,keepdims=True),0,1)
    F=F.reshape(-1,3,256)
    # F is the orthogonal projection of premultiplied RGB onto U-perp.
    # On transparent pixels, the original premultiplied color is exactly zero.
    transparent=a<1e-5
    v=U*transparent
    coef=-(F*v[:,None]).sum(2)/np.maximum((v*v).sum(1)[:,None],1e-12)
    prem=F+coef[:,:,None]*U[:,None]
    if np.max(np.abs(prem*transparent[:,None]))>2e-5:
        raise ValueError('Cannot recover transparent color from projection')
    prem=np.clip(prem,0,a[:,None])
    A=[];C=[];I=[]
    # Fixed nuisance grid, equal per-pose prior; retain all species.
    variants=[(1,0,0),(.85,0,0),(1.15,0,0),(1,-1,0),(1,1,0),(1,0,-1),(1,0,1)]
    for j,sid in enumerate(ids):
        im=np.concatenate([prem[j].reshape(3,16,16).transpose(1,2,0),a[j].reshape(16,16,1)],2)
        for scale,dx,dy in variants:
            m=np.array([[scale,0,7.5*(1-scale)+dx],[0,scale,7.5*(1-scale)+dy]],np.float32)
            q=cv2.warpAffine(im,m,(16,16),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            A.append(np.tile(q[:,:,3].ravel(),3))
            C.append(q[:,:,:3].transpose(2,0,1).ravel())
            I.append(sid)
    return np.asarray(A,np.float32),np.asarray(C,np.float32),np.asarray(I,np.int64)

def export(path=P/MODEL):
    A,U,ids=templates()
    ini={k:np.ascontiguousarray(v.T) for k,v in
         dict(A=A,A2=A*A,U=U,AU=A*U,U2=U*U).items()}
    ini.update(ax=np.array([1],np.int64),two=np.array(2,np.float32),
               one=np.array(1,np.float32),lo=np.array(.65,np.float32),
               hi=np.array(1.35,np.float32),lam=np.array(.4,np.float32),
               eps=np.array(1e-6,np.float32))
    ns=[]
    def n(op,ins,out,**kw):
        ns.append(node(op,ins,out,**kw));return out
    def mul(a,b,o):return n('Mul',[a,b],o)
    def add(a,b,o):return n('Add',[a,b],o)
    def sub(a,b,o):return n('Sub',[a,b],o)
    def mm(a,b,o):return n('MatMul',[a,b],o)
    def red(a,o):return n('ReduceSum',[a,'ax'],o,keepdims=1)
    r=sub('x','b','r'); rw=mul(r,'w','rw'); bw=mul('b','w','bw')
    e0=red(mul(r,rw,'r2w'),'E0')
    dot=add(mm(rw,'U','ru'),mm(bw,'AU','bau'),'dot')
    energy=mm('w','U2','energy')
    g=n('Clip',[n('Div',[add(dot,'lam','num'),add(energy,'lam','den')],'raw_gain'),'lo','hi'],'gain')
    qdelta=add(mul('two',mm(mul(rw,'b','rbw'),'A','rba'),'2rba'),mm(mul(bw,'b','b2w'),'A2','b2a2'),'qdelta')
    d=sub(sub(mul('two',mul(g,dot,'gd'),'2gd'),mul(mul(g,g,'g2'),energy,'g2e'),'d0'),qdelta,'d1')
    dg=sub(g,'one','dg')
    delta=sub(d,mul('lam',mul(dg,dg,'dg2'),'reg'),'delta')
    # Competing stationary-screen explanation uses exactly the same weights.
    rs=sub('x','screen','rs')
    es=red(mul(mul(rs,rs,'rs2'),'w','rs2w'),'E_screen')
    other=n('Min',[es,e0],'E_other')
    d2=add(delta,sub(other,e0,'other_delta'),'relative')
    den=n('Max',[red('w','weight_sum'),'eps'],'weight_safe')
    n('Div',[d2,den],'scores')
    n('Div',[delta,den],'terrain_scores')
    n('Div',[mm('w','A','visible_alpha'), 'alpha_mass'],'support')
    ini['alpha_mass']=np.maximum(A.sum(1)[None],1e-6).astype(np.float32)
    graph=b''.join(bs(1,v) for v in ns)+bs(2,'Pixel alpha likelihood comparison')
    graph+=b''.join(bs(5,tensor(k,v)) for k,v in ini.items())
    graph+=b''.join(bs(11,value(k,['N',D])) for k in ('x','b','w','screen'))
    graph+=b''.join(bs(12,value(k,['N',len(ids)])) for k in ('scores','terrain_scores','support','gain'))
    graph+=b''.join(bs(12,value(k,['N',1])) for k in ('E0','E_other','weight_sum'))
    path.write_bytes(vi(1,8)+bs(7,graph)+bs(8,vi(2,13)))
    return hashlib.sha256(path.read_bytes()).hexdigest()

def align(src,dst):
    # Estimate a background transform without the central actors or fixed UI.
    g=cv2.cvtColor(src,cv2.COLOR_BGR2GRAY); h=cv2.cvtColor(dst,cv2.COLOR_BGR2GRAY)
    mask=np.full(g.shape,255,np.uint8);mask[65:150,65:185]=0;mask[:40,205:]=0
    pts=cv2.goodFeaturesToTrack(g,240,.01,5,mask=mask)
    if pts is None or len(pts)<12:return None
    q,ok,_=cv2.calcOpticalFlowPyrLK(g,h,pts,None,winSize=(21,21),maxLevel=3)
    if q is None:return None
    back,ok2,_=cv2.calcOpticalFlowPyrLK(h,g,q,None,winSize=(21,21),maxLevel=3)
    if back is None:return None
    keep=(ok.ravel()!=0)&(ok2.ravel()!=0)&(np.linalg.norm((pts-back).reshape(-1,2),axis=1)<1.5)
    if keep.sum()<12:return None
    m,inlier=cv2.estimateAffinePartial2D(pts[keep],q[keep],method=cv2.RANSAC,ransacReprojThreshold=1.8)
    good=m is not None and inlier.sum()>=12 and inlier.mean()>=.50 and .85<np.linalg.norm(m[:,0])<1.15
    if not good:
        # Perspective scrolling can produce shear; allow full affine only
        # when independently tracked points have substantially better support.
        m,inlier=cv2.estimateAffine2D(pts[keep],q[keep],method=cv2.RANSAC,ransacReprojThreshold=1.8)
        if m is None or inlier.sum()<18 or inlier.mean()<.60:return None
        sv=np.linalg.svd(m[:,:2],compute_uv=False)
        if np.linalg.det(m[:,:2])<=0 or sv.min()<.8 or sv.max()>1.2:return None
        hull=cv2.convexHull(q[keep].reshape(-1,2)[inlier.ravel()!=0])
        if cv2.contourArea(hull)<.10*192*256:return None
    valid=cv2.warpAffine(np.ones(g.shape,np.float32),m,(256,192),flags=cv2.INTER_LINEAR)> .999
    im=cv2.warpAffine(src.astype(np.float32)/255,m,(256,192),flags=cv2.INTER_LINEAR)
    return im,valid,float(inlier.mean())

def background(frames,i):
    # Offline bidirectional context; no center image in either null model.
    # Fail closed on cuts or insufficient agreement, not zero-fill evidence.
    neighbors=[j for j in (i-4,i-2,i-1,i+1,i+2,i+4) if 0<=j<len(frames)]
    stack=[];valid=[];screen=[];qualities=[]
    for j in neighbors:
        out=align(frames[j],frames[i])
        if out is None:continue
        im,v,q=out
        stack.append(im);valid.append(v);screen.append(frames[j].astype(np.float32)/255);qualities.append(q)
    if len(stack)<2:return None
    import warnings
    v=np.array(valid); s=np.where(v[:,:,:,None],np.array(stack),np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        b=np.nanmedian(s,axis=0)
        mad=np.nanmedian(np.abs(s-b),axis=0).mean(2)
    count=v.sum(0)
    # Agreement not correctness; persistent actors may contaminate b.
    w=np.where(count>=2,np.minimum(1,count/4)/(1+(np.nan_to_num(mad,nan=1)/.06)**2),0).astype(np.float32)
    return np.nan_to_num(b),w,np.median(screen,axis=0).astype(np.float32),dict(aligned=len(stack),inliers=qualities)

def patch(im,box,kind=cv2.INTER_LINEAR):
    x,y,w,h=map(float,box);side=max(w,h,4)*4/3
    u=(np.arange(16,dtype=np.float32)+.5)*side/16-side/2
    mx,my=np.meshgrid(u+x+w/2-.5,u+y+h/2-.5)
    return cv2.remap(im,mx,my,kind,borderMode=cv2.BORDER_CONSTANT)

class PixelVerifier:
    def __init__(self):
        self.A,self.U,self.ids=templates()
        self.rt=Runtime(P/MODEL,2)
        self.groups={int(s):np.flatnonzero(self.ids==s) for s in np.unique(self.ids)}
    def close(self):self.rt.close()
    def score(self,frames,i,boxes,allowed=None,arrow=None):
        bg=background(frames,i)
        if bg is None:return [dict(status='no-background',species=None) for _ in boxes]
        b,w,screen,meta=bg
        if arrow is not None:w=w*(~arrow)
        obs=frames[i].astype(np.float32)/255
        def flat(im,box):return patch(im,box)[:,:,::-1].transpose(2,0,1).ravel()
        if not len(boxes):return []
        inp={k:np.stack([flat(v,q) for q in boxes]).astype(np.float32) for k,v in [('x',obs),('b',b),('screen',screen)]}
        inp['w']=np.stack([np.tile(patch(w,q).ravel(),3) for q in boxes]).astype(np.float32)
        y=self.rt.run(inp,['scores','terrain_scores','support','gain','weight_sum'])
        out=[]
        missing=sorted(set(allowed or ())-self.groups.keys())
        for k,(s,t,sup,g) in enumerate(zip(y['scores'],y['terrain_scores'],y['support'],y['gain'])):
            # Unobservable hypotheses retain their prior mass; no renormalization
            # after censoring. Insufficient support cannot produce a confirmation.
            valid=(sup>=.45)&np.isfinite(s)
            ss=np.where(valid,s,-np.inf)
            agg={sid:float(TAU*(logsumexp(ss[ix]/TAU)-np.log(len(ix)))) for sid,ix in self.groups.items() if valid[ix].any()}
            rank=sorted(agg,key=agg.get,reverse=True)
            eligible=[sid for sid in rank if allowed is None or sid in allowed]
            best=eligible[0] if eligible else None
            if best is None:
                out.append(dict(status='missing-teachers' if missing else 'insufficient-support',species=None,
                    best_species=None,score=None,margin=None,scores=agg,missing_species=missing,
                    support=float(sup.max()),weight=float(y['weight_sum'][k,0]/D),background=meta))
                continue
            ix=self.groups[best] if best is not None else np.arange(len(ss))
            j=int(ix[np.argmax(ss[ix])]); rival=max((v for sid,v in agg.items() if sid!=best),default=None)
            out.append(dict(status='missing-teachers' if missing else 'unvalidated',species=None,
                best_species=best,score=agg.get(best),margin=agg[best]-rival if rival is not None else None,
                scores=agg,top_pose=j,top_pose_score=float(ss[j]),terrain_score=float(t[j]),
                support=float(sup[j]),gain=float(g[j]),weight=float(y['weight_sum'][k,0]/D),
                missing_species=missing,background=meta))
        return out

if __name__=='__main__':
    print(export())
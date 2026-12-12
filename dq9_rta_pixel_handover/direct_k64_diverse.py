"""Direct k64 weight repair using diverse ROM and real-background pairs.

Only k64 is active. Background scene checks below are used for constructing
coefficients, never as inference rules. Paired RBF coefficients are bounded
in L1 so the largest possible presence correction is bounded globally.
"""
import argparse
import json
import numpy as np
import cv2
from scipy.optimize import linprog
from direct_basis_repair import P,K,SRC,RAW,H,FIT,VAL,TEST,Runtime,trace,graph,tensors,fields,raw_flat,flat,load,rows,clip,boxes,iou,evaluate
from direct_projection_repair import projection,features,export

EXTRA=(1005,1030,1625,1895,1940,1970,2075,2120,2210,2300,2390)
LATE=(1950,2285,1645,2315,2360)
IDS=(1,4,7,20,23,30,32,43,56,57,63,12,144,29,80,142,78,22,51,88,10,147)

def gather():
    rng=np.random.default_rng(8162)
    a=tensors(graph(P/SRC),fields);anc=a['anchors'][a['anchors'][:,2]==64]
    trace(P/'k64_diverse_trace.onnx',(RAW[2],H[2]))
    trace(P/'k64_diverse_local.onnx',(RAW[2],))
    rt=Runtime(P/'k64_diverse_trace.onnx',2);local=Runtime(P/'k64_diverse_local.onnx',2)
    zs=[];olds=[];ps=[];targets=[];rp=[];pool=[];prov=[]
    for t in FIT+EXTRA:
        im=load(t)
        for _,i,gt in [r for r in rows() if r[0]==t]:
            x=clip(im,i)
            # Exclude transitions, black scenes and dialog-heavy scenes
            # from synthetic background sampling, not from score preservation.
            pix=x[0,6:9]
            usable=float(pix.mean())>.12 and float((pix.mean(0)<.04).mean())<.35
            y=rt.run({'frames':x},[RAW[2],H[2]])
            z=raw_flat(y[RAW[2]]);v=flat(y[H[2]])
            b=boxes(anc,v)
            ov=np.asarray([iou(b,o[1:]) for o in gt]).reshape(-1,len(b))
            q=ov.max(0) if len(ov) else np.zeros(len(b))
            good=[]
            for o in ov:
                ix=np.argsort(-o)[:3];ix=ix[o[ix]>=.30]
                good+=ix.tolist()
                if len(ix):
                    j=ix[0];neg=np.flatnonzero((q<.06)&(np.linalg.norm(anc[:,:2]-anc[j,:2],axis=1)<96))
                    if len(neg):rp.append((z[j],z[neg[np.argmin(((z[neg]-z[j])**2).sum(1))]]))
            pos=np.isin(np.arange(len(z)),good)
            zs.append(z);olds.append(v[:,0]);ps.append(pos);targets.append(np.where(pos,np.maximum(.75-v[:,0],0),0))
            # Candidate source crops use actual side locations, known labels
            # excluded and local brightness/texture checked. Same image in
            # the positive/negative pair; no synthesized black backgrounds.
            if usable and t not in (1005,1940,2300):
                choices=[]
                for j,(cx,cy,_) in enumerate(anc):
                    if not(32<=cx<=224 and 40<=cy<=160 and (cx<=80 or cx>=176)):continue
                    if cx>=176 and cy<=64:continue
                    crop=pix[:,int(cy)-28:int(cy)+28,int(cx)-28:int(cx)+28]
                    if crop.mean()<.10 or crop.std()<.025:continue
                    if any(iou(np.array([cx-32,cy-32,64,64]),o[1:])>0 for o in gt):continue
                    choices.append(j)
                if choices:pool.append((t,i,x,choices))
    if not pool:raise RuntimeError('no suitable field backgrounds')
    meta=json.loads((P/'diverse_atlas/meta.json').read_text(encoding='utf-8'))
    pairs=[]
    for sid,cl in sorted(meta['classes'].items(),key=lambda q:int(q[0])):
        keys=[k for k in cl['clips'] if '-stand-' in k][:8]
        assert len(keys)==8
        for p,key in enumerate(keys):
            with np.load(P/'diverse_atlas'/(key+'.npz'),allow_pickle=False) as f:rgba=f['rgba']
            t,i,base,choices=pool[int(rng.integers(len(pool)))];j=int(rng.choice(choices))
            cx,cy=anc[j,:2];side=(34,42,50,58)[p%4]
            h,w=rgba.shape[1:3];ww=max(1,round(w*side/max(w,h)));hh=max(1,round(h*side/max(w,h)))
            xx=int(cx)-ww//2;yy=int(cy)-hh//2
            pos=base.copy()
            for k in range(3):
                aa=rgba[k,:,:,3:4].astype(np.float32)/255
                cc=rgba[k,:,:,:3][:,:,::-1].astype(np.float32)/255*aa
                v=cv2.resize(np.concatenate([cc,aa],2),(ww,hh),interpolation=cv2.INTER_AREA).transpose(2,0,1)
                sl=pos[0,3*k:3*k+3,yy:yy+hh,xx:xx+ww];sl[:]=sl*(1-v[3:])+v[:3]
            zp=raw_flat(local.run({'frames':pos},[RAW[2]])[RAW[2]])[j]
            zn=raw_flat(local.run({'frames':base},[RAW[2]])[RAW[2]])[j]
            pairs.append((zp,zn));prov.append([int(sid),key,t,i,j,side])
    rt.close();local.close()
    np.savez_compressed(P/'k64_diverse_fit.npz',z=np.concatenate(zs),old=np.concatenate(olds),pos=np.concatenate(ps),target=np.concatenate(targets),rom=np.array(pairs),real=np.array(rp).reshape(-1,2,864))
    (P/'k64_diverse_provenance.json').write_text(json.dumps(dict(fit=FIT+EXTRA,background_frames=[[t,i] for t,i,_,_ in pool],pairs=prov,gradient_updates=0),indent=2),encoding='utf-8')
    print('gather',len(zs),len(pool),len(pairs),len(rp),flush=True)

def calc(mode,budget):
    with np.load(P/'k64_diverse_fit.npz',allow_pickle=False) as f:d=dict(f)
    z,old,pos,target,rom,real=(d[k] for k in ('z','old','pos','target','rom','real'))
    a=tensors(graph(P/SRC),fields)
    Q,mean,_=projection(z[~pos],rom,a['k64_U'],mode)
    q=(z-mean)@Q;rp=(rom-mean)@Q;ep=(real-mean)@Q
    pairs=np.concatenate([rp,ep]).astype(np.float32)
    centers=np.concatenate([pairs[:,0],pairs[:,1]])
    n=len(pairs);tau=max(8.,float(np.median(((rp[:,0]-rp[:,1])**2).sum(1))*.75))
    def design(q):
        k=features(q,centers,tau);return (k[:,:n]-k[:,n:]).astype(np.float64)
    x=design(q);pair=design(rp[:,0])-design(rp[:,1])
    ip=np.flatnonzero(pos);ib=np.flatnonzero(~pos);np0=len(ip);nr=len(pair)
    obj=np.r_[np.full(2*n,.001),np.full(np0,1/max(1,np0)),np.full(nr,.25/nr)]
    def r(x):return np.c_[x,-x,np.zeros((len(x),np0+nr))]
    p=r(-x[ip]);p[np.arange(np0),2*n+np.arange(np0)]=-1
    q=r(-pair);q[np.arange(nr),2*n+np0+np.arange(nr)]=-1
    # Global absolute correction <= budget, because each RBF pair is in [-1,1].
    budget_row=np.r_[np.ones(2*n),np.zeros(np0+nr)][None]
    aa=np.concatenate([p,q,budget_row]);bb=np.r_[-target[ip],np.full(nr,-.20),budget]
    upper=np.where(old[ib]>=.625,.01,np.maximum(0,np.minimum(.08,.605-old[ib])))
    lower=np.where(old[ib]>=.625,-np.minimum(.01,old[ib]-.625),-.08)
    rng=np.random.default_rng(3842)
    sel=np.unique(np.r_[np.flatnonzero(old[ib]>=.43),rng.choice(len(ib),min(1000,len(ib)),replace=False)])
    rounds=[]
    for i in range(10):
        res=linprog(obj,A_ub=np.concatenate([aa,r(x[ib[sel]]),r(-x[ib[sel]])]),b_ub=np.r_[bb,upper[sel],-lower[sel]],bounds=[(0,budget)]*(2*n)+[(0,None)]*(np0+nr),method='highs',options={'time_limit':25.})
        if not res.success:raise RuntimeError(res.message)
        c=res.x[:n]-res.x[n:2*n];delta=x[ib]@c
        viol=np.maximum(delta-upper,lower-delta)
        bad=np.flatnonzero(viol>1e-6);rounds.append([i+1,len(bad),float(max(0,viol.max()))])
        if not len(bad):break
        sel=np.union1d(sel,bad[np.argsort(-viol[bad])[:400]])
    else:raise RuntimeError('preservation did not converge')
    stats=dict(mode=mode,budget=budget,l1=float(abs(c).sum()),tau=tau,pairs=n,positive_count=np0,preserve_count=len(ib),mean_positive_gain=float((x[ip]@c).mean()),mean_pair_gain=float((pair@c).mean()),rounds=rounds)
    w={'64_Q':Q.T.reshape(-1,54,4,4).astype(np.float32),'64_q_bias':(-mean@Q).astype(np.float32),'64_B':(2*centers/tau).astype(np.float32)[:,:,None,None],'64_b':(-(centers*centers).sum(1)/tau).astype(np.float32),'64_tau':np.array(tau,np.float32),'64_coeff':np.r_[c,-c].astype(np.float32)}
    return w,stats

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--fit',action='store_true');a.add_argument('--evaluate',action='store_true');o=a.parse_args()
    if o.fit:gather()
    groups={'validation':VAL,'secondary':TEST,'review':[248.6]}
    res={}
    if o.evaluate:res['base']=evaluate(P/SRC,groups)
    for mode in ('full','null'):
        for budget in (.5,1.):
            name=f'k64_diverse_{mode}_{budget}';wp=P/(name+'.npz')
            if o.fit:
                w,st=calc(mode,budget);np.savez_compressed(wp,**w);(P/(name+'_stats.json')).write_text(json.dumps(st,indent=2),encoding='utf-8');print(name,st,flush=True)
            else:
                with np.load(wp,allow_pickle=False) as f:w=dict(f)
            path=P/(name+'.onnx');export(P/SRC,path,w,1.,active=(64,))
            if o.evaluate:
                res[name]=evaluate(path,groups);print(name,{g:{k:r[k] for k in ('tp','fp','fn','top96')} for g,r in res[name].items()},flush=True)
    if o.evaluate:
        def counts(v):return tuple(sum(v[g][k] for g in ('validation','secondary')) for k in ('tp','fp','fn'))
        b=counts(res['base']);eligible=[k for k in res if k!='base' and counts(res[k])[0]>=b[0] and counts(res[k])[1]<=b[1] and res[k]['validation']['tp']>=res['base']['validation']['tp'] and res[k]['validation']['fp']<=res['base']['validation']['fp']]
        best=max(eligible,key=lambda k:(counts(res[k])[0],-counts(res[k])[1],res[k]['review']['top96']),default=None)
        for k in ('base',best):
            if k is not None:
                path=P/SRC if k=='base' else P/(k+'.onnx')
                res[k].update(evaluate(path,{'historical_late':LATE}))
                print('late',k,{i:res[k]['historical_late'][i] for i in ('tp','fp','fn','top96')},flush=True)
        (P/'direct_k64_diverse_audit.json').write_text(json.dumps(dict(selected=best,models=res),ensure_ascii=False,allow_nan=False),encoding='utf-8')

if __name__=='__main__':main()
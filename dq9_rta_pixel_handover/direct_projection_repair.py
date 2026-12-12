"""Analytic internal feature expansion of the existing ONNX detector.

Use matched ROM foreground/background changes in the local 864-D receptive
field to choose a background-whitened subspace. In null mode the new filters
lie in the orthogonal complement of the original 128-D convolution.
All original filters, RBFs, regression rows and postprocessing are preserved.
The added features feed the existing presence Conv, not a second detector.
"""
import argparse
import hashlib
import json
import numpy as np
from scipy.linalg import solve
from direct_basis_repair import *
from build_open import node

def projection(raw,rom,old_U,mode):
    raw=raw.astype(np.float64)
    # The background covariance is estimated only from the fit sample.
    mean=raw.mean(0)
    delta=(rom[:,0]-rom[:,1]).astype(np.float64)
    if mode=='null':
        _,sing,v=np.linalg.svd(old_U.reshape(128,-1).astype(np.float64),full_matrices=False)
        V=v[sing>sing[0]*1e-8]
        delta=delta-(delta@V.T)@V
    _,sing,v=np.linalg.svd(delta,full_matrices=False)
    basis=v[:min(48,int((sing>sing[0]*1e-8).sum()))].T
    q=(raw-mean)@basis
    cov=q.T@q/len(q)
    eig,vec=np.linalg.eigh(cov)
    floor=max(float(np.median(eig))*.15,1e-7)
    Q=basis@((vec/np.sqrt(np.maximum(eig,floor)))@vec.T)
    return Q,mean,sing

def features(z,centers,tau):
    z=np.asarray(z,np.float32);centers=np.asarray(centers,np.float32)
    dist=np.maximum((z*z).sum(1)[:,None]+(centers*centers).sum(1)[None,:]-2*z@centers.T,0)
    return np.exp(-dist/tau)

def calculate(mode,lam):
    a=tensors(graph(P/SRC),fields)
    with np.load(P/'raw_basis_fit_data.npz',allow_pickle=False) as f:data=dict(f)
    out={};stat={}
    for s in S:
        p=f'{s}_';raw,old,target,pos=(data[p+k] for k in ('z','old','target','pos'))
        rom,real=data[p+'rom'],data[p+'real']
        Q,mean,sing=projection(raw[~pos],rom,a[f'k{s}_U'],mode)
        q=(raw-mean)@Q
        rp=(rom-mean)@Q
        ep=(real-mean)@Q
        pairs=np.concatenate([rp,ep]).astype(np.float32)
        centers=np.concatenate([pairs[:,0],pairs[:,1]])
        tau=max(8.,float(np.median(((rp[:,0]-rp[:,1])**2).sum(1))*.75))
        def d(z):
            k=features(z,centers,tau)
            return k[:,:len(pairs)]-k[:,len(pairs):]
        x=d(q);xp=d(rp[:,0]);xn=d(rp[:,1])
        w=np.where(pos,.40/max(1,pos.sum()),.60/max(1,(~pos).sum()))
        w[(~pos)&(old>=.45)]*=4
        w=w/w.sum()
        X=np.concatenate([x*np.sqrt(w[:,None]),(xp-xn)*np.sqrt(.18/len(rom)),xn*np.sqrt(.1/len(rom))]).astype(np.float64)
        Y=np.r_[target*np.sqrt(w),np.full(len(rom),.35*np.sqrt(.18/len(rom))),np.zeros(len(rom))]
        coeff=solve(X.T@X+lam*np.eye(X.shape[1]),X.T@Y,assume_a='pos')
        out[p+'Q']=Q.T.reshape(-1,54,4,4).astype(np.float32)
        out[p+'q_bias']=(-mean@Q).astype(np.float32)
        out[p+'B']=(2*centers/tau).astype(np.float32)[:,:,None,None]
        out[p+'b']=(-(centers*centers).sum(1)/tau).astype(np.float32)
        out[p+'tau']=np.array(tau,np.float32)
        out[p+'coeff']=np.r_[coeff,-coeff].astype(np.float32)
        dz=x@coeff
        old_U=a[f'k{s}_U'].reshape(128,-1)
        stat[str(s)]=dict(dimension=Q.shape[1],tau=tau,centers=len(centers),mean_positive_change=float(dz[pos].mean()) if pos.any() else None,negative_abs_p95=float(np.quantile(abs(dz[~pos]),.95)),synthetic_contrast=float(np.mean((xp-xn)@coeff)),projection_overlap=float(np.linalg.norm(old_U@Q)/(np.linalg.norm(old_U)*np.linalg.norm(Q))),foreground_delta_energy=float(np.sum(sing**2)))
    return out,stat

def export(src,dst,weights,strength,active=S):
    g=graph(src)
    a=tensors(g,fields)
    init={}; replace={}
    for s in active:
        p=f'{s}_';pref=f'newlocal{s}_'
        for k in ('Q','q_bias','B','b','tau'):
            init[pref+k]=weights[p+k]
        init[pref+'axes']=np.array([1],np.int64)
        init[pref+'zero']=np.array(0,np.float32)
        W=a[f'k{s}_W']
        c=weights[p+'coeff']
        extra=np.zeros((5,len(c),1,1),np.float32);extra[0,:,0,0]=strength*c
        n=W.shape[1]-5
        replace[f'k{s}_W']=np.concatenate([W[:,:n],extra,W[:,n:]],axis=1)
    def transform(g):
        out=[]
        for k,v in fields(g):
            if k==1:
                ins,outs=names(v)
                found=next((i for i,key in enumerate(('v2521','v2543','v2565')) if outs==[key]),None)
                if found is not None and S[found] in active:
                    s=S[found];p=f'newlocal{s}_'
                    ns=[
                        node('Conv',[RAW[found],p+'Q',p+'q_bias'],p+'q',kernel_shape=[4,4]),
                        node('Conv',[p+'q',p+'B',p+'b'],p+'dot',kernel_shape=[1,1]),
                        node('Mul',[p+'q',p+'q'],p+'sq'),
                        node('ReduceSum',[p+'sq',p+'axes'],p+'norm',keepdims=1),
                        node('Div',[p+'norm',p+'tau'],p+'scaled'),
                        node('Sub',[p+'dot',p+'scaled'],p+'dist'),
                        node('Min',[p+'dist',p+'zero'],p+'clamp'),
                        node('Exp',[p+'clamp'],p+'rbf')]
                    out.extend(bs(1,n) for n in ns)
                    v=node('Concat',[ins[0],p+'rbf',ins[1]],outs[0],axis=1)
            elif k==5:
                name=next(x.decode() for j,x in fields(v) if j==8)
                if name in replace:v=tensor(name,replace[name])
            out.append(vi(k,v) if isinstance(v,int) else bs(k,v))
        out.extend(bs(5,tensor(k,v)) for k,v in init.items())
        return b''.join(out)
    dst.write_bytes(b''.join(bs(k,transform(v)) if k==7 else vi(k,v) if isinstance(v,int) else bs(k,v) for k,v in fields(src.read_bytes())))
    # All old parameters other than the three expanded presence-head tensors
    # remain exactly the same; the original coefficient subarrays are copied.
    b=tensors(graph(dst),fields)
    assert all(np.array_equal(v,b[k]) for k,v in a.items() if k not in replace)
    for s in active:
        W=a[f'k{s}_W'];new=b[f'k{s}_W'];n=W.shape[1]-5
        assert np.array_equal(W[:,:n],new[:,:n]) and np.array_equal(W[:,n:],new[:,-5:])
        assert not np.any(new[1:,n:-5])

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fit',action='store_true');ap.add_argument('--evaluate',action='store_true')
    ap.add_argument('--gather',action='store_true')
    opt=ap.parse_args()
    if opt.gather:gather(P/'basis_atlas',raw=True)
    if opt.evaluate:summary={'base':evaluate(P/SRC,{'validation':VAL})}
    else:summary={}
    models={}
    for mode in ('full','null'):
        for lam in (.0005,.005):
            key=f'projection_{mode}_{lam}'
            wp=P/(key+'.npz')
            if opt.fit:
                weights,stats=calculate(mode,lam)
                np.savez_compressed(wp,**weights)
                (P/(key+'_stats.json')).write_text(json.dumps(stats,indent=2),encoding='utf-8')
            else:
                with np.load(wp,allow_pickle=False) as f:weights=dict(f)
            for strength in (.5,1.,2.):
                name=f'{key}_{strength}';path=P/(name+'.onnx')
                export(P/SRC,path,weights,strength)
                models[name]=(weights,strength)
                if opt.evaluate:
                    v=evaluate(path,{'validation':VAL})
                    summary[name]=v
                    print(name,{k:v['validation'][k] for k in ('tp','fp','fn','top96')},flush=True)
    if opt.evaluate:
        # Choose using validation alone; no regression of counts against base.
        def order(k):
            r=summary[k]['validation'];return (r['tp'],-r['fp'],r['top96'])
        eligible=[k for k in models if summary[k]['validation']['tp']>=summary['base']['validation']['tp'] and summary[k]['validation']['fp']<=summary['base']['validation']['fp']]
        best=max(eligible,key=order,default=None)
        for name in ('base',best):
            if name is not None:
                path=P/SRC if name=='base' else P/(name+'.onnx')
                summary[name].update(evaluate(path,{'test':TEST,'review':[248.6]}))
                print('selected',name,{g:{k:r[k] for k in ('tp','fp','fn','top96')} for g,r in summary[name].items()},flush=True)
        (P/'direct_projection_audit.json').write_text(json.dumps(dict(selected=best,models=summary),ensure_ascii=False,allow_nan=False),encoding='utf-8')

if __name__=='__main__':main()
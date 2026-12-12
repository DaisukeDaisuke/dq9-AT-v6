"""Zero-gradient constrained initializer computation in the new internal basis.

Preserve non-target anchor scores as inequalities, rather than accepting large
new false responses in a mean-squared-error fit. The LP is a deterministic
coefficient solve with no neural training or backpropagation. Inference uses
exactly the same internal ONNX feature branch as direct_projection_repair.
"""
import argparse
import json
import numpy as np
from scipy.optimize import linprog
from direct_basis_repair import P,S,SRC,VAL,TEST,evaluate
from direct_projection_repair import features,export

def solve_coeff(x,old,target,pos,pair,mode):
    """Soft positive/pair constraints; hard preservation on all sampled anchors.

    Non-annotated anchors are not claimed to be background. They simply must
    stay below the old acceptance threshold if not already accepted.
    For old accepted anchors, only a tiny score change is allowed.
    """
    n,k=x.shape
    pp=np.flatnonzero(pos);nn=np.flatnonzero(~pos)
    npos=len(pp);nr=len(pair)
    # c=c+-c-. Slack only on positive or synthetic objectives, not the
    # preservation bounds. Both LP variables are bounded.
    width=2*k+npos+nr
    obj=np.r_[np.full(2*k,.002),np.full(npos,1/max(1,npos)),np.full(nr,.15/max(1,nr))]
    def row(z):
        return np.c_[z,-z,np.zeros((len(z),npos+nr))]
    a=row(-x[pp])
    a[np.arange(npos),2*k+np.arange(npos)]=-1
    # Don't deliberately depress a reliable positive. Desired target 0.76,
    # with slack if inconsistent with preservation.
    b=-target[pp]
    rp=row(-pair);rp[np.arange(nr),2*k+npos+np.arange(nr)]=-1
    aa=np.concatenate([a,rp]);bb=np.r_[b,np.full(nr,-.20)]
    upper=np.where(old[nn]>=.625,.012,np.maximum(0,.605-old[nn]))
    lower=np.where(old[nn]>=.625,-.012,-.12)
    # Restrict all previously accepted anchors (including positives) below
    # by .012. A previously valid unlabeled observation must remain valid
    # unless extremely close to the threshold; record such cases separately.
    accepted=np.flatnonzero(old>=.625)
    lower_accept=-np.minimum(.012,np.maximum(0,old[accepted]-.625))
    aa=np.concatenate([aa,row(-x[accepted])])
    bb=np.r_[bb,-lower_accept]
    rng=np.random.default_rng(392)
    sel=np.unique(np.r_[np.flatnonzero(old[nn]>=.45),rng.choice(len(nn),min(800,len(nn)),replace=False)])
    rounds=[]
    for it in range(12):
        a=np.concatenate([aa,row(x[nn[sel]]),row(-x[nn[sel]])])
        b=np.r_[bb,upper[sel],-lower[sel]]
        result=linprog(obj,A_ub=a,b_ub=b,bounds=[(0,.8)]*(2*k)+[(0,None)]*(npos+nr),method='highs',options={'time_limit':25.0})
        if not result.success:raise RuntimeError(f'LP {mode}: {result.message}')
        coef=result.x[:k]-result.x[k:2*k]
        change=x[nn]@coef
        viol=np.maximum(change-upper,lower-change)
        bad=np.flatnonzero(viol>1e-6)
        rounds.append(dict(iteration=it+1,constraints=len(b),remaining=len(bad),max_violation=float(max(0,viol.max()))))
        if not len(bad):break
        add=bad[np.argsort(-viol[bad])[:400]]
        sel=np.union1d(sel,add)
    else:
        # Zero remains a feasible fallback. Scale the direction to satisfy
        # every sampled hard constraint, not just the active subset.
        lim=np.r_[upper[change>0]/change[change>0],lower[change<0]/change[change<0]]
        coef*=max(0,min(1,float(lim.min(initial=1))))
    change=x[nn]@coef
    if max(np.max(change-upper),np.max(lower-change))>2e-6:raise RuntimeError('preservation failed')
    return coef,dict(rounds=rounds,positive_mean=float(np.mean(x[pp]@coef)),positive_reached=int(np.count_nonzero(old[pp]+x[pp]@coef>=.625)),old_positive_reached=int(np.count_nonzero(old[pp]>=.625)),preserved=len(nn),background_abs_p95=float(np.quantile(abs(change),.95)),pair_mean=float(np.mean(pair@coef)),coeff_l1=float(abs(coef).sum()))

def compute(mode):
    with np.load(P/f'projection_{mode}_0.005.npz',allow_pickle=False) as f:w=dict(f)
    with np.load(P/'raw_basis_fit_data.npz',allow_pickle=False) as f:data=dict(f)
    stats={}
    for s in S:
        p=f'{s}_'
        Q=w[p+'Q'].reshape(-1,864).T
        bias=w[p+'q_bias']
        tau=float(w[p+'tau'])
        centers=w[p+'B'][:,:,0,0]*tau/2
        k=len(centers)//2
        def design(z):
            r=features(z@Q+bias,centers,tau)
            return (r[:,:k]-r[:,k:]).astype(np.float64)
        z,old,target,pos=(data[p+x] for x in ('z','old','target','pos'))
        rom=data[p+'rom']
        x=design(z);pair=design(rom[:,0])-design(rom[:,1])
        coef,stat=solve_coeff(x,old,target,pos,pair,mode)
        w[p+'coeff']=np.r_[coef,-coef].astype(np.float32)
        stats[str(s)]=stat
        print(mode,s,stat,flush=True)
    return w,stats

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--fit',action='store_true')
    a.add_argument('--evaluate',action='store_true')
    o=a.parse_args()
    result={}
    for mode in ('full','null'):
        wp=P/f'constrained_{mode}.npz'
        if o.fit:
            w,stats=compute(mode)
            np.savez_compressed(wp,**w)
            (P/f'constrained_{mode}_stats.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
        else:
            with np.load(wp,allow_pickle=False) as f:w=dict(f)
        for strength in (.5,1.):
            key=f'constrained_{mode}_{strength}'
            model=P/(key+'.onnx')
            export(P/SRC,model,w,strength)
            if o.evaluate:
                v=evaluate(model,{'validation':VAL})
                result[key]=v
                print(key,{k:v['validation'][k] for k in ('tp','fp','fn','top96')},flush=True)
    if o.evaluate:
        base=evaluate(P/SRC,{'validation':VAL})
        best=max([k for k,v in result.items() if v['validation']['tp']>=base['validation']['tp'] and v['validation']['fp']<=base['validation']['fp']],key=lambda k:(result[k]['validation']['tp'],-result[k]['validation']['fp'],result[k]['validation']['top96']),default=None)
        result['base']=base
        for k in ('base',best):
            if k is not None:
                path=P/SRC if k=='base' else P/(k+'.onnx')
                result[k].update(evaluate(path,{'test':TEST,'review':[248.6]}))
                print('selected',k,{g:{q:r[q] for q in ('tp','fp','fn','top96')} for g,r in result[k].items()},flush=True)
        (P/'direct_constrained_audit.json').write_text(json.dumps(dict(selected=best,models=result),ensure_ascii=False,allow_nan=False),encoding='utf-8')

if __name__=='__main__':main()
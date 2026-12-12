"""Ablate internal projection coefficient rows by scale, not by host rules."""
import json
import numpy as np
from direct_basis_repair import P,S,SRC,VAL,TEST,evaluate
from direct_projection_repair import export

LATE=[1950,2285,1645,2315,2360]
def main():
    with np.load(P/'projection_null_0.005.npz',allow_pickle=False) as f:w=dict(f)
    groups={'validation':VAL,'secondary':TEST,'review':[248.6]}
    res={'base':evaluate(P/SRC,groups)}
    for scales in ((16,),(32,),(64,),(16,32),(16,64),(32,64),(16,32,64)):
        name='ablation_'+'_'.join(map(str,scales))
        weights={k:v.copy() for k,v in w.items()}
        for s in S:
            if s not in scales:weights[f'{s}_coeff'][:]=0
        path=P/(name+'.onnx')
        export(P/SRC,path,weights,.5)
        res[name]=evaluate(path,groups)
        print(name,{g:{k:r[k] for k in ('tp','fp','fn','top96')} for g,r in res[name].items()},flush=True)
    # Secondary is already used diagnostically, not independent.
    # Choose using validation+secondary, then compare archived late holdout.
    def counts(v):
        return tuple(sum(v[g][k] for g in ('validation','secondary')) for k in ('tp','fp','fn'))
    b=counts(res['base'])
    eligible=[k for k in res if k!='base' and counts(res[k])[0]>=b[0] and counts(res[k])[1]<=b[1] and res[k]['validation']['tp']>=res['base']['validation']['tp'] and res[k]['validation']['fp']<=res['base']['validation']['fp']]
    best=max(eligible,key=lambda k:(counts(res[k])[0],-counts(res[k])[1],res[k]['review']['top96']),default=None)
    for name in ('base',best):
        if name is None:continue
        path=P/SRC if name=='base' else P/(name+'.onnx')
        res[name].update(evaluate(path,{'historical_late':LATE}))
        print('late',name,{k:res[name]['historical_late'][k] for k in ('tp','fp','fn','top96')},flush=True)
    (P/'direct_scale_ablation.json').write_text(json.dumps(dict(selected=best,models=res),ensure_ascii=False,allow_nan=False),encoding='utf-8')
if __name__=='__main__':main()
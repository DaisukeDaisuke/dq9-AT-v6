"""Historical experiment invariants only; NOT approval of its use in the engine."""
import sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from validation.legacy_feedback import propose,discrimination

base=dict(zone=20001,lag=0,height_q12=0,clock=0,phase=0,tod=0,dz_q12=0)
meta={'p0':dict(base,dx_q12=0),'p1':dict(base,dx_q12=128)}
# Later score must not outweigh earlier evidence after any path is unsupported.
scores={'p0':{10:(4,((1,.8),(4,0.))),11:(4,((1,.1),(4,1.)))},'p1':{10:(6,((1,.2),(4,100.))),11:(6,((1,.9),(4,0.)))}}
st,n=discrimination(scores,meta);assert n==2 and st['p0']['wins']==st['p1']['wins']==1
p,_,_=propose(scores,meta,64,4);assert len(p)==4 and all(m not in meta.values() for m in p)
assert len(scores)==2 and all(set(v)=={10,11} for v in scores.values())
ties={k:{10:(4,((1,.8),(4,100 if k=='p0' else 0))),11:(4,((1,.5),))} for k in meta}
assert propose(ties,meta,64,4)[0]==[]
# Clock differences cannot masquerade as positional evidence.
different={k:dict(v,clock=i) for i,(k,v) in enumerate(meta.items())}
assert propose(scores,different,64,4)[0]==[]
print('PASS retired experiment invariants (not a production feedback test)')
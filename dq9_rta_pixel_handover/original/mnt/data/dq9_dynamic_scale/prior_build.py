"""Export two graphs with no species-specific initializer or teacher bank.

Reuse the directly solved paired-background projection from the earlier model.
Teacher clips and candidate IDs are runtime inputs, not initializers.
"""
from pathlib import Path
import argparse,json,numpy as np
from graph import Graph

HERE=Path(__file__).resolve().parent

def fields(b):
    def var(i):
        n=s=0
        while True:
            v=b[i];i+=1;n|=(v&127)<<s;s+=7
            if v<128:return n,i
    i=0
    while i<len(b):
        k,i=var(i);w=k&7
        if w==0:v,i=var(i)
        elif w==2:
            n,i=var(i);v=b[i:i+n];i+=n
        elif w==5:v=b[i:i+4];i+=4
        elif w==1:v=b[i:i+8];i+=8
        else:raise ValueError(w)
        yield k>>3,v

def weights(path):
    graph=next(v for k,v in fields(path.read_bytes()) if k==7)
    out={}
    for k,t in fields(graph):
        if k!=5:continue
        f=list(fields(t));name=next(v.decode() for k,v in f if k==8)
        if name not in ('spatial','spatial_bias','temporal','bias'):continue
        dims=[v for k,v in f if k==1];raw=next(v for k,v in f if k==9)
        out[name]=np.frombuffer(raw,dtype='<f4').reshape(dims).copy()
    assert set(out)=={'spatial','spatial_bias','temporal','bias'}
    return out

def encode(g,x,w,out):
    op=g.op;C=g.constant
    for k,v in w.items():g.c(k,v)
    x=op('Reshape',x,C(np.array([-1,3,1728],np.int64)))
    x=op('Add',op('MatMul',x,'spatial'),'spatial_bias')
    z=op('Add',op('MatMul',op('Flatten',x,axis=1),'temporal'),'bias')
    norm=op('Sqrt',op('Max',op('ReduceSum',op('Mul',z,z),C(np.array([1],np.int64)),keepdims=1),C(np.float32(1e-8))))
    return op('Div',z,norm,out=out)

def export(source,out):
    w=weights(source);d=w['temporal'].shape[1];out.mkdir(exist_ok=True,parents=True)
    g=Graph('DQ9SharedClipEncoder');encode(g,'roi_frames',w,'embedding')
    a=g.save(out/'encoder.onnx',[('roi_frames',['batch',9,24,24])],[('embedding',['batch',d])])
    g=Graph('DQ9RuntimeTeacherMatcher');op=g.op;C=g.constant
    # Arbitrary class count K and views V; padded views masked by teacher_valid.
    z=encode(g,'teacher_frames',w,'teacher_embedding_flat')
    sim=op('MatMul','query_embedding',op('Transpose',z,perm=[1,0]))
    shape=op('Concat',op('Gather',op('Shape','query_embedding'),C(np.array([0],np.int64)),axis=0),op('Shape','teacher_valid'),axis=0)
    s=op('Reshape',sim,shape)
    s=op('Where','teacher_valid',s,C(np.float32(-2)))
    op('ReduceMax',s,axes=[2],keepdims=0,out='candidate_scores')
    idx=op('ArgMax','candidate_scores',axis=1,keepdims=0)
    op('Gather','candidate_ids',idx,axis=0,out='species_id')
    op('ReduceMax','candidate_scores',axes=[1],keepdims=0,out='best_score')
    b=g.save(out/'match.onnx',[('query_embedding',['batch',d]),('teacher_frames',['K','V',9,24,24]),('teacher_valid',['K','V'],9),('candidate_ids',['K'],7)],[('candidate_scores',['batch','K']),('species_id',['batch'],7),('best_score',['batch'])])
    # Host validates at least one valid view per candidate. Model does no map/ROI/track policy.
    report={'encoder':a,'matcher':b,'embedding_dim':d,'fixed_species':0,'fixed_teacher_images':0,'gradient_updates':0,'projection_source':str(source.name)}
    (out/'build.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(report)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--out',type=Path,default=HERE);a=p.parse_args();export(a.source,a.out)
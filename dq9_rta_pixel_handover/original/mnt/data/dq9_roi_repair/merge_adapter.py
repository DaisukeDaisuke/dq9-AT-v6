"""Merge the existing ROI detector with the shared dynamic teacher matcher.
No new detector/classification weights, ROIAlign and ID state routing only.
The host owns thresholds, map candidates and state; teacher embeddings are
runtime inputs obtained by encoding freshly generated teacher images.
"""
import pathlib,numpy as np,json
from graph import Graph
from prior_build import fields,weights
HERE=pathlib.Path(__file__).resolve().parent
DETECT=pathlib.Path('/mnt/data/dq9_capacity/real_96_1024.onnx')
ENC=pathlib.Path('/mnt/data/dq9_dynamic_teacher/encoder.onnx')
K=96
def load_detector(g):
    graph=next(v for k,v in fields(DETECT.read_bytes()) if k==7)
    for k,v in fields(graph):
        if k==1:g.nodes.append(v)
        if k==5:
            f=list(fields(v));name=next(x.decode() for k,x in f if k==8);dims=[x for k,x in f if k==1];dt=next(x for k,x in f if k==2);raw=next(x for k,x in f if k==9);g.c(name,np.frombuffer(raw,dtype={1:'<f4',7:'<i8',9:'?'}[dt]).reshape(dims).copy())
    g.n=10000
def encode(g,x,w,out):
    # Detector already has a tensor named 'bias'; keep both networks isolated.
    op=g.op;C=g.constant
    for k,v in w.items():g.c('species_'+k,v)
    x=op('Reshape',x,C(np.array([-1,3,1728],np.int64)))
    x=op('Add',op('MatMul',x,'species_spatial'),'species_spatial_bias')
    z=op('Add',op('MatMul',op('Flatten',x,axis=1),'species_temporal'),'species_bias')
    norm=op('Sqrt',op('Max',op('ReduceSum',op('Mul',z,z),C(np.array([1],np.int64)),keepdims=1),C(np.float32(1e-8))))
    return op('Div',z,norm,out=out)
def export(encoder=ENC,raw=False,adapter=None):
    w=weights(encoder);d=w['temporal'].shape[1];g=Graph('DQ9FusedROIAndRuntimeTeacherMatcher');load_detector(g);op=g.op;C=g.constant
    def uns(x,axis):return op('Unsqueeze',x,C(np.array([axis],np.int64)))
    def gather(x,i,axis):return op('Gather',x,C(np.array(i,np.int64)),axis=axis)
    def add(a,b):return op('Add',a,b)
    def sub(a,b):return op('Sub',a,b)
    def mul(a,b):return op('Mul',a,b)
    def half(a):return mul(a,C(np.float32(.5)))
    def roi(frame,boxes):
        x1,y1,x2,y2=[gather(boxes,i,1) for i in range(4)];cx=half(add(x1,x2));cy=half(add(y1,y2));s=half(mul(op('Max',op('Max',sub(x2,x1),sub(y2,y1)),C(np.float32(4))),C(np.float32(1.12))))
        b=op('Concat',*[uns(a,1) for a in (sub(cx,s),sub(cy,s),add(cx,s),add(cy,s))],axis=1)
        return op('RoiAlign',gather('frames',list(range(frame*3,(frame+1)*3)),1),b,C(np.zeros(K,np.int64)),mode='avg',output_height=24,output_width=24,sampling_ratio=2,spatial_scale=1.0)
    def prev(which,ids):
        same=op('And',op('Equal',uns('track_ids',1),uns(ids,0)),uns('valid',1));count=op('ReduceSum',op('Cast',same,to=7),C(np.array([1],np.int64)),keepdims=0);exists=op('Greater',count,C(np.int64(0)));ix=op('ArgMax',op('Cast',same,to=7),axis=1,keepdims=0);return op('Gather',which,ix,axis=0),exists
    last=roi(2,'boxes');p1,m1=prev('prev_boxes','prev_ids');p2,m2=prev('prev2_boxes','prev2_ids');v1=roi(1,p1);v2=roi(0,p2)
    def mask(x):return uns(uns(uns(x,1),2),3)
    v1=op('Where',mask(m1),v1,last);v2=op('Where',mask(op('And',m1,m2)),v2,v1)
    x=op('Concat',v2,v1,last,axis=1,out='roi_frames');q=encode(g,x,w,'query_embedding')
    if adapter is not None:
        g.c('real_domain_adapter',adapter);q=op('MatMul',q,'real_domain_adapter');q=op('Div',q,op('Sqrt',op('Max',op('ReduceSum',op('Mul',q,q),C(np.array([1],np.int64)),keepdims=1),C(np.float32(1e-8)))))
    if raw:z=encode(g,'teacher_frames',w,'teacher_embedding_flat')
    else:z=op('Reshape','teacher_embedding',C(np.array([-1,d],np.int64)))
    sim=op('MatMul',q,op('Transpose',z,perm=[1,0]));shape=op('Concat',C(np.array([K],np.int64)),op('Shape','teacher_valid'),axis=0);s=op('Reshape',sim,shape);s=op('Where','teacher_valid',s,C(np.float32(-2)));op('ReduceMax',s,axes=[2],keepdims=0,out='candidate_scores');ix=op('ArgMax','candidate_scores',axis=1,keepdims=0);op('Gather','candidate_ids',ix,axis=0,out='species_id');op('ReduceMax','candidate_scores',axes=[1],keepdims=0,out='best_score')
    ins=[('frames',[1,9,192,256]),('prev_boxes',[K,4]),('prev_ids',[K],7),('next_id',[1],7),('threshold',[1]),('prev2_boxes',[K,4]),('prev2_ids',[K],7),('teacher_frames',['K','V',9,24,24]) if raw else ('teacher_embedding',['K','V',d]),('teacher_valid',['K','V'],9),('candidate_ids',['K'],7)]
    outs=[('boxes',[K,4]),('scores',[K]),('valid',[K],9),('track_ids',[K],7),('next_id_out',[1],7),('predicted_previous_center',[K,2]),('candidate_scores',[K,'K']),('species_id',[K],7),('best_score',[K]),('roi_frames',[K,9,24,24])]
    p=HERE/('fused_raw_teacher.onnx' if raw else 'fused_cached_teacher.onnx');return g.save(p,ins,outs)
if __name__=='__main__':
    print(export(),flush=True);print(export(raw=True),flush=True)
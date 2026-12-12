"""Nested analytic spectral projections, equal paired data for all widths.
No gradient optimization, no learned class-specific prototypes in exported weights.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','3')
os.environ.setdefault('OMP_NUM_THREADS','3')
import sys,json,time,pathlib
import numpy as np,cv2,scipy.linalg as la
from graph import Graph
from prior_build import encode
HERE=pathlib.Path(__file__).resolve().parent
sys.path.append('/mnt/data/dq9_lighting_nn')
from compare_lighting import paste
import data
OLD=pathlib.Path('/tmp/dq9clipatlas'); LIT=pathlib.Path('/tmp/dq9lightingatlas')

def build():
    cv2.setNumThreads(1);rng=np.random.default_rng(6403);t=time.perf_counter()
    meta=json.loads((OLD/'meta.json').read_text());profiles=json.loads((LIT/'profiles.json').read_text())['profiles'];_,_,rows=data.labels();bg=data.training_backgrounds(rows,rng,512)
    keys=[(int(s),key) for s,v in meta['classes'].items() for key in v['clips'] if (LIT/(key+'.npz')).exists()];n=len(keys)
    # Store both composite images compactly as uint8; same data across scales.
    X=np.empty((n,2,3,1728),np.uint8);ids=[];n_lit=0
    for i,(sid,key) in enumerate(keys):
        a=np.load(OLD/(key+'.npz'))['rgba'];z=np.load(LIT/(key+'.npz'));j=i%2
        fog=profiles[int(z['profiles'][j])]['fog'];g=min(128,fog['density'][int(z['depth'][j])])/128 if fog and fog['enabled'] and fog['mode']==0 else 0
        l=z['rgba'][j];vis=l[l[:,:,:,3]>127,:3];use=i%2==0 and g<=.5 and len(vis)>0 and np.std(vis,axis=0).mean()>=8
        n_lit+=int(use);ids.append(sid)
        for k in range(2):
            p=paste(l if use else a,bg[rng.integers(len(bg))],rng,'lit' if use else 'unlit');X[i,k]=p.transpose(0,3,1,2).reshape(3,1728)
    prep=time.perf_counter()-t; print('paired clips',n,'lit',n_lit,'prep',prep,flush=True)
    t=time.perf_counter();mu=np.zeros(1728,np.float64);G=np.zeros((1728,1728),np.float64)
    for a in np.array_split(X,48):
        z=a.mean(1,dtype=np.float32).reshape(-1,1728)/255;mu+=z.sum(0,dtype=np.float64);G+=z.T@z
    mu=(mu/(3*n)).astype(np.float32);G=(G/(3*n)-np.outer(mu,mu)).astype(np.float32)
    spatial_dim=1024; e,V=la.eigh(G,subset_by_index=[1728-spatial_dim,1727]);V=V[:,::-1].copy();del G
    print('spatial solved',time.perf_counter()-t,flush=True)
    d=3*spatial_dim;S=np.zeros((d,d),np.float64);N=np.zeros((d,d),np.float64);m=np.zeros(d,np.float64)
    for a in np.array_split(X,48):
        z=((a.reshape(-1,1728).astype(np.float32)/255-mu)@V).reshape(len(a),2,d);p=z.mean(1);q=(z[:,0]-z[:,1])/np.sqrt(2);m+=p.sum(0,dtype=np.float64);S+=p.T@p;N+=q.T@q
    del X; m=(m/n).astype(np.float32);S=(S/n-np.outer(m,m)).astype(np.float32);N=(N/n).astype(np.float32);N.flat[::d+1]+=.003
    print('temporal covariance',time.perf_counter()-t,flush=True)
    e,W=la.eigh(S,N,driver='gvd');e=np.maximum(e[::-1],0);W=(W[:,::-1]*np.sqrt(e/(e+.35))).astype(np.float32);del S,N
    print('solve seconds',time.perf_counter()-t,flush=True)
    results={}
    for dim in [768,1536,3072]:
        U=W[:,:dim].copy();w=dict(spatial=V,spatial_bias=-mu@V,temporal=U,bias=-m@U)
        g=Graph('DQ9NestedAnalyticEncoder');encode(g,'roi_frames',w,'embedding');p=HERE/f'encoder_{dim}.onnx';results[str(dim)]=g.save(p,[('roi_frames',['batch',9,24,24])],[('embedding',['batch',dim])]);print('export',dim,results[str(dim)],flush=True)
    (HERE/'build_metrics.json').write_text(json.dumps(dict(pairs=n,composite_clips=2*n,lit_pairs=n_lit,classes=len(set(ids)),spatial_dim=spatial_dim,prep_seconds=prep,solve_export_seconds=time.perf_counter()-t,gradient_updates=0,models=results),indent=2),encoding='utf-8')

def matcher():
    # Teacher vectors produced by same encoder from runtime-generated images.
    # D is dynamic: this single graph works with all three dimensions.
    g=Graph('DQ9DynamicTeacherVectorMatcher');op=g.op;C=g.constant
    z=op('Flatten','teacher_embedding',axis=2) if False else op('Reshape','teacher_embedding',op('Concat',C(np.array([-1],np.int64)),op('Gather',op('Shape','teacher_embedding'),C(np.array([2],np.int64)),axis=0),axis=0))
    s=op('MatMul','query_embedding',op('Transpose',z,perm=[1,0]));shape=op('Concat',op('Gather',op('Shape','query_embedding'),C(np.array([0],np.int64)),axis=0),op('Shape','teacher_valid'),axis=0);s=op('Reshape',s,shape);s=op('Where','teacher_valid',s,C(np.float32(-2)));op('ReduceMax',s,axes=[2],keepdims=0,out='candidate_scores');ix=op('ArgMax','candidate_scores',axis=1,keepdims=0);op('Gather','candidate_ids',ix,axis=0,out='species_id');op('ReduceMax','candidate_scores',axes=[1],keepdims=0,out='best_score')
    g.save(HERE/'match_vectors.onnx',[('query_embedding',['B','D']),('teacher_embedding',['K','V','D']),('teacher_valid',['K','V'],9),('candidate_ids',['K'],7)],[('candidate_scores',['B','K']),('species_id',['B'],7),('best_score',['B'])])
if __name__=='__main__':
    build();matcher()
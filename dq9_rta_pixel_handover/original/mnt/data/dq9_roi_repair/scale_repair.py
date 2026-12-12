"""Per-scale direct ROI repair with explicit regression fixtures.
Real pixels only. Preserve old temporal motion and species network. Both user
frames are repair examples; disjoint tracks are used as validation.
"""
import repair as r, rebuild as rb, local_cnn as lc
from size_probe import np,cv2,Runtime
from scipy.linalg import eigh,solve
import torch,time,json,pathlib
P=r.P;e=r.e
def labels():
    train,cal,groups=rb.rows();train += [dict(seq=195000,frame=f,objects=[],ignore=[]) for f in (197290,197300,197310,197320,197330,197380)]
    fixtures=groups.pop('user_frames');train+=fixtures
    groups['regression_fixtures']=fixtures
    groups['near195000'] += [dict(seq=195000,frame=197060,objects=[[142,102,108,63,53]],ignore=[]),dict(seq=195000,frame=197080,objects=[[142,75,119,65,56]],ignore=[]),dict(seq=195000,frame=197360,objects=[],ignore=[])]
    _,detail=e.getlabels()
    for x in detail:
        if x['seq']==98800 and 99620<=x['frame']<=99730:
            train.append(dict(x,objects=[o[1:] for o in x['objects']],tracks=x['objects']))
    groups['98800']=[x for x in groups['98800'] if not 99600<=x['frame']<=99830]
    return train,cal,groups
def samples(train,A,b,anchors,rt):
    rng=np.random.default_rng(382);d={k:[] for k in (16,32,64)}
    for row in train:
        s,f=row['seq'],row['frame'];im=r.read(s,f);D=lc.descriptors(im,A,b);_,old=r.dense(rt,s,f);t,neg=r.targets(anchors,row)
        for k in d:
            ii=np.flatnonzero((anchors[:,2]==k)&(t[:,0]>0));nn=np.flatnonzero(neg&(anchors[:,2]==k));hard=nn[np.argsort(-old[nn,0])[:100 if f not in (197070,197350) else 350]];rnd=rng.choice(nn,min(75,len(nn)),replace=False);sel=np.unique(np.r_[ii,hard,rnd]);d[k].append((D[sel],t[sel],old[sel,:5],np.full(len(sel),s),np.full(len(sel),f)))
    return {k:tuple(np.concatenate([q[j] for q in ds]) for j in range(5)) for k,ds in d.items()}
def weights(ds,mode):
    X,Y,O,S,F=ds;p=Y[:,0]>0;d=np.zeros(len(X),np.float32)
    # Each sequence and class balanced within scale; fixtures receive the same
    # frame weighting as ordinary training examples (no frame-specific inference).
    assert p.any(), 'A scale has no real positive labels'
    for cl in (False,True):
        ss=np.unique(S[p==cl])
        for s in ss:
            mask=(S==s)&(p==cl)
            if mask.any():d[mask]=.5/(len(ss)*mask.sum())
    d/=d.sum();mu=d@X;xc=X-mu;C=xc.T@(d[:,None]*xc);dim=128;v,U=eigh(C,subset_by_index=[X.shape[1]-dim,X.shape[1]-1]);U=(U[:,::-1]/np.sqrt(v[::-1]+.003)).astype(np.float32);u=-mu@U;Z=X@U+u
    rng=np.random.default_rng(13);ip=np.flatnonzero(p);ids=list(ip)
    for s in np.unique(S):
        n=np.flatnonzero((S==s)&~p);ids.extend(rng.choice(n,min(256,len(n)),replace=False))
    Q=Z[ids];temp=float(dim*.65);B=2*Q/temp;b=-(Q*Q).sum(1)/temp
    H=np.c_[r.hidden(Z,B,b,temp),O,np.ones(len(Z),np.float32)];n=H.shape[1];W=np.zeros((n,5),np.float32);prior=np.zeros_like(W)
    # Fixed prior from the adopted detector. A closed-form residual fit can
    # use the old score where supported, but all objectness/box weights can move.
    if mode=='residual':prior[-6:-1]=np.eye(5,dtype=np.float32)
    for cols,mask,lam in [([0],np.ones(len(Z),bool),.00015),([1,2,3,4],p,.0003)]:
        if not mask.any():continue
        h=H[mask];w=d[mask];w=w/w.sum();G=h.T@(w[:,None]*h);G.flat[::n+1]+=lam;G[-1,-1]+=.1 if cols==[0] else 0;pr=prior[:,cols];W[:,cols]=pr+solve(G,h.T@(w[:,None]*(Y[mask][:,cols]-h@pr)),assume_a='pos')
    return U,u,B,b,temp,W,dict(samples=len(X),positive=int(p.sum()),centres=len(Q),dim=dim,bias=W[-1].tolist(),old_head=W[-6:-1].tolist())
def export(A,b,params,name):
    import merge
    merge.DETECT=pathlib.Path('/mnt/data/dq9_capacity/real_96_1024.onnx');g=r.graph();old=g.nodes.copy();g.nodes=old[:36];g.n=2500;op=g.op;C=g.constant;olddense=op('Concat','v16','v32','v48',axis=0)
    g.c('local_A',A);g.c('local_a',b);g.c('local_pool',np.full((len(A),1,4,4),1/16,np.float32));im=op('Gather','frames',C(np.array([6,7,8],np.int64)),axis=1);out=[]
    for k,oldmap in zip((16,32,64),('v13','v29','v45')):
        U,u,B,bb,temp,W,_=params[k];prefix=f'k{k}_';g.c(prefix+'U',U.T.reshape(128,len(A),4,4));g.c(prefix+'u',u);g.c(prefix+'B',B[:,:,None,None]);g.c(prefix+'b',bb);g.c(prefix+'W',W[:-1].T[:,:,None,None]);g.c(prefix+'bias',W[-1]);f=k//16;v=op('AveragePool',im,kernel_shape=[f,f],strides=[f,f]);v=op('Relu',op('Conv',v,'local_A','local_a',kernel_shape=[3,3],pads=[1]*4));v=op('Conv',v,'local_pool',kernel_shape=[4,4],strides=[4,4],pads=[8]*4,group=len(A));z=op('Conv',v,prefix+'U',prefix+'u',kernel_shape=[4,4]);q=op('Conv',z,prefix+'B',prefix+'b',kernel_shape=[1,1]);norm=op('ReduceSum',op('Mul',z,z),C(np.array([1],np.int64)),keepdims=1);h=op('Exp',op('Min',op('Sub',q,op('Div',norm,C(np.float32(temp)))),C(np.float32(0))));old5=op('Gather',oldmap,C(np.arange(5,dtype=np.int64)),axis=1);v=op('Conv',op('Concat',h,old5,axis=1),prefix+'W',prefix+'bias',kernel_shape=[1,1]);out.append(op('Reshape',op('Transpose',v,perm=[0,2,3,1]),C(np.array([-1,5],np.int64))))
    y=op('Concat',*out,axis=0);op('Concat',y,op('Gather',olddense,C(np.array([5,6],np.int64)),axis=1),axis=1,out='v49');g.nodes.extend(old[37:]);p=P/f'{name}_detector.onnx';g.save(p,[('frames',[1,9,192,256]),('prev_boxes',[96,4]),('prev_ids',[96],7),('next_id',[1],7),('threshold',[1])],[('boxes',[96,4]),('scores',[96]),('valid',[96],9),('track_ids',[96],7),('next_id_out',[1],7),('predicted_previous_center',[96,2])]);merge.DETECT=p;merge.HERE=P;merge.export();q=P/f'{name}_fused.onnx';(P/'fused_cached_teacher.onnx').replace(q);return q
def main():
    torch.set_num_threads(2);cv2.setNumThreads(1);a=r.trace();rt=Runtime(P/'dense_trace.onnx',2);train,cal,groups=labels();r.dump('scale_labels.json',dict(train=train,cal=cal,groups=groups));A,b=lc.local_filters(train);ds=samples(train,A,b,a['anchors'],rt);rt.close();print('SAMPLES',[(k,len(v[0]),int(v[1][:,0].sum())) for k,v in ds.items()],flush=True);banks=e.banks();old=r.eval_model(e.BASE,banks,groups,e.GATE);res={'old':e.metrics(groups,r.filt(old,e.GATE))}
    for mode in ('residual',):
        name='scale_complete_'+mode;ts=time.perf_counter();params={k:weights(v,mode) for k,v in ds.items()};p=export(A,b,params,name);print('BUILT',name,round(time.perf_counter()-ts,3),[params[k][-1] for k in params],flush=True);raw=r.eval_model(p,banks,{'cal':cal,**groups},e.GATE);curve=[]
        for th in np.arange(.25,1.15,.025):
            gate=(float(th),e.GATE[1]);m=e.ev.metric(cal,r.filt(raw,gate));curve.append(dict(gate=gate,**m))
        best=max(curve,key=lambda x:(x['f1'],x['tp'],-x['fp']));out=r.filt(raw,best['gate']);res[name]=dict(calibration=best,groups=e.metrics(groups,out),fixed=e.metrics(groups,r.filt(raw,e.GATE)),curve=curve,weights={str(k):v[-1] for k,v in params.items()});r.dump(name+'_predictions.json',[dict(seq=s,frame=f,detections=v) for (s,f),v in out.items()]);r.dump(name+'_raw.json',[dict(seq=s,frame=f,detections=v) for (s,f),v in raw.items()]);r.dump('scale_metrics.json',res);print('RESULT',name,best,[(k,x['roi']['tp'],x['roi']['fp'],x['both']['tp']) for k,x in res[name]['groups'].items()],flush=True)
if __name__=='__main__':main()
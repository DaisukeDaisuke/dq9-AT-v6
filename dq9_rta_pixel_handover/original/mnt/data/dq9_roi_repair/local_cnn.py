"""Spatial CNN objectness + box, analytically generated from real image patches.
Old temporal motion head retained unchanged. All classifiers are ridge solves.
No synthetic positives, no external detector, no frame-specific inference rule.
"""
import rebuild as rb, repair as r
from size_probe import np,cv2,Graph,Runtime,fields
import torch,torch.nn.functional as F
from scipy.linalg import eigh,solve
import time,json,pathlib
P=r.P;e=r.e
def local_filters(train):
    rng=np.random.default_rng(16);x=[]
    for row in train:
        im=r.read(row['seq'],row['frame']).astype(np.float32)/255
        for f in (1,2,4):
            a=cv2.resize(im,(256//f,192//f),interpolation=cv2.INTER_AREA);p=np.lib.stride_tricks.sliding_window_view(a,(3,3),axis=(0,1)).reshape(-1,27);x.append(p[rng.choice(len(p),min(192,len(p)),replace=False)])
            for o in row['objects']:
                q=np.asarray(o[1:])/f;x1,y1=np.maximum(0,np.floor(q[:2]).astype(int));x2,y2=np.minimum([a.shape[1]-2,a.shape[0]-2],np.ceil(q[:2]+q[2:]).astype(int));
                if x2>x1 and y2>y1:
                    pp=np.lib.stride_tricks.sliding_window_view(a,(3,3),axis=(0,1))[y1:y2,x1:x2].reshape(-1,27);x.append(pp[rng.choice(len(pp),min(160,len(pp)),replace=False)])
    X=np.concatenate(x);mu=X.mean(0);X-=mu;v,U=eigh(X.T@X/len(X));A=(U/np.sqrt(v+.0025)).astype(np.float32);A=np.c_[A,-A];b=-mu@A;return A.T.reshape(-1,3,3,3).copy(),b.astype(np.float32)
def descriptors(im,A,b):
    x=torch.from_numpy(im.transpose(2,0,1).copy()[None]).float()/255;A=torch.from_numpy(A);b=torch.from_numpy(b);out=[]
    with torch.no_grad():
        for k in (16,32,64):
            fac=k//16;v=F.avg_pool2d(x,fac,fac);v=F.relu(F.conv2d(v,A,b,padding=1));v=F.avg_pool2d(F.pad(v,(8,8,8,8)),4,4);v=F.unfold(v,(4,4)).squeeze(0).T.contiguous().numpy();out.append(v)
    return np.concatenate(out)
def fit_data(train,rt,anchors,A,b):
    rng=np.random.default_rng(987);X=[];Y=[];S=[]
    for row in train:
        s,f=row['seq'],row['frame'];im=r.read(s,f);D=descriptors(im,A,b);_,old=r.dense(rt,s,f);t,neg=r.targets(anchors,row);pos=np.flatnonzero(t[:,0]);ii=list(pos)
        for k in (16,32,64):
            n=np.flatnonzero(neg&(anchors[:,2]==k));hard=n[np.argsort(-old[n,0])[:70]];rnd=rng.choice(n,min(60,len(n)),replace=False);ii.extend(np.unique(np.r_[hard,rnd]))
        ii=np.array(ii);X.append(D[ii]);Y.append(t[ii]);S.extend([s]*len(ii))
        # Flips from real pixels, using the exact same full-frame network.
        if len(pos):
            v=descriptors(im[:,::-1].copy(),A,b);a=anchors[pos].copy();a[:,0]=256-a[:,0];lookup={tuple(z):i for i,z in enumerate(anchors)};ix=[lookup[tuple(z)] for z in a];tt=t[pos].copy();tt[:,1]*=-1;X.append(v[ix]);Y.append(tt);S.extend([s]*len(pos))
    return np.concatenate(X),np.concatenate(Y),np.array(S)
def project(X,Y,S):
    p=Y[:,0]>0;d=np.zeros(len(X),np.float32)
    for s in np.unique(S):
        for q in (False,True):
            m=(S==s)&(p==q);d[m]=1/max(1,m.sum())
    d/=d.sum();mu=d@X;xc=X-mu;G=xc.T@(d[:,None]*xc);eig,V=eigh(G,subset_by_index=[X.shape[1]-192,X.shape[1]-1]);A=(V[:,::-1]/np.sqrt(eig[::-1]+.01)).astype(np.float32);b=-mu@A;Z=X@A+b;return A,b,Z,d
def fit(Z,Y,S,d,mult):
    rng=np.random.default_rng(198);p=Y[:,0]>0;ids=list(np.flatnonzero(p));
    for s in np.unique(S):
        m=np.flatnonzero((S==s)&~p);ids.extend(rng.choice(m,min(len(m),256),replace=False))
    Q=Z[ids];temp=float(Z.shape[1]*mult);B=2*Q/temp;b=-(Q*Q).sum(1)/temp;H=np.c_[r.hidden(Z,B,b,temp),np.ones(len(Z),np.float32)];n=H.shape[1];W=np.zeros((n,5),np.float32)
    for cols,mask,lam in [([0],np.ones(len(Z),bool),.001),([1,2,3,4],p,.001)]:
        h=H[mask];w=d[mask];w/=w.sum();G=h.T@(w[:,None]*h);G.flat[::n+1]+=lam
        # Unknown appearance must not inherit a 0.5 objectness intercept.
        # Penalize the score bias; box heads keep their fitted prior.
        if cols==[0]:G[-1,-1]+=.5
        W[:,cols]=solve(G,h.T@(w[:,None]*Y[mask][:,cols]),assume_a='pos')
    return B,b,temp,np.vstack([np.zeros((Z.shape[1],5),np.float32),W])
def export(A,b,U,u,B,bb,temp,W,name):
    import merge
    merge.DETECT=pathlib.Path('/mnt/data/dq9_capacity/real_96_1024.onnx')
    g=r.graph();old=g.nodes.copy();g.nodes=old[:36];g.n=2000;op=g.op;C=g.constant
    olddense=op('Concat','v16','v32','v48',axis=0)
    g.c('local_A',A);g.c('local_a',b);g.c('local_U',U.T.reshape(192,len(A),4,4));g.c('local_u',u);g.c('local_B',B[:,:,None,None]);g.c('local_b',bb);g.c('local_W',W[:-1].T[:,:,None,None]);g.c('local_bias',W[-1]);out=[]
    im=op('Gather','frames',C(np.array([6,7,8],np.int64)),axis=1);g.c('local_pool',np.full((len(A),1,4,4),1/16,np.float32))
    for k in (16,32,64):
        f=k//16;v=op('AveragePool',im,kernel_shape=[f,f],strides=[f,f]);v=op('Relu',op('Conv',v,'local_A','local_a',kernel_shape=[3,3],pads=[1]*4));v=op('Conv',v,'local_pool',kernel_shape=[4,4],strides=[4,4],pads=[8]*4,group=len(A));z=op('Conv',v,'local_U','local_u',kernel_shape=[4,4]);q=op('Conv',z,'local_B','local_b',kernel_shape=[1,1]);norm=op('ReduceSum',op('Mul',z,z),C(np.array([1],np.int64)),keepdims=1);h=op('Exp',op('Min',op('Sub',q,op('Div',norm,C(np.float32(temp)))),C(np.float32(0))));v=op('Conv',op('Concat',z,h,axis=1),'local_W','local_bias',kernel_shape=[1,1]);out.append(op('Reshape',op('Transpose',v,perm=[0,2,3,1]),C(np.array([-1,5],np.int64))))
    out=op('Concat',*out,axis=0);motion=op('Gather',olddense,C(np.array([5,6],np.int64)),axis=1);op('Concat',out,motion,axis=1,out='v49');g.nodes.extend(old[37:]);p=P/f'{name}_detector.onnx'
    g.save(p,[('frames',[1,9,192,256]),('prev_boxes',[96,4]),('prev_ids',[96],7),('next_id',[1],7),('threshold',[1])],[('boxes',[96,4]),('scores',[96]),('valid',[96],9),('track_ids',[96],7),('next_id_out',[1],7),('predicted_previous_center',[96,2])]);import merge;merge.DETECT=p;merge.HERE=P;merge.export();q=P/f'{name}_fused.onnx';(P/'fused_cached_teacher.onnx').replace(q);return q
def main():
    torch.set_num_threads(2);cv2.setNumThreads(1);a=r.trace();rt=Runtime(P/'dense_trace.onnx',2);train,cal,groups=rb.rows()
    train += [dict(seq=195000,frame=f,objects=[],ignore=[]) for f in (197290,197300,197310,197320,197330,197380)]
    groups['near195000'] += [dict(seq=195000,frame=197360,objects=[],ignore=[])]
    r.dump('local_labels.json',dict(train=train,cal=cal,groups=groups));A,b=local_filters(train);X,Y,S=fit_data(train,rt,a['anchors'],A,b);rt.close();print('LOCAL DATA',X.shape,int(Y[:,0].sum()),flush=True);U,u,Z,d=project(X,Y,S);del X;banks=e.banks();res={}
    old=r.eval_model(e.BASE,banks,groups,e.GATE);res['old']=e.metrics(groups,r.filt(old,e.GATE))
    for mult in (.45,1.5):
        t=time.perf_counter();B,bb,temp,W=fit(Z,Y,S,d,mult);name='local'+str(mult).replace('.','_');path=export(A,b,U,u,B,bb,temp,W,name);print('BUILT',name,time.perf_counter()-t,flush=True);raw=r.eval_model(path,banks,{'cal':cal,**groups},e.GATE);curve=[]
        for th in np.arange(.15,1.25,.025):
            gate=(float(th),e.GATE[1]);m=e.ev.metric(cal,r.filt(raw,gate));curve.append(dict(gate=gate,**m))
        best=max(curve,key=lambda x:(x['f1'],x['tp'],-x['fp']));out=r.filt(raw,best['gate']);res[name]=dict(calibration=best,groups=e.metrics(groups,out),fixed=e.metrics(groups,r.filt(raw,e.GATE)),curve=curve);r.dump(name+'_predictions.json',[dict(seq=s,frame=f,detections=v) for (s,f),v in out.items()]);r.dump(name+'_raw.json',[dict(seq=s,frame=f,detections=v) for (s,f),v in raw.items()]);r.dump('local_metrics.json',res);print('RESULT',name,best,[(k,x['roi']['tp'],x['roi']['fp'],x['both']['tp']) for k,x in res[name]['groups'].items()],flush=True)
if __name__=='__main__':main()
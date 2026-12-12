"""Alternative direct construction, preserving screen-input ONNX and dynamic teachers.
Current-image vs three-image representation ablation on identical real labels.
"""
import repair as r
from size_probe import np,cv2,Runtime
import json,time,pathlib,sys
from scipy.linalg import eigh,solve
P=r.P;e=r.e
def rows():
    tr,_,groups=r.make_rows();g,detail=e.getlabels()
    # Extra manually inspected boxes, including different action poses. These
    # are NOT the two requested regression frames, or the independent tracks.
    more={196870:[141,99,36,44],196890:[141,99,39,44],196910:[140,99,39,44],196930:[141,99,36,44],196950:[141,99,37,44],196970:[141,99,38,44],196990:[141,99,37,44],197010:[140,99,39,44],197030:[139,106,44,42],197050:[115,96,50,57],197090:[77,124,64,52],197110:[50,139,65,53],197120:[40,138,68,54],197130:[35,129,58,63],197410:[24,137,43,48],197420:[45,137,48,55],197430:[57,149,75,43],197440:[77,96,51,69],197450:[80,93,50,73],197470:[99,63,46,80],197480:[100,65,46,79]}
    for f,b in more.items():tr.append(dict(seq=195000,frame=f,objects=[[142,*b]],ignore=[],tracks=[['scytheA' if f<197200 else 'scytheB',142,*b]]))
    # First independent night trajectory as construction data, second as test.
    aa=groups['190000_other'];tr.extend([dict(x,tracks=[['scytheC',*o] for o in x['objects']]) for x in aa if x['frame']<192000]);groups['190000_other']=[x for x in aa if x['frame']>=192000]
    # Add existing dense visual annotations to avoid impoverished small-model corpus.
    for x in detail:
        if x['seq']==78000:
            tr.append(dict(x,objects=[o[1:] for o in x['objects']],tracks=x['objects']))
    # Explicit calibration separate from fit; same story, not independent recording.
    cal=[x for x in tr if x['seq']==78000 and x['frame']>=79180]+[x for x in tr if x['seq']==195000 and x['frame'] in (196950,197030,197420,197480,197340)]
    ck={(x['seq'],x['frame']) for x in cal};tr=[x for x in tr if (x['seq'],x['frame']) not in ck];tr=list({(x['seq'],x['frame']):x for x in tr}.values());cal=list({(x['seq'],x['frame']):x for x in cal}.values())
    # Negative frames of actual menu/room scenes already inspected in prior work.
    return tr,cal,groups
def patch_array(ims,anchors):
    # same padding and averaging as exported network
    out=[]
    for cx,cy,k in anchors.astype(int):
        out.append(e.data.flat(e.data.region(ims,int(cx),int(cy),int(k),16)))
    return np.stack(out)
def sample(train,rt,a):
    rng=np.random.default_rng(432);X=[];Y=[];F=[];motion=[];lookup={(x['seq'],x['frame']):x for x in train}
    for row in train:
        s,f=row['seq'],row['frame'];im=r.clip(s,f);Z,old=r.dense(rt,s,f);t,neg=r.targets(a,row);ids=np.flatnonzero(t[:,0]);n0=len(ids);sel=list(ids)
        for k in (16,32,64):
            n=np.flatnonzero(neg&(a[:,2]==k));hard=n[np.argsort(-old[n,0])[:60]];rand=rng.choice(n,min(60,len(n)),replace=False);sel.extend(np.unique(np.r_[hard,rand]))
        sel=np.asarray(sel);xx=patch_array(im,a[sel]);tt=np.c_[t[sel],np.zeros((len(sel),2),np.float32)];mm=np.zeros(len(sel),bool)
        for i,j in enumerate(sel[:n0]):
            # Motion target from visual identity label if adjacent history exists.
            b=tt[i];cx,cy,k=a[j];mx=cx+b[1]*k;my=cy+b[2]*k
            tr=next((o for o in row.get('tracks',[]) if abs(o[2]+o[4]/2-mx)<1 and abs(o[3]+o[5]/2-my)<1),None)
            if tr:
                p=next((o for o in lookup.get((s,f-10),{}).get('tracks',[]) if o[0]==tr[0]),None)
                if p:tt[i,5:]=[(p[2]+p[4]/2-mx)/k,(p[3]+p[5]/2-my)/k];mm[i]=True
        X.append(xx);Y.append(tt);F.extend([s]*len(sel));motion.extend(mm)
        # Horizontal reflection is label-preserving real-image augmentation, not ROM composites.
        if n0:
            xp=xx[:n0].reshape(-1,9,16,16)[:,:,:,::-1].copy().reshape(n0,-1);yp=tt[:n0].copy();yp[:,1]*=-1;yp[:,5]*=-1;X.append(xp);Y.append(yp);F.extend([s]*n0);motion.extend(mm[:n0])
    return np.concatenate(X),np.concatenate(Y),np.array(F),np.array(motion)
def model(X,Y,F,M,mode):
    start=time.perf_counter();rng=np.random.default_rng(452);p=Y[:,0]>0;d=np.zeros(len(X),np.float32)
    for s in np.unique(F):
        for pp in (True,False):
            mask=(F==s)&(p==pp);d[mask]=1/max(1,mask.sum())
    d/=d.sum()
    if mode=='current':x=X[:,-768:];dim=128
    else:x=X;dim=192
    mu=d@x;xc=x-mu;cov=xc.T@(d[:,None]*xc);eig,v=eigh(cov,subset_by_index=[len(mu)-dim,len(mu)-1]);A=(v[:,::-1]/np.sqrt(eig[::-1]+.01)).astype(np.float32);bias=-mu@A;Z=x@A+bias
    # Actual positive centres plus stratified hard negatives. Set bandwidth from
    # measured within-class distances, not dimension count alone.
    ip=np.flatnonzero(p);ineg=[]
    for s in np.unique(F):
        n=np.flatnonzero((F==s)&~p);ineg.extend(rng.choice(n,min(256,len(n)),replace=False))
    ids=np.r_[rng.choice(ip,min(1024,len(ip)),replace=False),ineg];Q=Z[ids];temp=float(dim*.30);B=2*Q/temp;b=-(Q*Q).sum(1)/temp
    H=r.hidden(Z,B,b,temp);H=np.c_[H,np.ones(len(H),np.float32)];n=H.shape[1];W=np.zeros((n,7),np.float32)
    for cols,mask,lam in [([0],np.ones(len(X),bool),.0008),([1,2,3,4],p,.0005),([5,6],p&M,.002)]:
        if not mask.any():continue
        h=H[mask];w=d[mask];w=w/w.sum();G=h.T@(w[:,None]*h);G.flat[::n+1]+=lam;W[:,cols]=solve(G,h.T@(w[:,None]*Y[mask][:,cols]),assume_a='pos')
    if mode=='current':A=np.vstack([np.zeros((1536,dim),np.float32),A])
    return (A,bias,B.T,b,W[:-1],W[-1]),temp,dict(mode=mode,dim=dim,centres=len(ids),samples=len(X),positive=int(p.sum()),motion=int(M.sum()),seconds=time.perf_counter()-start)
def export(params,temp,mode):
    sys.path.insert(0,'/mnt/data/dq9_capacity');import build,merge
    build.P=16;build.SCALES=(16,32,64);build.K=96
    path=P/f'{mode}_detector.onnx';build.export_detector(params,path,temp);merge.DETECT=path;merge.HERE=P;merge.export();f=P/f'{mode}_fused.onnx';(P/'fused_cached_teacher.onnx').replace(f);return f
def main():
    cv2.setNumThreads(1);a=r.trace();rt=Runtime(P/'dense_trace.onnx',2);train,cal,groups=rows();r.dump('rebuild_labels.json',dict(train=train,cal=cal,groups=groups));X,Y,F,M=sample(train,rt,a['anchors']);rt.close();print('DATA',X.shape,'positive',int(Y[:,0].sum()),'motion',int(M.sum()),'seq',[(int(s),int(((F==s)&(Y[:,0]>0)).sum())) for s in np.unique(F)],flush=True);banks=e.banks();res={}
    old=r.eval_model(e.BASE,banks,groups,e.GATE);oldp=r.filt(old,e.GATE);res['old']=e.metrics(groups,oldp)
    for mode in ('current','temporal'):
        params,temp,info=model(X,Y,F,M,mode);p=export(params,temp,mode);print('BUILT',info,flush=True);raw=r.eval_model(p,banks,{'cal':cal,**groups},e.GATE);curve=[]
        for th in np.arange(.15,1.05,.025):
            gate=(float(th),e.GATE[1]);m=e.ev.metric(cal,r.filt(raw,gate));curve.append(dict(gate=gate,**m))
        best=max(curve,key=lambda x:(x['f1'],x['tp'],-x['fp']));gate=best['gate'];out=r.filt(raw,gate);res[mode]=dict(build=info,calibration=best,groups=e.metrics(groups,out),fixed=e.metrics(groups,r.filt(raw,e.GATE)),curve=curve);r.dump(f'{mode}_predictions.json',[dict(seq=s,frame=f,detections=v) for (s,f),v in out.items()]);r.dump(f'{mode}_raw.json',[dict(seq=s,frame=f,detections=v) for (s,f),v in raw.items()]);r.dump('rebuild_metrics.json',res);print('RESULT',mode,best,[(k,x['roi']['tp'],x['roi']['fp'],x['both']['tp']) for k,x in res[mode]['groups'].items()],flush=True)
if __name__=='__main__':main()
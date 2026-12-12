"""Direct ROI head/basis repair, real screenshots only, no gradients or RAM.
Uses original projection, exact dense activations, extra actual foreground and
hard-negative centres; fit objectness and complete-body box jointly but separate heads.
"""
import sys,os,pathlib,json,time,hashlib
os.environ['OPENBLAS_NUM_THREADS']='3';os.environ['OMP_NUM_THREADS']='3'
sys.path.insert(0,'/mnt/data/dq9_size_debug')
import evaluate_sizes as e
from size_probe import Graph,load_detector,fields,Runtime,np,cv2
from scipy.linalg import solve
P=pathlib.Path(__file__).resolve().parent
def dump(n,o): (P/n).write_text(json.dumps(o,ensure_ascii=False,indent=2),encoding='utf-8')
def read(s,f):
    if s==195000:
        return cv2.imread(f'/tmp/dq9-195000-150s/frame-{max(s+1,f):06}.ppm')[192:,:,::-1].copy()
    return e.image2(s,f)
def clip(s,f):return np.stack([read(s,f-i) for i in (20,10,0)])
def graph():
    g=Graph('dense_trace');load_detector(g);return g
def trace():
    g=graph();g.nodes=g.nodes[:37];g.save(P/'dense_trace.onnx',[('frames',[1,9,192,256])],[('v2',[1,96,49,65]),('v18',[1,96,25,33]),('v34',[1,96,13,17]),('v49',[4231,7])]);return g.ini
def dense(rt,s,f):
    y=rt.run({'frames':e.rf.tensor(clip(s,f))},['v2','v18','v34','v49']);return np.concatenate([y[k][0].transpose(1,2,0).reshape(-1,96) for k in ('v2','v18','v34')]),y['v49']
def boxes(a,y):
    k=a[:,2];cx=a[:,0]+k*y[:,1];cy=a[:,1]+k*y[:,2];w=k*np.clip(y[:,3],.15,1.4);h=k*np.clip(y[:,4],.15,1.4);x=np.clip(cx-w/2,0,256);X=np.clip(cx+w/2,0,256);v=np.clip(cy-h/2,0,192);V=np.clip(cy+h/2,0,192);return np.c_[x,v,X-x,V-v]
def overlaps(b,o):
    o=np.asarray(o);i=np.maximum(0,np.minimum(b[:,:2]+b[:,2:],o[:2]+o[2:])-np.maximum(b[:,:2],o[:2])).prod(1);return i/np.maximum(1e-6,b[:,2:].prod(1)+o[2:].prod()-i)
def targets(a,r):
    k=a[:,2];cx=a[:,0];cy=a[:,1];L=np.c_[cx-k/2,cy-k/2,k,k];n=len(a);Y=np.zeros((n,5),np.float32);best=np.zeros(n);amb=np.zeros(n,bool)
    for o in r['objects']:
        x,y,w,h=o[1:];mx=x+w/2;my=y+h/2
        cov=np.maximum(0,np.minimum(L[:,:2]+L[:,2:],np.array([x+w,y+h]))-np.maximum(L[:,:2],np.array([x,y]))).prod(1)/max(1,w*h)
        pos=(cov>=.73)&(np.maximum(w,h)/k>=.36)&(np.maximum(w,h)/k<=1.15)&(abs(mx-cx)<=k*.25)&(abs(my-cy)<=k*.25)
        # Entire visible body, not a tiny part. Ambiguous intermediate anchors ignored.
        amb|=(cov>.05)&(cov>=.30)&(np.maximum(w,h)/k<=1.6)
        sel=pos&(cov>best);best[sel]=cov[sel];Y[sel]=np.c_[np.ones(n),(mx-cx)/k,(my-cy)/k,w/k,h/k][sel]
    for x,y,w,h in r['ignore']:
        amb|=(np.maximum(0,np.minimum(L[:,:2]+L[:,2:],np.array([x+w,y+h]))-np.maximum(L[:,:2],np.array([x,y]))).prod(1)>0)
    return Y,((Y[:,0]==0)&~amb)
def make_rows():
    g,_=e.getlabels();train=[r for r in g if r['seq']==78000 and r['frame']<79800]
    # Original 160000 early labelled segment (same source as old detector).
    extra=json.loads(pathlib.Path('/mnt/data/dq9_capacity/step1_labels.json').read_text());train += [r for r in extra if r['frame']<160340]
    # Night scythe trajectory, prior to target frame. Negative party/crop frames
    # nearby are deliberate repair data, not independent validation.
    train += [r for r in g if r['seq']==195000 and (195960<=r['frame']<=196620 or r['frame'] in (196860,196920,196980,197040,197220,197280,197340,197400,197460))]
    train += [dict(seq=195000,frame=f,objects=[],ignore=[]) for f in (197370,)]
    target=[dict(seq=195000,frame=197070,objects=[[142,99,108,52,48]],ignore=[]),dict(seq=195000,frame=197350,objects=[],ignore=[])]
    near=[r for r in g if r['seq']==195000 and r['frame'] in (196740,197100,197160,197520,197580,197640,197700,197760,197820,197880,197940,198000,198060,198120,198180,198240,198300,198360,198420,198480,198540,198600)]
    fresh=json.loads(pathlib.Path('/mnt/data/dq9_weight_diagnosis/fresh_labels.json').read_text())
    groups={'user_frames':target,'near195000':near,'98800':[r for r in g if r['seq']==98800],'160000_later':[r for r in fresh if r['seq']==160000],'190000_other':[r for r in fresh if r['seq']==190000]}
    # For threshold selection only use 78000 development set and nearby night data,
    # never the user frames or other groups. No threshold sweep on test for selection.
    cal=[r for r in train if r['seq']==195000 or r['seq']==78000]
    return train,cal,groups
def hidden(Z,B,b,temp):return np.exp(np.minimum(Z@B.T+b-(Z*Z).sum(1)[:,None]/temp,0))
def diagnostics(a,rt,groups):
    res=[]
    for r in groups['user_frames']:
        s,f=r['seq'],r['frame'];Z,Y=dense(rt,s,f);box=boxes(a,Y);rank=np.argsort(-Y[:,0]);pos,neg=targets(a,r);rec={'frame':f,'max_score':float(Y[:,0].max()),'top96_by_scale':{str(k):int((a[rank[:96],2]==k).sum()) for k in (16,32,64)},'anchor_positive_count':int(pos[:,0].sum())}
        if r['objects']:
            ov=overlaps(box,r['objects'][0][1:]);ids=np.where(ov>=.3)[0];ps=np.flatnonzero(pos[:,0]);idx=ids[np.argmax(Y[ids,0])] if len(ids) else int(np.argmax(ov));j=ps[np.argmax(Y[ps,0])] if len(ps) else idx
            rec.update(best_overlap=float(ov.max()),best_usable_regressed=dict(anchor=a[idx].tolist(),score=float(Y[idx,0]),rank=int(np.where(rank==idx)[0][0]+1),iou=float(ov[idx]),box=box[idx].tolist()),best_centered_anchor=dict(anchor=a[j].tolist(),score=float(Y[j,0]),rank=int(np.where(rank==j)[0][0]+1),iou=float(ov[j]),box=box[j].tolist()))
        res.append(rec)
    dump('dense_debug.json',res);print('DENSE DEBUG',res,flush=True)
def fit(a,rt,train):
    rng=np.random.default_rng(882);A=a['A'].reshape(96,-1);B=a['B'].reshape(1024,96);b=a['b'];W=a['W'].reshape(7,1024).T;bias=a['bias'];anchors=a['anchors'];temp=float(a['c7']);X=[];T=[];F=[];C=[]
    for r in train:
        s,f=r['seq'],r['frame'];Z,Y=dense(rt,s,f);t,neg=targets(anchors,r);pos=np.flatnonzero(t[:,0]);sel=list(pos)
        for k in (16,32,64):
            nn=np.flatnonzero(neg&(anchors[:,2]==k));hard=nn[np.argsort(-Y[nn,0])[:55]];rand=rng.choice(nn,min(65,len(nn)),replace=False);sel.extend(np.unique(np.r_[hard,rand]))
        sel=np.array(sel);X.append(Z[sel]);T.append(t[sel]);F.extend([s]*len(sel));C.extend([f]*len(sel))
    X=np.concatenate(X);T=np.concatenate(T);F=np.array(F);C=np.array(C);p=T[:,0]>0;print('fit samples',len(X),int(p.sum()),'night',int((p&(F==195000)).sum()),flush=True)
    # Add prototypes from actual night objects and difficult negatives, not synthetic pixels.
    old=hidden(X,B,b,temp);night=F==195000
    ip=np.flatnonzero(p&night);ineg=np.flatnonzero(~p&night);inold=np.flatnonzero(p&~night)
    inds=np.r_[rng.choice(ip,min(256,len(ip)),replace=False),rng.choice(ineg,min(256,len(ineg)),replace=False),rng.choice(inold,min(128,len(inold)),replace=False)]
    Q=X[inds];BB=np.concatenate([B,2*Q/temp]);bb=np.r_[b,-(Q*Q).sum(1)/temp];H=hidden(X,BB,bb,temp);H=np.c_[H,np.ones(len(H),np.float32)]
    # Class and sequence balance. Ridge residual around original weights; no gradient.
    w=np.zeros(len(X),np.float32)
    for ispos in (False,True):
        for s in np.unique(F):
            mask=(p==ispos)&(F==s);w[mask]=.5/3/max(1,mask.sum())
    n=H.shape[1];prior=np.vstack([W,np.zeros((len(Q),7),np.float32),bias]);WW=prior.copy()
    for cols,mask,lam in [([0],np.ones(len(X),bool),.0004),([1,2,3,4],p,.0004)]:
        h=H[mask];d=w[mask];d=d/d.sum();target=T[mask][:,cols];pr=prior[:,cols];G=h.T@(d[:,None]*h);G.flat[::n+1]+=lam;WW[:,cols]=pr+solve(G,h.T@(d[:,None]*(target-h@pr)),assume_a='pos')
    # The previous motion head is frozen, including zero coefficients for new units.
    changes={'A':a['A'],'a':a['a'],'B':BB[:,:,None,None],'b':bb,'W':WW[:-1].T[:,:,None,None],'bias':WW[-1]}
    for k in changes:changes[k]=changes[k].astype(np.float32)
    dump('weight_changes.json',dict(n=len(X),positives=int(p.sum()),night_positives=int((p&night).sum()),new_centers=len(Q),old_bias=bias.tolist(),new_bias=WW[-1].tolist(),delta_norm=np.linalg.norm(WW[:1024]-prior[:1024],axis=0).tolist(),new_norm=np.linalg.norm(WW[1024:-1],axis=0).tolist(),training_frames=sorted(set(C.tolist())),gradient_updates=0))
    return changes
def export(changes):
    # Rebuild graph with the same original nodes and altered tensor shapes.
    sys.path.insert(0,'/mnt/data/dq9_capacity');import build
    build.P=16;build.SCALES=(16,32,64);build.K=96
    a=changes;params=(a['A'].reshape(96,-1).T,a['a'],a['B'].reshape(-1,96).T,a['b'],a['W'].reshape(7,-1).T,a['bias']);build.export_detector(params,P/'detector.onnx',42.2400016784668)
    # Fused graph retains dynamic teacher inputs and original encoder unchanged.
    import merge
    merge.DETECT=P/'detector.onnx';merge.HERE=P;merge.export();return P/'fused_cached_teacher.onnx'
def eval_model(path,banks,groups,gate,full=False):
    rt=Runtime(path,2);pred={}
    for name,rr in groups.items():
        for r in rr:
            s,f=r['seq'],r['frame'];name2=e.map2(s,f);v,z=banks[name2]
            y=rt.run(dict(frames=e.rf.tensor(clip(s,f)),threshold=np.array([-100],np.float32),**e.rf.st0(),teacher_embedding=z,teacher_valid=v,candidate_ids=np.array(e.IDS[name2],np.int64)),e.rf.FULL)
            ds=e.rf.convert(y);pred[(s,f)]=ds
    rt.close();return pred
def filt(pred,gate):return {k:e.physical_policy([d for d in v if e.rf.passgate(d,gate)]) for k,v in pred.items()}
def main():
    cv2.setNumThreads(1);a=trace();rt=Runtime(P/'dense_trace.onnx',2);train,cal,groups=make_rows();dump('labels.json',{'train':train,'groups':groups});diagnostics(a['anchors'],rt,groups);ch=fit(a,rt,train);rt.close();new=export(ch);print('EXPORTED',new,flush=True);banks=e.banks();allg={**groups,'cal':cal};oldp=eval_model(e.BASE,banks,allg,e.GATE);newp=eval_model(new,banks,allg,e.GATE)
    # Fix similarity threshold, use only development data to select score threshold.
    curve=[]
    for th in np.arange(.35,1.05,.05):
        g=(float(th),e.GATE[1]);p=filt(newp,g);m=e.ev.metric(cal,p);curve.append(dict(gate=g,**m))
    best=max(curve,key=lambda r:(r['f1'],r['tp'],-r['fp']));gate=best['gate'];print('CALIBRATION',best,flush=True)
    op=filt(oldp,e.GATE);npred=filt(newp,gate);res={'old':e.metrics(groups,op),'new_fixed_gate':e.metrics(groups,filt(newp,e.GATE)),'new':e.metrics(groups,npred),'calibration':best,'curve':curve};dump('metrics.json',res)
    e.save_pred=lambda n,p:dump(n,[dict(seq=s,frame=f,detections=v) for (s,f),v in p.items()]);e.save_pred('old_predictions.json',op);e.save_pred('new_predictions.json',npred);print('RESULT',[(k,[(n,x['roi']['tp'],x['roi']['fp'],x['both']['tp']) for n,x in v.items()]) for k,v in res.items() if k in ('old','new','new_fixed_gate')],flush=True)
if __name__=='__main__':main()
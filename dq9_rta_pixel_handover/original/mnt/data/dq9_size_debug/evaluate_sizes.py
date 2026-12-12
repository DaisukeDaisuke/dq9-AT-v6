"""Compare original weights, direct last-head correction and geometric policy.
Same v9 pixels, same teacher banks. Only 78000 grid is used for head correction.
The envelope is an approximation, not a proven lower bound on visible fragments.
"""
from size_probe import *
import hashlib
ENV=json.loads((P/'size_envelopes.json').read_text());CUT=.85;SLACK=1.5
GATE=(.7173647905389468,.11544733494520187)
BASE=S/'fused_cached_teacher.onnx'

def image2(s,f):
    if s in (160000,190000):
        im=cv2.imread(f'/tmp/dq9diagnose/{s}/frame-{max(s+1,f):06}.ppm');assert im is not None
        return im[192:,:,::-1].copy()
    return image(s,f)
def clips(s,f):return np.stack([image2(s,f-i) for i in (20,10,0)])
def map2(s,f):return 'elafita' if s==190000 else 'wollo' if s==160000 else rf.mapname(s,f)
def area(b):return max(0,b[2])*max(0,b[3])
def inter(a,b):return max(0,min(a[0]+a[2],b[0]+b[2])-max(a[0],b[0]))*max(0,min(a[1]+a[3],b[1]+b[3])-max(a[1],b[1]))
def iou(a,b):return inter(a,b)/max(1e-6,area(a)+area(b)-inter(a,b))
def height_limit(sid,b,mult=CUT):
    x,y,w,h=b
    if min(x,y,256-x-w,192-y-h)<2:return 0. # screen clipping: unknown full extent
    m=ENV['models'].get(str(sid))
    if m is None:return 0.
    return max(0.,mult*float(np.interp(y+h/2,ENV['rows'],m['projected_min_h']))-SLACK)

def contained(ds):
    # Preserve the stronger, larger body hypothesis, not a union of fragments.
    # Only suppress with strong containment + large area ratio; overlap alone is insufficient.
    return [a for a in ds if not any(b is not a and area(a['box'])<.5*area(b['box']) and inter(a['box'],b['box'])>=.9*area(a['box']) and b['score']>=a['score'] for b in ds)]
def sizegate(ds,mult=CUT):return [a for a in ds if a['box'][3]>=height_limit(a['species'],a['box'],mult)]

def hidden(a,ims,anchor):
    cx,cy,k=map(int,anchor);factor=k//16;x0=cx-k//2;y0=cy-k//2
    patch=np.zeros((3,k,k,3),np.float32);xa=max(0,x0);xb=min(256,x0+k);ya=max(0,y0);yb=min(192,y0+k)
    patch[:,ya-y0:yb-y0,xa-x0:xb-x0]=ims[:,ya:yb,xa:xb]/255.
    X=patch.reshape(3,16,factor,16,factor,3).mean((2,4)).transpose(0,3,1,2).reshape(-1)
    z=a['A'].reshape(96,-1)@X+a['a'];r=np.exp(np.minimum(a['B'].reshape(-1,96)@z+a['b']-np.sum(z*z)/42.2400016784668,0))
    return r

def patch_weights(dev):
    g=Graph('weights');load_detector(g);a=g.ini;w=a['W'].copy();b=a['bias'].copy()
    rt=Runtime(P/'trace.onnx',2);X=[];target=[];truth=[];records=[]
    for row in dev:
        s,f=row['seq'],row['frame'];ims=clips(s,f)
        y=rt.run(dict(frames=rf.tensor(ims),threshold=np.array([.55],np.float32),**ev.state()),['boxes','scores','valid','v54','v55'])
        for j in np.flatnonzero(y['scores']>=.55):
            z=y['boxes'][j];box=[float(z[0]),float(z[1]),float(z[2]-z[0]),float(z[3]-z[1])]
            if any(inter(box,i)>0 for i in row['ignore']):continue
            overlap=max((iou(box,o[1:]) for o in row['objects']),default=0.)
            if .1<=overlap<.5:continue
            pos=overlap>=.5;h=hidden(a,ims,y['v55'][j]);score=float(y['scores'][j]);assert abs(h@w[0,:,0,0]+b[0]-score)<.002
            X.append(h);target.append(0 if pos else min(0,.45-score));truth.append(pos);records.append([f,int(j),score,overlap])
    rt.close();X=np.asarray(X,np.float64);Y=np.asarray(target);truth=np.asarray(truth);n=len(X);D=np.where(truth,.5/max(1,truth.sum()),.5/max(1,(~truth).sum()));
    # Regularized residual fit around old weights; keep all other heads frozen.
    H=np.c_[X,np.ones(n)];G=H.T@(D[:,None]*H);lam=.01;G.flat[::len(G)+1]+=lam
    delta=np.linalg.solve(G,H.T@(D*Y));ww=w.copy();bb=b.copy();ww[0,:,0,0]+=delta[:-1].astype(np.float32);bb[0]+=np.float32(delta[-1]);
    model=BASE.read_bytes();assert model.count(w.tobytes())==1 and model.count(b.tobytes())==1
    out=model.replace(w.tobytes(),ww.tobytes()).replace(b.tobytes(),bb.tobytes());(P/'corrected_head.onnx').write_bytes(out)
    # An independently inspectable record of all 1024 score-head coefficients.
    dump('head_delta.json',dict(l2=float(np.linalg.norm(delta)),lambda_=lam,positive=int(truth.sum()),negative=int((~truth).sum()),old_bias=float(b[0]),new_bias=float(bb[0]),old_weights=w[0,:,0,0].tolist(),new_weights=ww[0,:,0,0].tolist(),positive_score_delta=float(np.mean((H@delta)[truth])),negative_score_delta=float(np.mean((H@delta)[~truth])),frames=sorted(set(r[0] for r in records)),records=records,sha256=hashlib.sha256(out).hexdigest()))
    print('head patch',n,truth.sum(),(~truth).sum(),'mean deltas',np.mean((H@delta)[truth]),np.mean((H@delta)[~truth]),flush=True)

def banks():
    enc=Runtime('/mnt/data/dq9_dynamic_teacher/encoder.onnx',2);res={}
    for name in IDS:
        p=S/f'bank-{name}.npz'
        if p.exists():
            a=np.load(p);v=a['valid'];x=np.zeros((*v.shape,9,24,24),np.float32);x[v]=a['x'].astype(np.float32)/255;assert np.array_equal(a['ids'],IDS[name])
        else:
            _,_,rows=data.labels();bgs=data.training_backgrounds(rows,np.random.default_rng(482),128);x,v=bank(IDS[name],bgs,482)
        res[name]=(v,teach(enc,x,v))
    enc.close();return res

def replay(path,banks,spans,policy):
    rt=Runtime(path,2);pred={};counts={}
    for s,start,end in spans:
        st=rf.st0();t0=time.perf_counter()
        for f in range(start,end+1,10):
            name=map2(s,f);v,z=banks[name]
            x=dict(frames=rf.tensor(clips(s,f)),threshold=np.array([-100],np.float32),**st,teacher_embedding=z,teacher_valid=v,candidate_ids=np.asarray(IDS[name],np.int64))
            y=rt.run(x,rf.FULL);ds=[d for d in rf.convert(y) if rf.passgate(d,GATE)]
            for d in ds:d['candidate_scores']=y['candidate_scores'][d['i']].tolist();d['size_cutoff']=height_limit(d['species'],d['box'])
            ds=policy(ds);st=rf.advance(st,y,ds);pred[(s,f)]=ds
        counts[str(s)]=sum(len(v) for (q,f),v in pred.items() if q==s);print(path.name,policy.__name__,s,'n',counts[str(s)],'seconds',round(time.perf_counter()-t0,2),flush=True)
    rt.close();return pred,counts

def save_pred(name,pred):dump(name,[dict(seq=s,frame=f,detections=v) for (s,f),v in pred.items()])
def identity(ds):return ds
def physical_policy(ds):return contained(sizegate(ds))
def metrics(groups,pred):return {k:{'roi':ev.metric(rr,pred),'both':ev.metric(rr,pred,species=True)} for k,rr in groups.items()}

def main():
    cv2.setNumThreads(1);g,t=getlabels();dev=[r for r in g if r['seq']==78000];patch_weights(dev)
    fresh=json.loads(pathlib.Path('/mnt/data/dq9_weight_diagnosis/fresh_labels.json').read_text());groups={'dev78000':dev,'98800':[r for r in g if r['seq']==98800],'195000':[r for r in g if r['seq']==195000],'new160000':[r for r in fresh if r['seq']==160000],'new190000':[r for r in fresh if r['seq']==190000]}
    spans=[(s,s+30,s+n) for s,n in COUNTS.items()]+[(160000,160600,161280),(190000,191600,193220)]
    # Predefined geometry margin, not selected on evaluation frames.
    dump('configuration.json',dict(size_multiplier=CUT,slack_px=SLACK,threshold=GATE,spans=spans,fit='78000 only',camera='ordinary field preset 0, flat ground approximate',clipped='fail open'))
    B=banks();base,counts=replay(BASE,B,spans,identity);save_pred('base_predictions.json',base)
    old={(r['seq'],r['frame']):r['detections'] for r in json.loads((S/'fused_predictions.json').read_text())};same=0
    for k,ds in old.items():
        now=base[k]
        if len(ds)==len(now) and all(abs(a['score']-b['score'])<1e-4 and a['species']==b['species'] for a,b in zip(ds,now)):same+=1
    print('baseline parity',same,len(old),flush=True)
    res={'base_parity':{'matching_frames':same,'total':len(old)},'baseline':metrics(groups,base),'baseline_counts':counts}
    for name,fn in [('size_only',sizegate),('containment_only',contained),('size_containment',physical_policy)]:
        p={k:fn(v) for k,v in base.items()};res[name]=metrics(groups,p);res[name+'_counts']={str(s):sum(len(v) for (q,f),v in p.items() if q==s) for s,_,_ in spans}
    for name,path,fn in [('head_only',P/'corrected_head.onnx',identity),('geometry_replay',BASE,physical_policy),('combined_replay',P/'corrected_head.onnx',physical_policy)]:
        dump('metrics.json',res);p,c=replay(path,B,spans,fn);save_pred(name+'_predictions.json',p);res[name]=metrics(groups,p);res[name+'_counts']=c
        res[name+'_tracking']={str(s):ev.track_eval([r for r in t if r['seq']==s],p) for s in (78000,98800)}
        dump('metrics.json',res)
    # Oracle geometry check: never use oracle size to suppress a detection.
    res['label_size_coverage']={k:{'n':sum(len(r['objects']) for r in rr),'below':[[r['frame'],o[0],o[4],height_limit(o[0],o[1:])] for r in rr for o in r['objects'] if o[4]<height_limit(o[0],o[1:])]} for k,rr in groups.items()}
    dump('metrics.json',res)
    for k,v in res.items():
        if isinstance(v,dict) and '98800' in v and isinstance(v['98800'],dict) and 'roi' in v['98800']:print(k,[(q,a['roi']['tp'],a['roi']['fp'],a['both']['tp']) for q,a in v.items()],flush=True)

if __name__=='__main__':main()
"""Real screenshot-only, dense grid supervision. No synthetic ROI positives.
Two capacities share labels, native pixel grid and decision graph. Analytic
whitening + RBF centres + ridge solves, no backprop. Evaluation uses actual ORT.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','3');os.environ.setdefault('OMP_NUM_THREADS','3')
import json,time,pathlib,sys
import cv2,numpy as np
from scipy.linalg import eigh
import data,build,evaluate as ev
from data import region,flat,area_inter,iou
from build import solve
from ort_native import Runtime
OUT=pathlib.Path(__file__).parent;ROOT=pathlib.Path('/tmp/dq9capclips')
P=16;SCALES=(16,32,64);K=96
data.ROOT=ROOT;data.EXTRA=ROOT
build.P=P;build.SCALES=SCALES
# Same native lattice at each scale for both variants; export_detector's stride
# is derived from P rather than a learned parameter.
def extra_rows():
    # Visual labels on step-1 captures. Rectangles around visible bodies; edge
    # fragments in ignore. Track identifiers are local to the sequence.
    tracks={
      'slime':(1,{40:[83,174,21,18],50:[55,165,22,20],60:[30,157,21,19],70:[7,149,19,20]}),
      'momon':(56,{90:[235,73,21,34],100:[211,68,19,31],110:[186,65,19,29],120:[163,56,18,30],130:[137,54,20,30],140:[117,49,19,29],150:[99,51,18,28],160:[76,57,17,29],170:[52,61,18,28],180:[27,61,21,29],190:[1,67,20,28]}),
      'zuc':(57,{240:[231,26,25,47],250:[211,25,24,47],260:[188,30,25,41],270:[167,27,27,44],280:[146,25,28,43],290:[130,30,25,47],300:[116,35,19,44],310:[93,36,24,46],320:[73,42,25,47],330:[52,49,25,46],340:[32,50,25,49],350:[11,56,23,53]}),
      'mud':(63,{350:[232,55,22,32],360:[215,61,24,31],370:[196,61,24,33],380:[173,60,24,31],390:[151,61,24,33],400:[129,58,22,34],410:[106,59,23,34],420:[87,63,23,34],430:[65,68,25,34],440:[46,75,25,36],450:[26,82,26,36],460:[3,92,27,37]}),
    }
    res=[]
    for off in range(30,551,10):
        objs=[];tr=[];ign=[]
        for k,(sid,rs) in tracks.items():
            if off in rs:objs.append([sid,*rs[off]]);tr.append([k,sid,*rs[off]])
        if off==30:ign.append([110,178,27,14])
        if off==360:ign.append([0,70,10,40])
        if off==340:ign.append([246,55,10,38])
        if off==470:ign.append([0,105,8,36])
        if off==550:ign.append([205,0,31,15])
        res.append(dict(seq=160000,frame=160000+off,objects=objs,tracks=tr,ignore=ign,mode='visual_step1'))
    return res

def getrows():
    grid,detail,rows=data.labels()
    fresh=json.loads((OUT/'new_labels.json').read_text())
    extra=extra_rows();(OUT/'step1_labels.json').write_text(json.dumps(extra,indent=2))
    # 160000 is deliberately moved from previous test to development.
    train=[r for r in rows.values() if r['seq']==78000 and r['frame']<79800]+extra
    # Reviewed negative scenes: only sampled timestamps, never all pixels in
    # unlabelled gameplay assumed negative.
    for s in [130000,135000,145000,165000,175000,180000]:
        for f in range(s+60,s+600,60):train.append(dict(seq=s,frame=f,objects=[],tracks=[],ignore=[],mode='no_field_monster'))
    # Separate calibration: later 78000 scene + designated contiguous 160000 block.
    cal=[r for r in grid if r['seq']==78000 and r['frame']>=79800]
    # Held out a whole 160000 monster trajectory (mud) as positive calibration.
    cal+= [r for r in extra if 160370<=r['frame']<=160460]
    train=[r for r in train if r['seq']!=160000 or not 160340<=r['frame']<=160480]
    # avoid treating partial initial temporal windows as complete.
    return train,cal,grid,detail,fresh

def sample(train,rng):
    index={(r['seq'],r['frame']):r for r in train};X=[];Y=[];M=[];W=[];counts=[]
    for r in train:
        s,f=r['seq'],r['frame'];ims=data.clip(s,f);n0=len(X)
        for k in SCALES:
            step=k//4;pos=[];neg=[]
            for cy in range(0,193,step):
                for cx in range(0,257,step):
                    a=[cx-k/2,cy-k/2,k,k];opts=[];over=False
                    for o in r['objects']:
                        x,y,w,h=o[1:];cover=area_inter(a,o[1:])/max(1,w*h);over|=cover>.05
                        mx=x+w/2;my=y+h/2
                        if cover>=.70 and .35<=max(w,h)/k<=1.15 and abs(mx-cx)<=k*.25 and abs(my-cy)<=k*.25:opts.append((cover,o,mx,my))
                    if opts:
                        _,o,mx,my=max(opts,key=lambda a:a[0]);x,y,w,h=o[1:];t=[1,(mx-cx)/k,(my-cy)/k,w/k,h/k,0,0];motion=False
                        tr=next((v for v in r.get('tracks',[]) if v[2:]==o[1:]),None)
                        if tr:
                            prev=next((v[2:] for v in index.get((s,f-10),{}).get('tracks',[]) if v[0]==tr[0]),None)
                            if prev:t[5:]=[(prev[0]+prev[2]/2-mx)/k,(prev[1]+prev[3]/2-my)/k];motion=True
                        pos.append((cx,cy,t,motion))
                    elif not over and not any(area_inter(a,b)>0 for b in r['ignore']):neg.append((cx,cy,[0]*7,False))
            n=min(len(neg),140);ids=rng.choice(len(neg),n,replace=False) if n else []
            for cx,cy,t,m in pos+[neg[i] for i in ids]:
                X.append(flat(region(ims,cx,cy,k,P)));Y.append(t);M.append(m);W.append(1.)
                # mirrored real image crops with corresponding geometric target
                if t[0]:
                    a=region(ims,cx,cy,k,P)[:,:,::-1].copy();v=t.copy();v[1]*=-1;v[5]*=-1;X.append(flat(a));Y.append(v);M.append(m);W.append(1.)
        counts.append([s,f,len(X)-n0])
    return np.array(X,np.float32),np.array(Y,np.float32),np.array(W,np.float32),np.array(M),counts

def fit(X,Y,w,motion,dim,centres,rng):
    t=time.perf_counter();mu=X.mean(0);C=X-mu;cov=C.T@C/len(C);e,V=eigh(cov,subset_by_index=[len(mu)-dim,len(mu)-1]);A=(V[:,::-1]/np.sqrt(e[::-1]+.003)).astype(np.float32);a=-mu@A;Z=X@A+a;del C,cov
    pos=Y[:,0]>0;ids=np.r_[rng.choice(np.flatnonzero(pos),min(centres//2,pos.sum()),replace=False),rng.choice(np.flatnonzero(~pos),min(centres//2,(~pos).sum()),replace=False)]
    Q=Z[ids];temp=float(dim*.44);B=(2*Q.T/temp).astype(np.float32);b=(-np.sum(Q*Q,axis=1)/temp).astype(np.float32);H=np.exp(np.minimum(Z@B+b-(Z*Z).sum(1)[:,None]/temp,0));weights=w.copy();weights[pos]*=weights[~pos].sum()/weights[pos].sum();W0,c0=solve(H,Y[:,:1],weights,.00015);W1,c1=solve(H[pos],Y[pos,1:5],w[pos],.0003);sel=pos&motion;W2,c2=solve(H[sel],Y[sel,5:7],w[sel],.0004)
    return (A,a,B,b,np.concatenate([W0,W1,W2],1),np.concatenate([c0,c1,c2])),temp,dict(samples=len(X),positive=int(pos.sum()),motion=int(sel.sum()),dim=dim,hidden=len(ids),solve_seconds=time.perf_counter()-t)

def run_model(path,cal,groups,detail):
    rt=Runtime(path,threads=2);cache={};times=[]
    # Scores on calibration only; keep all candidate outputs for threshold sweep.
    for r in cal:
        s,f=r['seq'],r['frame'];cache[(s,f)]=ev.boxes(ev.detect(rt,data.clip(s,f),ev.state(),-100))
    curve=[dict(threshold=float(t),**ev.metric(cal,cache,float(t))) for t in np.arange(.1,1.51,.025)]
    best=max(curve,key=lambda x:(x['f1'],-x['fp'],x['threshold']));th=best['threshold'];print(path.name,'calibration',best,flush=True)
    det={};allrows={}
    for g,rr in groups.items():
        for r in rr:allrows[(r['seq'],r['frame'])]=r
    for r in detail:allrows[(r['seq'],r['frame'])]=r
    # Run continuous 10-frame sampling over held-out sequences for actual IDs.
    for s in sorted({s for s,f in allrows}):
        st=ev.state();a=min(f for ss,f in allrows if ss==s);b=max(f for ss,f in allrows if ss==s)
        for f in range(a,b+1,10):
            ims=data.clip(s,f);t=time.perf_counter();y=ev.detect(rt,ims,st,th);times.append(time.perf_counter()-t);det[(s,f)]=ev.boxes(y)
    result={g:ev.metric(rr,det) for g,rr in groups.items()};result['iou50']={g:ev.metric(rr,det,iouth=.5) for g,rr in groups.items()};result['tracking']=ev.track_eval(detail,det);result['ms_median']=1000*float(np.median(times));result['calibration']=best;result['cal_curve']=curve
    ev.OUT=OUT;ev.review(groups['heldout98800'],det,path.stem+'-review.jpg');rt.close();print(path.name,result['heldout98800'],result['heldout200000'],result['tracking'],result['ms_median'],flush=True);return result,det

def main():
    cv2.setNumThreads(1);rng=np.random.default_rng(1515);train,cal,grid,detail,fresh=getrows();t=time.perf_counter();X,Y,W,M,counts=sample(train,rng);print('real data',X.shape,'pos',Y[:,0].sum(),'motion',M.sum(),'sec',time.perf_counter()-t,flush=True)
    groups={'heldout98800':[r for r in grid if r['seq']==98800],'heldout200000':[r for r in fresh if r['seq']==200000],'town185000':[r for r in grid if r['seq']==185000],'negative125000_140000':[r for r in fresh if r['seq'] in (125000,140000)]}
    # Existing step-2 captures for held-out negative groups; no false claim of step-1.
    data.EXTRA=pathlib.Path('/tmp/dq9newclips')
    # town captures live in prior root: copy only selected file path fallback via image wrapper.
    old=data.image
    def image(s,f):
        if s==185000:
            p=pathlib.Path('/tmp/dq9long')/f'monster-{s}'/'screenshots'/f'{max(2,f-s)}.ppm';im=cv2.imread(str(p));return im[192:,:,::-1].copy()
        return old(s,f)
    data.image=image;ev.image=image
    metrics=dict(train_frames=len(train),calibration_frames=len(cal),positive_labels=sum(len(r['objects']) for r in train),counts=counts,gradient_updates=0,models={})
    for dim,n in [(96,1024),(256,2048)]:
        p,temp,m=fit(X,Y,W,M,dim,n,np.random.default_rng(2026));path=OUT/f'real_{dim}_{n}.onnx';m.update(build.export_detector(p,path,temp));print('built',path,m,flush=True);r,d=run_model(path,cal,groups,[r for r in detail if r['seq']==98800]);metrics['models'][path.stem]=dict(build=m,evaluation=r);(OUT/'capacity_metrics.json').write_text(json.dumps(metrics,indent=2));(OUT/(path.stem+'_predictions.json')).write_text(json.dumps([dict(seq=s,frame=f,detections=v) for (s,f),v in d.items()]))
if __name__=='__main__':main()
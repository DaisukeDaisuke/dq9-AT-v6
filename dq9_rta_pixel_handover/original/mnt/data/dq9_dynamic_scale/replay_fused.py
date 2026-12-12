"""End-to-end V9 replay. Match raw teachers or cached live teacher embeddings.
No candidate truth used in inference. Explicitly evaluate oracle gate only as
software policy on the same detections, not recognition performance.
"""
import sys,json,time,pathlib,os
import cv2,numpy as np
from evaluate_scale import *
OUT=HERE
DETOUT=ev.DETOUT
FULL=DETOUT+['candidate_scores','species_id','best_score']
def st0():return dict(**ev.state(),prev2_boxes=np.zeros((96,4),np.float32),prev2_ids=np.full(96,-1,np.int64))
def mapname(s,f):return 'elafita' if s==195000 else 'ruins' if s==98800 and f>=100440 else 'wollo'
def tensor(a):return a.transpose(0,3,1,2).reshape(1,9,192,256).astype(np.float32)/255
def inp(s,f,st,bank,threshold=-100):
    x,v,z=bank[mapname(s,f)];return dict(frames=tensor(clip(s,f)),threshold=np.array([threshold],np.float32),**st,teacher_embedding=z,teacher_valid=v,candidate_ids=np.asarray(IDS[mapname(s,f)],np.int64))
def convert(y):
    ds=[]
    for i in np.where(y['valid'])[0]:
        x,z,X,Z=map(float,y['boxes'][i]);a=np.sort(y['candidate_scores'][i]);ds.append(dict(box=[x,z,X-x,Z-z],score=float(y['scores'][i]),similarity=float(y['best_score'][i]),margin=float(a[-1]-a[-2]),species=int(y['species_id'][i]),id=int(y['track_ids'][i]),i=int(i)))
    return ds
def passgate(d,gate):return d['score']>=gate[0] and d['similarity']>=gate[1]
def advance(st,y,ds):
    ids=np.full(96,-1,np.int64)
    for d in ds:ids[d['i']]=d['id']
    return dict(prev2_boxes=st['prev_boxes'],prev2_ids=st['prev_ids'],prev_boxes=y['boxes'],prev_ids=ids,next_id=y['next_id_out'])
def scan(rt,banks,gates=None):
    det={};times=[];counts={}
    for seq,n in COUNTS.items():
        st=st0();start=time.perf_counter();nd=0
        for f in range(seq+30,seq+n+1,10):
            t=time.perf_counter();y=rt.run(inp(seq,f,st,banks),FULL);times.append(time.perf_counter()-t);ds=convert(y)
            if gates is not None:ds=[d for d in ds if passgate(d,gates)]
            st=advance(st,y,ds);det[(seq,f)]=ds;nd+=len(ds)
        counts[str(seq)]={'steps':(n-30)//10+1,'outputs':nd,'seconds':time.perf_counter()-start};print('replay',gates,seq,counts[str(seq)],flush=True)
    return det,counts,float(np.median(times)*1000)
def score(rows,det,gate=(-100,-2),species=False,iouth=.3):
    dd={(r['seq'],r['frame']):[d for d in det[(r['seq'],r['frame'])] if passgate(d,gate)] for r in rows};return ev.metric(rows,dd,iouth=iouth,species=species)
def calibrate(rows,det):
    vals=[d for r in rows for d in det[(r['seq'],r['frame'])]];s=np.array([d['score'] for d in vals]);v=np.array([d['similarity'] for d in vals]);th=np.unique(np.r_[np.quantile(s,np.linspace(0,1,25)),.5,.65]);sim=np.unique(np.r_[np.quantile(v,np.linspace(0,1,20)),-2]);base=[];fused=[]
    # Cache pairwise IoU and per-box species to avoid computing for every sweep.
    for a in th:
        for b in sim:
            g=(float(a),float(b));m=score(rows,det,g,species=True);r=dict(gate=list(g),**m);fused.append(r)
            if b==-2:base.append(r)
    rank=lambda x:(x['f1'],x['tp'],-x['fp'],x['gate'][0],x['gate'][1]);return max(base,key=rank),max(fused,key=rank),fused
def summaries(groups,det):
    return {k:{'roi':score(v,det),'roi_iou50':score(v,det,iouth=.5),'both':score(v,det,species=True)} for k,v in groups.items()}
def movie(seq,det,rows,name):
    gt={r['frame']:r for r in rows if r['seq']==seq};out=HERE/name;w=cv2.VideoWriter(str(out),cv2.VideoWriter_fourcc(*'mp4v'),6,(768,212));assert w.isOpened()
    for f in range(seq+30,seq+COUNTS[seq]+1,10):
        im=image(seq,f)[:,:,::-1].copy();left=im.copy();right=im.copy();r=gt.get(f);ds=det[(seq,f)];p=ev.match(r,ds,species=True)[0] if r else {};good=set(p.values())
        if r:
            for o in r['objects']:
                x,y,a,b=map(round,o[1:]);cv2.rectangle(left,(x,y),(x+a,y+b),(0,255,255),1);cv2.putText(left,str(o[0]),(x,max(y-1,8)),0,.3,(0,255,255),1)
        for j,d in enumerate(ds):
            x,y,a,b=map(round,d['box']);c=(0,255,0) if j in good else (0,120,255);cv2.rectangle(right,(x,y),(x+a,y+b),c,1);cv2.putText(right,f"{d['species']} T{d['id']}",(x,max(8,y-2)),0,.28,c,1)
        frame=np.full((212,768,3),235,np.uint8);frame[20:,:256]=im;frame[20:,256:512]=left;frame[20:,512:]=right;cv2.putText(frame,f'{f} | RAW',(5,14),0,.4,(0,0,0),1);cv2.putText(frame,'VISUAL LABEL' if r else 'NOT ANNOTATED',(260,14),0,.4,(0,0,0),1);cv2.putText(frame,f'FUSED {len(ds)}',(516,14),0,.4,(0,0,0),1);w.write(frame)
    w.release()
def main():
    cv2.setNumThreads(1);g,t=getlabels();_,_,rows=data.labels();bg=data.training_backgrounds(rows,np.random.default_rng(482),128);enc=Runtime('/mnt/data/dq9_dynamic_teacher/encoder.onnx',2);banks={}
    for name,ids in IDS.items():
        x,v=bank(ids,bg,482);banks[name]=(x,v,teach(enc,x,v));print('bank',name,int(v.sum()),flush=True)
    enc.close();rt=Runtime(HERE/'fused_cached_teacher.onnx',2);rawrt=Runtime(HERE/'fused_raw_teacher.onnx',2);orig=Runtime('/mnt/data/dq9_capacity/real_96_1024.onnx',2)
    z=inp(98800,99100,st0(),banks);a=rt.run(z,FULL);b=rawrt.run({**{k:v for k,v in z.items() if k!='teacher_embedding'},'teacher_frames':banks['wollo'][0]},FULL);c=orig.run({k:v for k,v in z.items() if k in ['frames','threshold','prev_boxes','prev_ids','next_id']},DETOUT)
    for k in DETOUT:np.testing.assert_array_equal(a[k],c[k])
    np.testing.assert_array_equal(a['species_id'],b['species_id']);np.testing.assert_allclose(a['candidate_scores'],b['candidate_scores'],atol=3e-5);rawrt.close();orig.close();print('raw/cached and original detector parity passed',flush=True)
    raw,counts,ms=scan(rt,banks);dev=[r for r in g if r['seq']==78000];groups={'development78000':dev,'98800':[r for r in g if r['seq']==98800],'195000':[r for r in g if r['seq']==195000]};base,fuse,curve=calibrate(dev,raw);print('calibration',base,fuse,flush=True)
    # Same raw proposals for first ablation; replay selected policies with
    # accepted state fed back, not hindsight selection or visual label gating.
    filt=lambda gate:{k:[d for d in v if passgate(d,gate)] for k,v in raw.items()}
    results={'checks':['original detector exact outputs','raw teacher and cached teacher equivalence'],'loose_scan':counts,'loose_ms':ms,'calibration_detector_only':base,'calibration_fused':fuse,'same_raw':{'detector_only':summaries(groups,filt(base['gate'])),'fused':summaries(groups,filt(fuse['gate']))},'curve':curve}
    (HERE/'fusion_metrics.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    for mode,gate in [('detector_only',base['gate']),('fused',fuse['gate'])]:
        det,counts,ms=scan(rt,banks,gate);res=summaries(groups,det);tr={str(s):ev.track_eval([r for r in t if r['seq']==s],det) for s in [78000,98800]};results[mode]=dict(gate=gate,groups=res,tracking=tr,counts=counts,ms=ms);print(mode,res,tr,flush=True)
        (HERE/'fusion_metrics.json').write_text(json.dumps(results,indent=2),encoding='utf-8');(HERE/(mode+'_predictions.json')).write_text(json.dumps([dict(seq=s,frame=f,detections=v) for (s,f),v in det.items()]),encoding='utf-8')
        if mode=='fused':
            for seq in COUNTS:movie(seq,det,g,f'review-{seq}.mp4')
    rt.close()
if __name__=='__main__':main()
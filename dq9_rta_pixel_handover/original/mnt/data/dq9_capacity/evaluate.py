"""Evaluate actual exported ONNX graphs via installed ONNX Runtime CPU.
Neither the older candidate generator nor its scores are imported.
"""
import json,time,pathlib,collections,sys,os
import numpy as np,cv2
from data import *
from ort_native import Runtime

OUT=pathlib.Path(__file__).parent;K=96
DETOUT=['boxes','scores','valid','track_ids','next_id_out','predicted_previous_center']
def state():return dict(prev_boxes=np.zeros((K,4),np.float32),prev_ids=np.full(K,-1,np.int64),next_id=np.array([0],np.int64))
def detect(rt,ims,st,thr):
    x=ims.transpose(0,3,1,2).reshape(1,9,192,256).astype(np.float32)/255
    y=rt.run(dict(frames=x,threshold=np.array([thr],np.float32),**st),DETOUT);st.update(prev_boxes=y['boxes'],prev_ids=y['track_ids'],next_id=y['next_id_out']);return y
def boxes(y,thr=-1e9):
    out=[]
    for i in np.where(y['valid']&(y['scores']>=thr))[0]:
        x,z,X,Z=map(float,y['boxes'][i]);out.append(dict(box=[x,z,X-x,Z-z],score=float(y['scores'][i]),id=int(y['track_ids'][i])))
    return out
def match(r,det,iouth=.3,species=False):
    rem=set(range(len(r['objects'])));pairs={};fp=[]
    for j,d in enumerate(det):
        opts=[(iou(d['box'],r['objects'][i][1:]),i) for i in rem if not species or r['objects'][i][0]<0 or d.get('species')==r['objects'][i][0]]
        v,i=max(opts,default=(0,None))
        if v>=iouth:rem.remove(i);pairs[i]=j
        elif not any(area_inter(d['box'],b)/max(1,d['box'][2]*d['box'][3])>.5 for b in r['ignore']):fp.append(j)
    return pairs,fp,rem
def metric(rows,det,thr=-1e9,iouth=.3,species=False):
    tp=fp=fn=0;ious=[];err=[]
    for r in rows:
        if species:r=dict(r,objects=[o for o in r['objects'] if o[0]>=0],ignore=r['ignore']+[o[1:] for o in r['objects'] if o[0]<0])
        ds=[d for d in det[(r['seq'],r['frame'])] if d['score']>=thr];p,f,m=match(r,ds,iouth,species);tp+=len(p);fp+=len(f);fn+=len(m)
        for i,j in p.items():
            a=r['objects'][i][1:];b=ds[j]['box'];ious.append(iou(a,b));err.append(float(np.linalg.norm(np.array(a[:2])+np.array(a[2:])/2-np.array(b[:2])-np.array(b[2:])/2)))
    return dict(frames=len(rows),tp=tp,fp=fp,fn=fn,recall=tp/max(1,tp+fn),precision=tp/max(1,tp+fp),f1=2*tp/max(1,2*tp+fp+fn),fp_per_frame=fp/len(rows),iou_mean=float(np.mean(ious)) if ious else None,center_error_px=float(np.mean(err)) if err else None)
def classifier(rt,p):
    x=np.stack(p).transpose(0,1,4,2,3).reshape(-1,9,24,24).astype(np.float32)/255
    return rt.run({'roi_frames':x},['species_scores','species_id'])
def class_report(rt,items,classes):
    if not items:return {}
    y=classifier(rt,[o['clip'] for o in items]);ranks=np.argsort(-y['species_scores'],axis=1);pred=classes[ranks];truth=np.array([o['species'] for o in items]);ok=(pred[:,0]==truth);top5=np.any(pred[:,:5]==truth[:,None],axis=1)
    out=dict(n=len(items),top1=int(ok.sum()),top5=int(top5.sum()),rows=[])
    for i,o in enumerate(items):out['rows'].append(dict(seq=o.get('seq'),frame=o.get('frame'),truth=int(truth[i]),pred=int(pred[i,0]),top5=pred[i,:5].tolist(),temporal=o.get('temporal',False)))
    # Same six Wollo IDs, only a diagnostic, not primary all-class evaluation.
    if all(s in [1,23,32,56,57,63] for s in truth):
        s=np.isin(classes,[1,23,32,56,57,63]);out['wollo_only_top1']=int((classes[s][np.argmax(y['species_scores'][:,s],axis=1)]==truth).sum())
    return out

def oracle(rows,allrows):
    out=[]
    for r in rows:
        seq,f=r['seq'],r['frame']
        for o in r['objects']:
            sid=o[0];b=o[1:]
            if sid<0:continue
            tr=next((v for v in allrows.get((seq,f),{}).get('tracks',[]) if iou(v[2:],b)>.6),None)
            hist=[]
            if tr:
                for t in (f-20,f-10,f):
                    q=next((v[2:] for v in allrows.get((seq,t),{}).get('tracks',[]) if v[0]==tr[0]),None)
                    if q:hist.append(roi(image(seq,t),q))
            temporal=len(hist)==3
            p=np.stack(hist) if temporal else np.repeat(roi(image(seq,f),b)[None],3,axis=0)
            out.append(dict(seq=seq,frame=f,species=sid,clip=p,temporal=temporal))
    return out

def track_eval(detail,det):
    obs={};trans=both=stable=switch=0
    for rr in detail:
        r=dict(rr,objects=[o[1:] for o in rr['objects']]);ds=det[(r['seq'],r['frame'])];p,_,_=match(r,ds)
        for i,o in enumerate(rr['objects']):obs[(r['seq'],r['frame'],o[0])]=ds[p[i]]['id'] if i in p else None
    for (s,f,k),v in obs.items():
        prev=(s,f-10,k)
        if prev in obs:
            trans+=1;u=obs[prev]
            if u is not None and v is not None:both+=1;stable+=int(u==v);switch+=int(u!=v)
    return dict(observations=len(obs),transitions=trans,both_detected=both,same_id=stable,switch=switch,missed_transition=trans-both)

def review(rows,det,name):
    n=len(rows);w=256*2;h=212;cols=2;sheet=np.full((((n+cols-1)//cols)*h,cols*w,3),235,np.uint8)
    for i,r in enumerate(rows):
        seq,f=r['seq'],r['frame'];im=image(seq,f)[:,:,::-1].copy();left=im.copy();right=im.copy();ds=det[(seq,f)];p,fp,fn=match(r,ds);good=set(p.values())
        for o in r['objects']:
            x,y,ww,hh=map(round,o[1:]);cv2.rectangle(left,(x,y),(x+ww,y+hh),(0,255,255),1);cv2.putText(left,str(o[0]),(x,max(y-2,7)),0,.3,(0,255,255),1)
        for j,d in enumerate(ds):
            x,y,ww,hh=map(round,d['box']);c=(0,255,0) if j in good else (0,70,255);cv2.rectangle(right,(x,y),(x+ww,y+hh),c,1);cv2.putText(right,f"{d.get('species','?')}/T{d['id']}",(x,max(8,y-2)),0,.26,c,1)
        x=i%cols*w;y=i//cols*h;sheet[y+20:y+h,x:x+256]=left;sheet[y+20:y+h,x+256:x+w]=right;cv2.putText(sheet,f'{f}: GT {len(r["objects"])} | TP {len(p)} FP {len(fp)}',(x+5,y+14),0,.4,(0,0,0),1)
    cv2.imwrite(str(OUT/name),sheet)

def main():
    cv2.setNumThreads(1);grid,detail,allrows=labels();fresh=json.loads((OUT/'new_labels.json').read_text(encoding='utf-8'));classes=np.array([o['id'] for o in json.loads((OUT/'species_ids.json').read_text(encoding='utf-8'))]);rt=Runtime(OUT/'detect_track.onnx',threads=2);sr=Runtime(OUT/'species.onnx',threads=2)
    # Threshold selected on 78000 only. The strict setting is a second declared point.
    calibration=[r for r in grid if r['seq']==78000];cal={}
    for r in calibration:cal[(r['seq'],r['frame'])]=boxes(detect(rt,clip(r['seq'],r['frame']),state(),-100))
    cut=sorted(set([round(float(x),3) for x in np.arange(.1,2.51,.025)]+[3.]));curve=[dict(threshold=x,**metric(calibration,cal,x)) for x in cut];best=max(curve,key=lambda x:(x['f1'],-x['fp'],x['threshold']));strict=max([x for x in curve if x['threshold']>=best['threshold'] and x['fp_per_frame']<=.1],key=lambda x:(x['recall'],-x['fp'],x['threshold']),default=best)
    if os.environ.get('DQ9_RECALL80')=='1':best=max([x for x in curve if x['recall']>=.8],key=lambda x:(-x['fp'],x['threshold']),default=best)
    th=best['threshold'];print('threshold',best,strict,flush=True)
    # Run both ONNX models at every ten frames, with the detector's state fed back.
    det={};times=[];stimes=[];counts={};logs=[];all_raw={}
    for seq,count in [(78000,3600),(98800,1800),(185000,600)]+[(s,600) for s in (125000,140000,160000,200000)]:
        st=state();hist={};total=0;rawcount=0;t=time.perf_counter()
        for f in range(seq+30,seq+count,10):
            ims=clip(seq,f);s=time.perf_counter();out=detect(rt,ims,st,th);times.append(time.perf_counter()-s);ds=boxes(out);all_raw[(seq,f)]=dict(boxes=out['boxes'].tolist(),scores=out['scores'].tolist());p=[]
            for d in ds:
                tid=d['id'];h=hist.get(tid,[]);h=[*h,roi(ims[-1],d['box'])][-3:];hist[tid]=h;p.append(np.stack([h[0]]*(3-len(h))+h));d['history']=len(h)
            if p:
                s=time.perf_counter();result=classifier(sr,p);stimes.append(time.perf_counter()-s);rank=np.argsort(-result['species_scores'],axis=1)
                for j,d in enumerate(ds):d['species']=int(result['species_id'][j]);d['top5']=classes[rank[j,:5]].tolist()
            det[(seq,f)]=ds;total+=len(ds);rawcount+=len(out['scores']);logs.append(dict(seq=seq,frame=f,detections=ds))
        counts[str(seq)]=dict(frames=len(range(seq+30,seq+count,10)),detections=total,raw_topk=rawcount,seconds=time.perf_counter()-t);print('sequence',seq,counts[str(seq)],flush=True)
    groups={'train78000':calibration,'heldout98800':[r for r in grid if r['seq']==98800],'town185000':[r for r in grid if r['seq']==185000],'fresh160000':[r for r in fresh if r['seq']==160000],'fresh200000':[r for r in fresh if r['seq']==200000],'fresh_negative':[r for r in fresh if r['seq'] in (125000,140000)]}
    results={}
    for name,rr in groups.items():
        results[name]=dict(roi=metric(rr,det),roi_iou50=metric(rr,det,iouth=.5),end_to_end=metric(rr,det,species=True),strict_roi=metric(rr,det,strict['threshold']),strict_end_to_end=metric(rr,det,strict['threshold'],species=True));print(name,results[name]['roi'],results[name]['end_to_end'],flush=True)
    # Species accuracy given visually correct region, never candidate identity as truth.
    held=oracle(groups['heldout98800'],allrows);freshitems=oracle(groups['fresh160000']+groups['fresh200000'],allrows);details=[]
    for r in detail:
        if r['seq']==98800:details.append(dict(r,objects=[v[1:] for v in r['objects']]))
    temporal=[o for o in oracle(details,allrows) if o['temporal']];static=[dict(o,clip=np.repeat(o['clip'][-1:],3,axis=0)) for o in temporal]
    cls={'heldout':class_report(sr,held,classes),'fresh':class_report(sr,freshitems,classes),'true_temporal':class_report(sr,temporal,classes),'same_last_frame':class_report(sr,static,classes)}
    # Synthetic diagnostic: new backgrounds from fresh negative scenes, same ROM views.
    rng=np.random.default_rng(1729);atlas=json.loads((ATLAS/'meta.json').read_text(encoding='utf-8'));sim=[]
    for sid,v in atlas['classes'].items():
        for j in range(2):
            rgba=np.load(ATLAS/(rng.choice(v['clips'])+'.npz'))['rgba'];r=groups['fresh_negative'][int(rng.integers(len(groups['fresh_negative'])))];bg=region(clip(r['seq'],r['frame']),int(rng.integers(16,240)),int(rng.integers(16,176)),32,32);p,b=paste(rgba,bg,rng,False);sim.append(dict(species=int(sid),clip=p,temporal=True))
    cls['synthetic_new_background']=class_report(sr,sim,classes)
    tracking={str(s):track_eval([r for r in detail if r['seq']==s],det) for s in (78000,98800)}
    metrics=dict(runtime=rt.version,calibration=best,strict_calibration=strict,calibration_curve=curve,groups=results,tracking=tracking,classification=cls,continuous=counts,detector_ms_median=1000*float(np.median(times)),classifier_batch_ms_median=1000*float(np.median(stimes)) if stimes else None)
    (OUT/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8');(OUT/'predictions.json').write_text(json.dumps(logs,ensure_ascii=False),encoding='utf-8')
    for name in ('heldout98800','fresh160000','fresh200000','fresh_negative','town185000'):review(groups[name],det,'review-'+name+'.jpg')
    print('classification', {k:{q:v[q] for q in ('n','top1','top5')} for k,v in cls.items()},'tracking',tracking,'median ms',metrics['detector_ms_median'],flush=True);rt.close();sr.close()

if __name__=='__main__':main()
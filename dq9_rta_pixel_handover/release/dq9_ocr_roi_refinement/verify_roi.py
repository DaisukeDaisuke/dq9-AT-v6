"""Compare old and edited ROI models on explicitly labelled native frames."""
import argparse,json,pathlib
import numpy as np
from refine_roi import load_support,clip,iou,edit

def state():
    return dict(prev_boxes=np.zeros((96,4),np.float32),prev_ids=np.full(96,-1,np.int64),next_id=np.array([1],np.int64))

def detections(y):
    ids=np.flatnonzero(y['valid']&(y['scores']>=.625));b=y['boxes'][ids].copy();b[:,2:]-=b[:,:2]
    return [{'box':q.tolist(),'score':float(y['scores'][j])} for q,j in zip(b,ids) if min(q[2:])>0]

def suppress(ds,threshold=.25):
    # Geometric duplicate hypothesis only; applies equally to both models.
    keep=[]
    for d in sorted(ds,key=lambda d:-d['score']):
        if not any(iou(d['box'],a['box'])>=threshold for a in keep):keep.append(d)
    return keep

def evaluate(kit,base,patch,frames,labels,out):
    _,_,_,_,Runtime=load_support(kit);changes=dict(np.load(patch));new=out/'refined_detector.onnx';edit(base,new,changes,kit)
    rows=json.loads(labels.read_text(encoding='utf-8'));res={}
    for label,model,nms in [('baseline',base,False),('edited',new,False),('baseline_nms',base,True),('edited_nms',new,True)]:
        r=Runtime(model,2);result={}
        for group,rr in rows.items():
            records=[];tp=fp=fn=0
            for row in rr:
                f=row['frame'];y=r.run(dict(frames=clip(frames,f),threshold=np.array([.625],np.float32),**state()),['boxes','scores','valid']);ds=detections(y)
                if nms:ds=suppress(ds)
                unmatched=set(range(len(row['objects'])));matched=[]
                for d in sorted(ds,key=lambda d:-d['score']):
                    best=max(unmatched,key=lambda i:iou(d['box'],row['objects'][i][1:]),default=None)
                    if best is not None and iou(d['box'],row['objects'][best][1:])>=.3:unmatched.remove(best);matched.append(best)
                t=len(matched);p=len(ds)-t;n=len(unmatched);tp+=t;fp+=p;fn+=n;records.append(dict(frame=f,tp=t,fp=p,fn=n,detections=ds,truth=row['objects']))
            result[group]=dict(tp=tp,fp=fp,fn=fn,f1=2*tp/max(1,2*tp+fp+fn),records=records)
        r.close();res[label]=result
    (out/'roi_eval.json').write_text(json.dumps(res,indent=2),encoding='utf-8')
    for a,b in res.items():print(a,{k:{i:v[i] for i in ('tp','fp','fn','f1')} for k,v in b.items()})

if __name__=='__main__':
    p=argparse.ArgumentParser();
    for k in ('kit','base','patch','frames','labels','out'):p.add_argument('--'+k,type=pathlib.Path,required=True)
    a=p.parse_args();evaluate(a.kit,a.base,a.patch,a.frames,a.labels,a.out)
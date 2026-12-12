"""Image annotation only. Do not import this module into the detector."""
import json, pathlib, sys, statistics, math
from detect import iou_box

def evaluate(pred,labels):
    frames={(r['seq'],r['frame']):r for r in labels};tp=fp=fn=raw=loc=0;out=[]
    for r in pred['rows']:
        lab=frames[(r['seq'],r['frame'])]['objects'];hits=set();accepted=[p for p in r['groups'] if p['accept']];t=0
        for p in accepted:
            eligible=[(iou_box(b,p['bbox']),i) for i,(s,*b) in enumerate(lab) if s==p['species'] and i not in hits]
            z,i=max(eligible,default=(0,-1))
            if z>=.3:hits.add(i);t+=1
        a=sum(any(p['species']==s and iou_box(b,p['bbox'])>=.3 for p in r['groups']) for s,*b in lab)
        c=sum(any(iou_box(b,p['bbox'])>=.3 for p in r['groups']) for s,*b in lab)
        tp+=t;fp+=len(accepted)-t;fn+=len(lab)-t;raw+=a;loc+=c
        out.append(dict(seq=r['seq'],frame=r['frame'],visible=len(lab),proposals=len(r['groups']),accepted=len(accepted),TP=t,FP=len(accepted)-t,FN=len(lab)-t,raw_species_and_box=a,raw_box_only=c))
    return dict(frames=len(out),visible=tp+fn,TP=tp,FP=fp,FN=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,raw_species_and_box=raw,raw_box_only=loc,proposals=sum(r['proposals'] for r in out),templates=pred['templates'],median_seconds=statistics.median(r['seconds'] for r in pred['rows']),iou_threshold=.3,rows=out)

if __name__=='__main__':
    labels=json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))
    results={pathlib.Path(p).stem:evaluate(json.loads(pathlib.Path(p).read_text(encoding='utf-8')),labels) for p in sys.argv[2:]}
    print(json.dumps(results,ensure_ascii=False,indent=2))
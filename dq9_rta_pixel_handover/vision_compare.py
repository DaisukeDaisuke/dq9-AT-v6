"""Fixed candidate-budget comparison. No candidate is a trusted observation."""
import json
import numpy as np
from baseline import P,Runtime,clip,state
from vision_quality import read,iou

def main():
    teacher=json.loads((P/'vision_rom_audit.json').read_text(encoding='utf-8'))
    rt=Runtime(P/'rta_refined_detector.onnx',2)
    records=[]
    try:
        for row in teacher['records']:
            t,i,gt=row['t'],row['i'],row['gt']
            y=rt.run(dict(frames=clip(read(t),i),threshold=np.array([.625],np.float32),**state()),['boxes','scores','valid'])
            bb=y['boxes'].copy();bb[:,2:]-=bb[:,:2]
            tb=np.array([q['box'] for q in row['proposals']])
            rec=dict(group=row['group'],t=t,i=i,gt=gt,base_boxes=bb.tolist(),base_scores=y['scores'].tolist())
            for name,x in [('base96',bb),('base64',bb[:64]),('rom32',tb[:32]),('mix64_32',np.concatenate([bb[:64],tb[:32]]))]:
                rec[name]=[float(iou(x,b).max()) for b in map(np.array,gt)]
            records.append(rec)
    finally:rt.close()
    summary={}
    for group in ('validation','historical_holdout','review'):
        rr=[r for r in records if r['group']==group]
        summary[group]={'frames':len(rr),'objects':sum(len(r['gt']) for r in rr)}
        for name in ('base96','base64','rom32','mix64_32'):
            summary[group][name]={str(v):sum(x>=v for r in rr for x in r[name]) for v in (.3,.5)}
    (P/'vision_mix_audit.json').write_text(json.dumps(dict(gradient_updates=0,summary=summary,records=records),indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
from rta_adapter import *
from fresh_eval import L, truth, read
from refine_roi import iou
import time
def metrics(rows,t,mode,known_only=False):
    tp=fp=fn=0; matched_species=total_species=0; detail=[]
    for r in rows:
        i=r['i']
        if i not in L[t] or r['status']!='inferred':continue
        gt=truth(t,i); ds=r['detections']; ds=[d for d in ds if mode!='confirmed' or d['support']>=2]
        rem=set(range(len(gt)));m=[]
        for d in sorted(ds,key=lambda d:-d['score']):
            k=max(rem,key=lambda k:iou(d['box'],gt[k][1:]),default=None)
            if k is None or iou(d['box'],gt[k][1:])<.3:continue
            rem.remove(k);m.append((d,k))
        tp+=len(m);fp+=len(ds)-len(m);fn+=len(rem)
        for d,k in m:
            if gt[k][0]<0:continue
            total_species+=1;pred=d['species'] if mode=='raw' else d['aggregate_species'];matched_species+=pred==gt[k][0]
        detail.append(dict(i=i,truth=gt,matched=[dict(id=d['temporal_id'],support=d['support'],species=d['species'],aggregate_species=d['aggregate_species'],target=gt[k][0],iou=float(iou(d['box'],gt[k][1:]))) for d,k in m],fp=len(ds)-len(m),fn=len(rem)))
    return dict(tp=tp,fp=fp,fn=fn,species_correct=matched_species,species_matched=total_species,detail=detail)
def main():
    cv2.setNumThreads(1); mode=sys.argv[1]; segments=list(map(int,sys.argv[2:])); renderer=K/'mnt/data/dq9_dynamic_teacher/renderer'
    o=RtaOCR(P/'game.nds',renderer,R/'dq9_map_list_jpn.csv',enc_snapshot=R/'enc_species_v1.0.1.txt');arrow=ArrowMask(load_arrow_assets(P/'game.nds',renderer));enc=Runtime(P/'generated/mnt/data/dq9_dynamic_teacher/encoder.onnx',2);banks=Banks(enc,[P/'backup/teacher/bank.npz']);ids=sorted(banks.rows);bank,_=banks.get(ids);enc.close()
    model=Runtime(R/'refined.onnx' if mode=='base' else P/'rta_refined.onnx',2);env=json.loads((K/'mnt/data/dq9_size_debug/size_envelopes.json').read_text())
    for t in segments:
        rows=infer_segment(read(t),model,bank,ids,MapRouter(o),arrow,env);m={k:metrics(rows,t,k) for k in ('raw','aggregate','confirmed')};print(t,{k:{j:v for j,v in x.items() if j!='detail'} for k,x in m.items()},flush=True);(P/f'temporal_{mode}_{t}.json').write_text(json.dumps(dict(segment=t,rows=rows,metrics=m),ensure_ascii=False,indent=2))
    model.close()
if __name__=='__main__':main()
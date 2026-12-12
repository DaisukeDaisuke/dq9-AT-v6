"""Same route and one-to-one assignment. Historical labels are incomplete."""
from collections import Counter
import json, numpy as np
from scipy.optimize import linear_sum_assignment
from species_common import *
from species_pipeline import infer_mixed
from rta_adapter import infer_segment,ArrowMask,load_arrow_assets
from enc_route import build_router
from replay_ocr import Banks

def evaluate_frame(ds,gt):
    ds=[q for q in ds if q.get('species') is not None]
    g=[(o[0],visible(o[1:])) for o in gt]
    ov=np.array([iou(np.array([q['box'] for q in ds]).reshape(-1,4),b) for _,b in g]).reshape(len(g),len(ds))
    # One-to-one matching by IoU, maximize count before IoU.
    ii,jj=linear_sum_assignment(-((ov>=.3)*100+ov)) if ov.size else ([],[])
    pairs=[(int(i),int(j)) for i,j in zip(ii,jj) if ov[i,j]>=.3]
    matched={i:j for i,j in pairs}
    used=set(matched.values())
    correct=sum(g[i][0]>0 and g[i][0]==ds[j]['species'] for i,j in pairs)
    wrong=sum(g[i][0]>0 and g[i][0]!=ds[j]['species'] for i,j in pairs)
    unverified=sum(g[i][0]<0 for i,j in pairs)
    return dict(correct=correct,wrong=wrong,unverified_species=unverified,
                unmatched=len(ds)-len(used),miss_known=sum(s>0 and i not in matched for i,(s,b) in enumerate(g)),
                matches=[dict(gt=int(g[i][0]),species=int(ds[j]['species']),iou=float(ov[i,j]),track=ds[j].get('temporal_id'),box=ds[j]['box']) for i,j in pairs],
                unmatched_boxes=[ds[j] for j in range(len(ds)) if j not in used])

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--adapted',action='store_true');ap.add_argument('--fixed',action='store_true');aopt=ap.parse_args()
    d=json.loads((P/'open_labels.json').read_text()); labels=[(t,i,gt) for t,i,gt in d['dev'] if t in HOLD]+[tuple(r) for r in d['final_holdout']]
    renderer=K/'mnt/data/dq9_dynamic_teacher/renderer'
    router=build_router(P/'game.nds',renderer,P/'dq9_map_list_jpn.csv',enc_snapshot=P/'enc_species_v1.0.1.txt')
    def fresh():
        # New state, same immutable ROM index and assets.
        from enc_route import EncounterRouter
        return EncounterRouter(router.ocr,router.index,router.minimap,field_geometry=router.field_geometry)
    arrow=ArrowMask(load_arrow_assets(P/'game.nds',renderer))
    det=Runtime(P/'rta_refined_detector.onnx',2); rom=Runtime(P/'vision_rom_proposal.onnx',2)
    if aopt.adapted:
        from species_adapted import Adapted
        from species_temporal import infer_adapted
        if aopt.fixed:
            from species_adapted_fixed import Fixed
            clf=Fixed()
        else:clf=Adapted()
        infer=infer_adapted;prefix='species_adapted'
    else:clf=Classifier();infer=infer_mixed;prefix='species'
    enc=Runtime(P/ENC,2); bank=Banks(enc,[P/'backup/teacher/bank.npz'])
    old=Runtime(P/'open_rta_refined.onnx',2)
    env=json.loads((K/'mnt/data/dq9_size_debug/size_envelopes.json').read_text())
    records=[]; full=[]
    try:
        for t in sorted({r[0] for r in labels}|{248.6}):
            a=read(t)
            before=infer_segment(a,old,bank,None,fresh(),arrow,env,detector=det,debug_unknown=True)
            after=infer(a,det,rom,clf,fresh(),arrow,dict(min_similarity=.20,min_margin=.025,bg_margin=0.),True)
            for k in ('before','after'):
                rr=before if k=='before' else after
                for r in rr:
                    full.append(dict(t=t,mode=k,**r))
            for tt,i,gt in labels:
                if tt!=t:continue
                records.append(dict(t=t,i=i,gt=gt,route=after[i]['route'],old_status=before[i]['status'],new_status=after[i]['status'],
                  old=evaluate_frame(before[i]['detections'],gt),new=evaluate_frame(after[i]['detections'],gt),
                  provisional=evaluate_frame(after[i].get('provisional_detections',[]),gt)))
            print(t,'old',sum(len(r['detections']) for r in before),'mixed',sum(len(r['detections']) for r in after),flush=True)
    finally:
        for r in (det,rom,clf,enc,old):r.close()
    stats={m:{k:sum(r[m][k] for r in records) for k in ('correct','wrong','unverified_species','unmatched','miss_known')} for m in ('old','new','provisional')}
    (P/(prefix+'_audit.json')).write_text(json.dumps(dict(gradient_updates=0,frames=len(records),stats=stats,records=records),ensure_ascii=False,indent=2),encoding='utf-8')
    (P/(prefix+'_tracks_audit.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in full),encoding='utf-8')
    print(stats,flush=True)
if __name__=='__main__':main()
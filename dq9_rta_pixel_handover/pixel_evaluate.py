"""Real RTA paired experiment. The old certified path is immutable.
Evaluation labels are never used in candidate generation or scoring.
The extra ground-truth boxes are oracle diagnostics, not rescue candidates.
"""
import argparse, json, subprocess
from pathlib import Path
from collections import defaultdict
import numpy as np
from baseline import P,K,Runtime
from species_common import proposals, visible, iou, ENC
from species_evaluate import evaluate_frame
from pixel_evidence import PixelVerifier
from rta_adapter import infer_segment, ArrowMask, load_arrow_assets
from enc_route import build_router, EncounterRouter
from replay_ocr import Banks

HOLD={15,55,180,325,750,1625,2120,2300}
def frames(video,start,duration):
    raw=subprocess.check_output(['ffmpeg','-v','error','-ss',str(start),'-i',str(video),'-t',str(duration),'-vf','fps=5,scale=512:192:flags=area','-pix_fmt','bgr24','-f','rawvideo','-'])
    return np.frombuffer(raw,np.uint8).reshape(-1,192,512,3)

def same(a,b):
    a,b=np.asarray(a),np.asarray(b)
    if iou(a[None],b)[0]>=.3:return True
    inter=np.maximum(0,np.minimum(a[:2]+a[2:],b[:2]+b[2:])-np.maximum(a[:2],b[:2])).prod()
    return inter/max(1,min(a[2:].prod(),b[2:].prod()))>.75 and np.linalg.norm(a[:2]+a[2:]/2-b[:2]-b[2:]/2)<.35*max(*a[2:],*b[2:])

class Experiment:
    def __init__(self,rom,maps,enc_snapshot=None,enc_json=None,banks=None):
        renderer=K/'mnt/data/dq9_dynamic_teacher/renderer'
        self.router=build_router(rom,renderer,maps,enc_snapshot=enc_snapshot,enc_json=enc_json)
        self.arrow=ArrowMask(load_arrow_assets(rom,renderer))
        self.det=Runtime(P/'rta_refined_detector.onnx',2)
        self.rom=Runtime(P/'vision_rom_proposal.onnx',2)
        self.enc=Runtime(P/ENC,2);self.bank=Banks(self.enc,banks or [P/'backup/teacher/bank.npz'])
        self.old=Runtime(P/'open_rta_refined.onnx',2)
        self.verifier=PixelVerifier()
        self.env=json.loads((K/'mnt/data/dq9_size_debug/size_envelopes.json').read_text())
    def close(self):
        for r in (self.det,self.rom,self.enc,self.old,self.verifier):r.close()
    def run(self,a,indices=None,gt_by_frame=None):
        r=self.router
        router=EncounterRouter(r.ocr,r.index,r.minimap,field_geometry=r.field_geometry)
        base=infer_segment(a,self.old,self.bank,None,router,self.arrow,self.env,detector=self.det,debug_unknown=True)
        low=a[:,:,256:]
        for i in (range(len(a)) if indices is None else indices):
            row=base[i];route=row['route'];out=dict(i=i,route=route,status=row['status'],
                    detections=row['detections'],pixel_candidates=[],pixel_groups=[],pixel_new_observations=[])
            if i<2 or not route.get('ready') or not route.get('scene_usable',True):
                yield out;continue
            ds=proposals(self.det,self.rom,a,i)
            # Geometry only; the prior ROM species hint is not a classifier input.
            bb=[q['box'] for q in ds]
            gt=[] if gt_by_frame is None else gt_by_frame.get(i,[])
            diag=[visible(q[1:]).tolist() for q in gt]
            mask,_=self.arrow(low[i])
            # Limit temporal background to contiguous compatible route; frame i
            # remains the same. Do not borrow pixels from another map/cut.
            def compatible(j):
                rr=base[j]['route']
                return rr.get('ready') and rr.get('name')==route.get('name') and not rr.get('reset',False)
            lo=i;hi=i+1
            while lo>max(0,i-4) and compatible(lo-1) and not base[lo]['route'].get('reset',False):lo-=1
            while hi<min(len(a),i+5) and compatible(hi):hi+=1
            ev=self.verifier.score(low[lo:hi],i-lo,bb+diag,route['species_ids'],mask)
            for q,e in zip(ds,ev[:len(ds)]):
                overlap=[k for k,p in enumerate(row['detections']) if same(q['box'],p['box'])]
                q.update(pixel=e,baseline_matches=overlap)
            # Conservative grouping only for diagnostics, not proof of identity.
            # Higher scores first; conflicting species hypotheses are retained.
            groups=[]
            for j in sorted(range(len(ds)),key=lambda j: ds[j]['pixel'].get('score') if ds[j]['pixel'].get('score') is not None else -1e9,reverse=True):
                q=ds[j]
                if q['baseline_matches']:continue
                hit=next((g for g in groups if same(q['box'],ds[g[0]]['box'])),None)
                if hit is None:groups.append([j])
                else:hit.append(j)
            out['pixel_candidates']=ds
            out['pixel_groups']=[dict(representative=g[0],members=g,confirmed=False) for g in groups]
            if gt_by_frame is not None:out['oracle_boxes']=list(zip(gt,ev[len(ds):]))
            yield out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,required=True);p.add_argument('--rom',type=Path,default=P/'game.nds')
    p.add_argument('--maps',type=Path,default=P/'dq9_map_list_jpn.csv')
    p.add_argument('--enc-snapshot',type=Path,default=P/'enc_species_v1.0.1.txt')
    p.add_argument('--enc-json',type=Path)
    p.add_argument('--bank',action='append',type=Path)
    p.add_argument('--start',type=float);p.add_argument('--duration',type=float,default=4)
    p.add_argument('--audit',action='store_true');p.add_argument('--out',type=Path,required=True)
    p.add_argument('--segments',type=float,nargs='+')
    a=p.parse_args()
    if not a.audit and a.start is None:p.error('--start or --audit is required')
    e=Experiment(a.rom,a.maps,None if a.enc_json else a.enc_snapshot,a.enc_json,a.bank)
    try:
        if a.audit:
            labels=json.loads((P/'open_labels.json').read_text())
            rows=[r for r in labels['dev'] if r[0] in HOLD]+labels['final_holdout']+[[248.6,2,[[-1,190,106,24,42]]]]
            seg=defaultdict(dict)
            for t,i,g in rows:seg[t][i]=g
            if a.segments:seg={t:g for t,g in seg.items() if t in a.segments}
        else:seg={a.start:None}
        with a.out.open('w',encoding='utf-8') as f:
            for t,gt in sorted(seg.items()):
                im=frames(a.video,t,a.duration)
                for q in e.run(im,sorted(gt) if gt is not None else None,gt):
                    q['t']=t;q['seconds']=t+q['i']/5
                    if gt is not None:
                        q['gt']=gt[q['i']];q['old']=evaluate_frame(q['detections'],q['gt'])
                    f.write(json.dumps(q,ensure_ascii=False,allow_nan=False)+'\n');f.flush()
                print('segment',t,'frames',len(im),flush=True)
    finally:e.close()
if __name__=='__main__':main()
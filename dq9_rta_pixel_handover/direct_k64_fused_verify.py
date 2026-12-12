"""Compare the selected k64 correction through the unchanged production path."""
import argparse
import json
import hashlib
import numpy as np
from direct_basis_repair import P,K,SRC,Runtime,load,VAL,TEST
from direct_projection_repair import export
from rta_adapter import infer_segment,ArrowMask,load_arrow_assets
from enc_route import build_router
from replay_ocr import Banks

MODELS={'rta_refined_detector.onnx':'k64_diverse_full_0.5.onnx',
        'open_rta_refined.onnx':'k64_diverse_open.onnx',
        'open_rta_refined_raw_teacher.onnx':'k64_diverse_open_raw.onnx'}
def build():
    with np.load(P/'k64_diverse_full_0.5.npz',allow_pickle=False) as f:w=dict(f)
    for k,v in MODELS.items():export(P/k,P/v,w,1.,active=(64,))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--evaluate',action='store_true')
    a=ap.parse_args()
    build()
    if not a.evaluate:return
    renderer=K/'mnt/data/dq9_dynamic_teacher/renderer'
    router=build_router(P/'game.nds',renderer,P/'dq9_map_list_jpn.csv',enc_snapshot=P/'enc_species_v1.0.1.txt')
    from enc_route import EncounterRouter
    arrow=ArrowMask(load_arrow_assets(P/'game.nds',renderer))
    enc=Runtime(P/'generated/mnt/data/dq9_dynamic_teacher/encoder.onnx',2)
    bank=Banks(enc,[P/'backup/teacher/bank.npz'])
    env=json.loads((K/'mnt/data/dq9_size_debug/size_envelopes.json').read_text(encoding='utf-8'))
    out={}
    try:
        for n,mp,dp in [('base','open_rta_refined.onnx',SRC),('edited','k64_diverse_open.onnx','k64_diverse_full_0.5.onnx')]:
            model=Runtime(P/mp,2);det=Runtime(P/dp,2);out[n]={}
            try:
                for t in VAL+(655,705):
                    r=EncounterRouter(router.ocr,router.index,router.minimap,field_geometry=router.field_geometry)
                    rows=infer_segment(load(t),model,bank,None,r,arrow,env,detector=det,debug_unknown=True)
                    out[n][str(t)]=rows
                    print(n,t,'known',sum(len(q['detections']) for q in rows),'unknown',sum(q.get('unknown_count',0) for q in rows),'status',sorted(set(q['status'] for q in rows)),flush=True)
            finally:model.close();det.close()
    finally:enc.close()
    (P/'direct_k64_fused_audit.json').write_text(json.dumps(out,ensure_ascii=False,allow_nan=False),encoding='utf-8')

if __name__=='__main__':main()
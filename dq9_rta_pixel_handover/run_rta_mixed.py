"""Experimental complete mixed-proposal path. Existing production CLI unchanged."""
import argparse, subprocess
from pathlib import Path
import json
import numpy as np
from species_common import P,K,Runtime,Classifier
from species_pipeline import infer_mixed
from rta_adapter import ArrowMask,load_arrow_assets
from enc_route import build_router

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--rom',type=Path,required=True)
    p.add_argument('--maps',type=Path,default=P/'dq9_map_list_jpn.csv')
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--enc-json',type=Path);g.add_argument('--enc-snapshot',type=Path)
    p.add_argument('--start',type=float,default=0);p.add_argument('--duration',type=float,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--debug-unknown',action='store_true')
    p.add_argument('--classifier',choices=('prototype','adapted'),default='adapted')
    p.add_argument('--bank',type=Path,action='append',default=[],help='Additional original-format teacher banks (adapted only)')
    p.add_argument('--min-similarity',type=float,default=.20)
    p.add_argument('--min-margin',type=float,default=.025)
    p.add_argument('--bg-margin',type=float,default=0.)
    a=p.parse_args()
    if a.start<0 or not 0<a.duration<=120:raise ValueError('Specify a contiguous segment of <=120 seconds; reset at source cuts')
    renderer=K/'mnt/data/dq9_dynamic_teacher/renderer'
    router=build_router(a.rom,renderer,a.maps,enc_json=a.enc_json,enc_snapshot=a.enc_snapshot)
    arrow=ArrowMask(load_arrow_assets(a.rom,renderer))
    if a.classifier=='adapted':
        from species_adapted import Adapted
        from species_temporal import infer_adapted
        clf=Adapted(a.bank);infer=infer_adapted
    else:
        if a.bank:p.error('--bank requires --classifier adapted')
        clf=Classifier();infer=infer_mixed
    det=Runtime(P/'rta_refined_detector.onnx',2);rom=Runtime(P/'vision_rom_proposal.onnx',2)
    try:
        raw=subprocess.check_output(['ffmpeg','-v','error','-ss',str(a.start),'-i',str(a.video),'-t',str(a.duration),'-vf','fps=5,scale=512:192:flags=area','-pix_fmt','bgr24','-f','rawvideo','-'])
        frames=np.frombuffer(raw,np.uint8).reshape(-1,192,512,3)
        rows=infer(frames,det,rom,clf,router,arrow,dict(min_similarity=a.min_similarity,min_margin=a.min_margin,bg_margin=a.bg_margin),a.debug_unknown)
        for r in rows:r['t']=a.start+r['i']/5;r['weights']='mixed-'+a.classifier
        a.out.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    finally:det.close();rom.close();clf.close()
if __name__=='__main__':main()
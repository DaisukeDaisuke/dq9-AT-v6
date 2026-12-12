"""Open-set replay. Expanded ROI basis is an explicit experimental option."""
import argparse,subprocess
from rta_adapter import *
from enc_route import build_router
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--video',type=pathlib.Path,required=True);p.add_argument('--start',type=float,default=0);p.add_argument('--duration',type=float,required=True);p.add_argument('--rom',type=pathlib.Path,default=P/'game.nds');p.add_argument('--bank',type=pathlib.Path,action='append',required=True);p.add_argument('--out',type=pathlib.Path,required=True);p.add_argument('--experimental-roi',action='store_true');p.add_argument('--debug-unknown',action='store_true');p.add_argument('--maps',type=pathlib.Path,required=True);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--enc-json',type=pathlib.Path);g.add_argument('--enc-snapshot',type=pathlib.Path);a=p.parse_args()
    if a.start<0 or not 0<a.duration<=120:raise ValueError('Specify a contiguous segment of <=120 seconds; reset at source cuts')
    cv2.setNumThreads(1);renderer=K/'mnt/data/dq9_dynamic_teacher/renderer';router=build_router(a.rom,renderer,a.maps,enc_json=a.enc_json,enc_snapshot=a.enc_snapshot);arrow=ArrowMask(load_arrow_assets(a.rom,renderer));enc=Runtime(P/'generated/mnt/data/dq9_dynamic_teacher/encoder.onnx',2);bank=Banks(enc,a.bank)
    base=Runtime(P/('cosine_open_rta_refined.onnx' if a.experimental_roi else 'open_rta_refined.onnx'),2)
    detector=Runtime(P/('cosine_rta_refined_detector.onnx' if a.experimental_roi else 'rta_refined_detector.onnx'),2)
    env=json.loads((K/'mnt/data/dq9_size_debug/size_envelopes.json').read_text(encoding='utf-8'))
    try:
        raw=subprocess.check_output(['ffmpeg','-v','error','-ss',str(a.start),'-i',str(a.video),'-t',str(a.duration),'-vf','fps=5,scale=512:192:flags=area','-pix_fmt','bgr24','-f','rawvideo','-']);frames=np.frombuffer(raw,np.uint8).reshape(-1,192,512,3)
        rows=infer_segment(frames,base,bank,None,router,arrow,env,detector=detector,debug_unknown=a.debug_unknown)
        for r in rows:r['t']=a.start+r['i']/5;r['weights']='cosine-open-experimental' if a.experimental_roi else 'open'
        a.out.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    finally:
        base.close();enc.close();detector.close()
if __name__=='__main__':main()
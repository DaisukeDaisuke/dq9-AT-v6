"""Replay one contiguous recording segment. New weights opt-in, Wollo only."""
import argparse,subprocess
from rta_adapter import *
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--video',type=pathlib.Path,required=True);p.add_argument('--start',type=float,default=0);p.add_argument('--duration',type=float,required=True);p.add_argument('--rom',type=pathlib.Path,default=P/'game.nds');p.add_argument('--bank',type=pathlib.Path,action='append',required=True);p.add_argument('--out',type=pathlib.Path,required=True);p.add_argument('--experimental-wollo',action='store_true');a=p.parse_args()
    if a.start<0 or not 0<a.duration<=120:raise ValueError('Specify a contiguous segment of <=120 seconds; reset at source cuts')
    cv2.setNumThreads(1);renderer=K/'mnt/data/dq9_dynamic_teacher/renderer';o=RtaOCR(a.rom,renderer,R/'dq9_map_list_jpn.csv',enc_snapshot=R/'enc_species_v1.0.1.txt');arrow=ArrowMask(load_arrow_assets(a.rom,renderer));enc=Runtime(P/'generated/mnt/data/dq9_dynamic_teacher/encoder.onnx',2);bank=Banks(enc,a.bank)
    base=Runtime(R/'refined.onnx',2);new=Runtime(P/'rta_refined.onnx',2) if a.experimental_wollo else None
    env=json.loads((K/'mnt/data/dq9_size_debug/size_envelopes.json').read_text(encoding='utf-8'))
    try:
        raw=subprocess.check_output(['ffmpeg','-v','error','-ss',str(a.start),'-i',str(a.video),'-t',str(a.duration),'-vf','fps=5,scale=512:192:flags=area','-pix_fmt','bgr24','-f','rawvideo','-']);frames=np.frombuffer(raw,np.uint8).reshape(-1,192,512,3)
        rows=infer_segment(frames,lambda name:new if new is not None and name=='ウォルロ地方' else base,bank,None,MapRouter(o),arrow,env)
        for r in rows:r['t']=a.start+r['i']/5;r['weights']='rta-wollo' if new is not None and r['route']['name']=='ウォルロ地方' else 'baseline'
        a.out.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    finally:
        base.close();enc.close()
        if new:new.close()
if __name__=='__main__':main()
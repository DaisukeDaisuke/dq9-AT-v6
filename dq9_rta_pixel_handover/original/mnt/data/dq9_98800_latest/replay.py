"""Replay the accepted repaired ONNX unchanged, using only rendered pixels."""
import os,sys,time,json,hashlib,pathlib,subprocess
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='2'
sys.path.insert(0,'/mnt/data/dq9_size_debug')
import evaluate_sizes as e
from size_probe import np,cv2,Runtime
P=pathlib.Path(__file__).resolve().parent
ROOT=pathlib.Path('/tmp/dq9-98800-360s')
MODEL=pathlib.Path('/mnt/data/dq9_roi_repair/repaired_fused.onnx')
START=98800;END=120400;GATE=(.625,.11544733494520187)
def read(f):
    p=ROOT/f'frame-{f:06}.ppm'
    for _ in range(1800):
        if p.exists() and p.stat().st_size>=294912:
            a=cv2.imread(str(p))
            if a is not None and a.shape==(384,256,3):return a[192:].copy()
        time.sleep(.1)
    raise RuntimeError(str(p))
def scene(f):
    # Visually established map intervals; keep local field candidate set during
    # menus, town, battle, fades. Do not gate recognition by ground truth.
    if f<100440:return 'wollo'
    if f<109050:return 'ruins'
    if f<112020:return 'wollo'
    return 'ruins'
def draw(im,ds):
    a=im.copy()
    for d in ds:
        x,y,w,h=map(round,d['box']);cv2.rectangle(a,(x,y),(x+w,y+h),(0,190,255),1)
        text=f"{d['species']} T{d['id']}";at=(max(0,min(x,195)),max(8,y-2))
        cv2.putText(a,text,at,0,.30,(0,0,0),2);cv2.putText(a,text,at,0,.30,(0,220,255),1)
    return a
def main():
    cv2.setNumThreads(1);sha=hashlib.sha256(MODEL.read_bytes()).hexdigest();assert sha=='11e47d3293fcb3878088e03a8681a0e070bd2d048f76fec4490c08dc1c5ecbcc'
    b=e.banks();rt=Runtime(MODEL,2);st=e.rf.st0();pred=[];ims=[];times=[];t0=time.monotonic()
    out=P/'story-98800-latest-360s.mp4'
    ff=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','bgr24','-video_size','512x216','-framerate','6','-i','-','-vf','scale=1024:432:flags=neighbor','-c:v','libx264','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart','-threads','2',str(out)],stdin=subprocess.PIPE)
    with (P/'predictions.jsonl').open('w',encoding='utf-8') as log:
        for f in range(START+10,END+1,10):
            im=read(f);ims.append(im[:,:,::-1].copy());ims=ims[-3:];name=scene(f);ds=[]
            if len(ims)==3:
                v,z=b[name];ids=e.IDS[name];t=time.monotonic()
                y=rt.run(dict(frames=e.rf.tensor(np.stack(ims)),threshold=np.array([-100],np.float32),**st,teacher_embedding=z,teacher_valid=v,candidate_ids=np.array(ids,np.int64)),e.rf.FULL)
                ds=e.physical_policy([d for d in e.rf.convert(y) if e.rf.passgate(d,GATE)]);st=e.rf.advance(st,y,ds);times.append(time.monotonic()-t)
                row=dict(frame=f,seq=START,candidate_set=name,detections=ds);pred.append(row);log.write(json.dumps(row)+'\n')
            frame=np.full((216,512,3),235,np.uint8);frame[24:,:256]=im;frame[24:,256:]=draw(im,ds)
            elapsed=(f-START)/60;cv2.putText(frame,f'{f} | RAW {int(elapsed//60):02}:{elapsed%60:05.2f}',(3,10),0,.35,(0,0,0),1)
            cv2.putText(frame,'SAME FRAME | 6 fps',(3,20),0,.32,(0,0,0),1)
            cv2.putText(frame,f'{f} | REPAIR {len(ds)}' if len(ims)==3 else f'{f} | WARMUP',(259,10),0,.35,(0,0,0),1)
            cv2.putText(frame,f'{name} | ROI + species + ID',(259,20),0,.32,(0,0,0),1)
            ff.stdin.write(frame.tobytes())
            if f%600==400 or f==END:print(f,len(pred),sum(len(r['detections']) for r in pred),round(time.monotonic()-t0,1),flush=True);log.flush()
    ff.stdin.close();assert ff.wait()==0;rt.close()
    (P/'predictions.json').write_text(json.dumps(pred,ensure_ascii=False),encoding='utf-8')
    manifest=dict(start_dst=START,first_render=START+1,last_render=END,captured_frames=END-START,video_frames=(END-START)//10,video_fps=6,video_duration_seconds=(END-START)/60,first_inference=START+30,inference_steps=len(pred),inference_stride=10,model=str(MODEL),sha256=sha,gate=GATE,outputs=sum(len(r['detections']) for r in pred),median_inference_ms=float(np.median(times)*1000),candidate_ids={k:e.IDS[k] for k in ('wollo','ruins')},map_intervals=[[98810,100430,'wollo'],[100440,109040,'ruins'],[109050,112010,'wollo'],[112020,120400,'ruins']],notes='Visual map intervals; no scene gate; menus/town/battle keep local candidate union. Two warmup frames. No Lua/RAM ground truth, no rejected models, no weight changes.')
    (P/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8');print('DONE',manifest,flush=True)
if __name__=='__main__':main()
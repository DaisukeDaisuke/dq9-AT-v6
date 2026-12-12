"""Reproduce only the adopted original weights + physical geometry policy.
Full 60fps source; detection panel updates every ten frames, with its own frame counter.
No truth labels, rejected head, or new thresholds used.
"""
import sys, time, json, subprocess, hashlib
from pathlib import Path
sys.path.insert(0,'/mnt/data/dq9_size_debug')
import evaluate_sizes as e
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
FRAMES=Path('/tmp/dq9-195000-150s')
START=195000; END=204000

def read(f):
    p=FRAMES/f'frame-{f:06}.ppm'
    deadline=time.monotonic()+180
    while not p.exists() or p.stat().st_size!=294927:
        if time.monotonic()>deadline:raise RuntimeError(f'capture incomplete: {p}')
        time.sleep(.05)
    im=cv2.imread(str(p));assert im.shape==(384,256,3),p
    return im[192:]

def main():
    cv2.setNumThreads(1)
    name='elafita';ids=e.IDS[name]
    a=np.load(e.S/f'bank-{name}.npz');v=a['valid'];x=np.zeros((*v.shape,9,24,24),np.float32);x[v]=a['x'].astype(np.float32)/255;assert np.array_equal(a['ids'],ids)
    enc=e.Runtime('/mnt/data/dq9_dynamic_teacher/encoder.onnx',2);z=e.teach(enc,x,v);enc.close();del x
    rt=e.Runtime(e.BASE,2);st=e.rf.st0();pred=[];times=[];t0=time.monotonic()
    old={r['frame']:r['detections'] for r in json.loads((e.P/'geometry_replay_predictions.json').read_text()) if r['seq']==START}
    exact=0;compared=0;cache={};last=None;last_ds=[];overlay=None
    out=HERE/'story-195000-latest-150s.mp4'
    ff=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','bgr24','-video_size','512x220','-framerate','60','-i','-','-vf','scale=1024:440:flags=neighbor','-c:v','libx264','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart','-threads','2',str(out)],stdin=subprocess.PIPE)
    try:
        for f in range(START+1,END+1):
            im=read(f);cache[f]=im
            if f-21 in cache:del cache[f-21]
            if f>=START+30 and (f-START)%10==0:
                ts=time.monotonic();clip=np.stack([cache[k][:,:,::-1] for k in (f-20,f-10,f)])
                y=rt.run(dict(frames=e.rf.tensor(clip),threshold=np.array([-100],np.float32),**st,teacher_embedding=z,teacher_valid=v,candidate_ids=np.array(ids,np.int64)),e.rf.FULL)
                ds=[d for d in e.rf.convert(y) if e.rf.passgate(d,e.GATE)]
                for d in ds:d['candidate_scores']=y['candidate_scores'][d['i']].tolist();d['size_cutoff']=e.height_limit(d['species'],d['box'])
                ds=e.physical_policy(ds);st=e.rf.advance(st,y,ds);times.append(time.monotonic()-ts)
                pred.append({'seq':START,'frame':f,'detections':ds})
                if f in old:
                    compared+=1;ref=old[f];exact+=int(len(ref)==len(ds) and all(a['id']==b['id'] and a['species']==b['species'] and np.allclose(a['box'],b['box'],atol=1e-4) and abs(a['score']-b['score'])<1e-4 for a,b in zip(ref,ds)))
                last=f;last_ds=ds;overlay=im.copy()
                # Paint boxes first, then compact readable labels at each box.
                for d in ds:
                    x0,y0,w,h=map(round,d['box']);cv2.rectangle(overlay,(x0,y0),(x0+w,y0+h),(0,180,255),1)
                for d in ds:
                    x0,y0,w,h=map(round,d['box']);label=f"{d['species']} T{d['id']}";p=(max(0,min(x0,205)),max(8,y0-2));cv2.putText(overlay,label,p,0,.30,(0,0,0),2,cv2.LINE_AA);cv2.putText(overlay,label,p,0,.30,(0,220,255),1,cv2.LINE_AA)
            frame=np.full((220,512,3),235,np.uint8);frame[28:,:256]=im;frame[28:,256:]=im if overlay is None else overlay
            cv2.putText(frame,f'{f} | RAW 60 fps',(4,11),0,.38,(0,0,0),1,cv2.LINE_AA)
            sec=(f-START-1)/60;cv2.putText(frame,f'{int(sec//60):02}:{sec%60:05.2f}',(4,23),0,.35,(30,30,30),1,cv2.LINE_AA)
            cv2.putText(frame,f'{last if last is not None else f} | LATEST {len(last_ds)}',(260,11),0,.38,(0,0,0),1,cv2.LINE_AA)
            cv2.putText(frame,'ROI + size + containment | 6 fps' if last is not None else 'Warm-up | no inference',(260,23),0,.32,(30,30,30),1,cv2.LINE_AA)
            ff.stdin.write(frame.tobytes())
            if (f-START)%600==0:print(f,'outputs',sum(len(r['detections']) for r in pred),'elapsed',round(time.monotonic()-t0,1),'parity',exact,compared,flush=True)
        ff.stdin.close();assert ff.wait()==0
    finally:
        rt.close()
        if ff.poll() is None:ff.kill();ff.wait()
    (HERE/'predictions.json').write_text(json.dumps(pred,ensure_ascii=False),encoding='utf-8')
    meta=dict(start_dst=START,first_frame=START+1,last_frame=END,video_frames=END-START,video_fps=60,inference_frames=len(pred),inference_stride=10,first_inference=START+30,outputs=sum(len(r['detections']) for r in pred),parity={'same':exact,'compared':compared},median_inference_ms=float(np.median(times)*1000),candidate_ids=ids,gate=e.GATE,size_multiplier=e.CUT,slack_px=e.SLACK,model=str(e.BASE),model_sha256=hashlib.sha256(e.BASE.read_bytes()).hexdigest(),encoder_sha256=hashlib.sha256(Path('/mnt/data/dq9_dynamic_teacher/encoder.onnx').read_bytes()).hexdigest(),rejected_models_used=False,notes='Elafita candidate union fixed as previous replay. Raw frame counter on left; right shows the exact inference frame, held until next inference. No Lua/RAM or truth gating.')
    (HERE/'manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf-8');print(meta,flush=True)

if __name__=='__main__':main()
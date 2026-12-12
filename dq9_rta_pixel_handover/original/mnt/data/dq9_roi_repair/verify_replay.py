"""Actual ONNX Runtime sequential replay, all 898 inference times of V9 capture.
No ground truth used by inference. Identical frames in comparison video.
"""
import repair as r
from size_probe import np,cv2,Runtime
import json,hashlib,subprocess,time
P=r.P;e=r.e;GATE=(.625,.11544733494520187);S=195000;E=204000
def draw(im,ds):
    im=im.copy()
    for d in ds:
        x,y,w,h=map(round,d['box']);cv2.rectangle(im,(x,y),(x+w,y+h),(0,190,255),1);label=f"{d['species']} T{d['id']}";at=(max(0,min(x,200)),max(8,y-2));cv2.putText(im,label,at,0,.30,(0,0,0),2);cv2.putText(im,label,at,0,.30,(0,220,255),1)
    return im
def main():
    cv2.setNumThreads(1);B=e.banks();v,z=B['elafita'];ids=e.IDS['elafita'];rt=Runtime(P/'repaired_fused.onnx',2);st=e.rf.st0();old={x['frame']:x['detections'] for x in json.loads(open('/mnt/data/dq9_195000_latest/predictions.json').read())};pred=[];t0=time.monotonic();times=[]
    ff=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','bgr24','-video_size','768x216','-framerate','6','-i','-','-vf','scale=1536:432:flags=neighbor','-c:v','libx264','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart','-threads','2',str(P/'repair_comparison.mp4')],stdin=subprocess.PIPE)
    for f in range(S+30,E+1,10):
        ims=r.clip(S,f);t=time.monotonic();y=rt.run(dict(frames=e.rf.tensor(ims),threshold=np.array([-100],np.float32),**st,teacher_embedding=z,teacher_valid=v,candidate_ids=np.array(ids,np.int64)),e.rf.FULL);ds=e.physical_policy([d for d in e.rf.convert(y) if e.rf.passgate(d,GATE)]);st=e.rf.advance(st,y,ds);times.append(time.monotonic()-t);pred.append(dict(seq=S,frame=f,detections=ds));im=ims[-1][:,:,::-1].copy();frame=np.full((216,768,3),235,np.uint8);frame[24:,:256]=im;frame[24:,256:512]=draw(im,old[f]);frame[24:,512:]=draw(im,ds)
        for i,txt in enumerate((f'{f} | RAW',f'OLD {len(old[f])}',f'REPAIR {len(ds)}')):cv2.putText(frame,txt,(5+i*256,16),0,.45,(0,0,0),1)
        ff.stdin.write(frame.tobytes());
        if f in (197070,197350):cv2.imwrite(str(P/f'review-{f}.png'),cv2.resize(frame,(1536,432),interpolation=cv2.INTER_NEAREST));print('FIXTURE',f,ds,flush=True)
        if f%1000==0:print(f,len(pred),round(time.monotonic()-t0,2),flush=True)
    ff.stdin.close();assert ff.wait()==0;rt.close();r.dump('sequential_predictions.json',pred);p={(S,x['frame']):x['detections'] for x in pred};o={(S,k):v for k,v in old.items()};groups=json.loads((P/'scale_labels.json').read_text())['groups'];groups={k:[x for x in rows if x['seq']==S] for k,rows in groups.items()};groups={k:x for k,x in groups.items() if x};r.dump('sequential_metrics.json',dict(old=e.metrics(groups,o),new=e.metrics(groups,p),old_outputs=sum(map(len,old.values())),new_outputs=sum(len(x['detections']) for x in pred),frames=len(pred),gate=GATE,median_ms=float(np.median(times)*1000),model_sha256=hashlib.sha256((P/'repaired_fused.onnx').read_bytes()).hexdigest(),first=S+30,last=E,notes='Both panels exactly same V9 frame, 6fps. No truth gating; map union fixed as previous video. Outputs are not FP counts.'));print('DONE',len(pred),flush=True)
if __name__=='__main__':main()
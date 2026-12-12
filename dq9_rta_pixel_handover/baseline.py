import pathlib, sys, json, time
import cv2, numpy as np
P=pathlib.Path(__file__).resolve().parent
R=P/'release/dq9_ocr_roi_refinement'; K=P/'original'
sys.path.insert(0,str(R))
from refine_roi import load_support, make_trace, boxes, SCALES, FEATURES, HEADS
from replay_ocr import Banks, st0, convert, advance, physical_policy, OUTPUTS
from verify_roi import state, detections, suppress
from map_ocr import MapOCR, MapRouter
_,_,_,_,Runtime=load_support(K)
cv2.setNumThreads(1)
def clip(a,i,step=1):
    return np.stack(a[[i-2*step,i-step,i],:,256:,::-1]).transpose(0,3,1,2).reshape(1,9,192,256).astype(np.float32)/255
def main():
    o=MapOCR(P/'game.nds',K/'mnt/data/dq9_dynamic_teacher/renderer',R/'dq9_map_list_jpn.csv',enc_snapshot=R/'enc_species_v1.0.1.txt')
    enc=Runtime(P/'generated/mnt/data/dq9_dynamic_teacher/encoder.onnx',2)
    banks=Banks(enc,[P/'backup/teacher/bank.npz']); ids=sorted(banks.rows); (v,z),_=banks.get(ids)
    model=Runtime(R/'refined.onnx',2); detector=Runtime(R/'refined_detector.onnx',2)
    env=json.loads((K/'mnt/data/dq9_size_debug/size_envelopes.json').read_text())
    rows=[]; t0=time.monotonic()
    for path in sorted((P/'clips').glob('*.raw'),key=lambda p:int(p.stem)):
        a=np.fromfile(path,np.uint8).reshape(-1,192,512,3); router=MapRouter(o); st=st0()
        for i,im in enumerate(a):
            route=router.update(im[:,:256],im[:,256:]); row=dict(t=int(path.stem)+i/5,segment=int(path.stem),i=i,route=route)
            if i>=2:
                x=clip(a,i); y=detector.run(dict(frames=x,threshold=np.array([.625],np.float32),**state()),['boxes','scores','valid']); row['roi']=suppress(detections(y))
                if int(path.stem) in (10,20,30,40,50,60):
                    y=model.run(dict(frames=x,threshold=np.array([-100],np.float32),**st,teacher_embedding=z,teacher_valid=v,candidate_ids=np.asarray(ids,np.int64)),OUTPUTS)
                    ds=physical_policy(convert(y,ids,nms=None),env);st=advance(st,y,ds);row['fused']=ds
            rows.append(row)
        print(path.stem, 'elapsed',round(time.monotonic()-t0,1),'roi',sum(len(r.get('roi',[])) for r in rows if r['segment']==int(path.stem)), 'ocr',sum(r['route']['ready'] for r in rows if r['segment']==int(path.stem)),flush=True)
        (P/'baseline.json').write_text(json.dumps(rows,ensure_ascii=False))
    model.close();detector.close();enc.close()
if __name__=='__main__':main()
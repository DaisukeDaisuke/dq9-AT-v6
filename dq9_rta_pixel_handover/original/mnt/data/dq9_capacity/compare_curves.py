"""Threshold sweep on fixed evaluation images, descriptive not calibration."""
import pathlib,json,time,numpy as np,cv2
import real_capacity as rc
import data,evaluate as ev
from ort_native import Runtime
OUT=pathlib.Path(__file__).parent
def main():
    cv2.setNumThreads(1);train,cal,grid,detail,fresh=rc.getrows();data.EXTRA=pathlib.Path('/tmp/dq9newclips');old=data.image
    def image(s,f):
        if s==185000:return cv2.imread(str(pathlib.Path('/tmp/dq9long')/f'monster-{s}'/'screenshots'/f'{max(2,f-s)}.ppm'))[192:,:,::-1].copy()
        return old(s,f)
    data.image=image;ev.image=image
    groups={'train': [r for r in train if r['objects']], 'cal':cal,'field98800':[r for r in grid if r['seq']==98800],'field200000':[r for r in fresh if r['seq']==200000],'negative':[r for r in grid if r['seq']==185000]+[r for r in fresh if r['seq'] in (125000,140000)]}
    paths=[pathlib.Path('/mnt/data/dq9_two_onnx/detect_track.onnx'),OUT/'real_96_1024.onnx',OUT/'real_256_2048.onnx'];res={}
    for p in paths:
        rt=Runtime(p,threads=2);d={};raw={}
        for rr in groups.values():
            for r in rr:
                key=(r['seq'],r['frame']);
                if key in d:continue
                a=ev.detect(rt,data.clip(*key),ev.state(),-100);d[key]=ev.boxes(a);raw[key]=[dict(box=[float(x),float(y),float(X-x),float(Y-y)],score=float(s),id=-1) for (x,y,X,Y),s in zip(a['boxes'],a['scores'])]
        rr=groups['field98800']+groups['field200000'];curves=[dict(threshold=float(t),**ev.metric(rr,d,float(t))) for t in np.arange(-.1,1.501,.0125)];res[p.stem]=dict(curve=curves,train_all_raw=ev.metric(groups['train'],raw),train_all=ev.metric(groups['train'],d),heldout_all_raw=ev.metric(rr,raw),heldout_all=ev.metric(rr,d),at_fp={str(b):max([v for v in curves if v['fp']<=b],key=lambda x:(x['tp'],-x['fp']),default=None) for b in (10,30,60,100,200)},at_tp={str(b):min([v for v in curves if v['tp']>=b],key=lambda x:(x['fp'],-x['tp']),default=None) for b in (2,5,8,10,12)})
        print(p.name,'raw',res[p.stem]['heldout_all_raw'],'at_fp',[(b,v and (v['tp'],v['fp'])) for b,v in res[p.stem]['at_fp'].items()],flush=True);rt.close()
    (OUT/'curve_metrics.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':main()
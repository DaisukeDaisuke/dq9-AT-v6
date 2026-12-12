"""Replay real V9 pixels with unchanged 768-dimensional encoder and live teachers.
The local-background variant changes teacher inputs, not learned class IDs.
"""
import repair as r
import sys,json,pathlib,time
from size_probe import np,cv2,Runtime
sys.path.insert(0,'/mnt/data/dq9_weight_diagnosis')
import correct as c
e=r.e;P=r.P;GATE=(.625,.11544733494520187)

def local_banks():
    _,_,rows=e.data.labels();bgs=e.data.training_backgrounds(rows,np.random.default_rng(482),128)
    w=c.weights(c.OLD);res={}
    for name in ('wollo','elafita'):
        p,t,_,v=c.layers(e.IDS[name],bgs);base=c.latent(c.rgbtensor(np.rint(p).astype(np.uint8)),w);delta=[]
        for j in range(3):
            d=np.zeros_like(t);d[...,j]=t[...,j];a=d.transpose(0,1,4,2,3).reshape(-1,9,24,24);delta.append(c.latent(a,w)-c.latent(np.zeros_like(a[:1]),w))
        res[name]=(base,delta,v)
    return res,w

def color(im,b):
    x,y,w,h=b;x0,y0,x1,y1=map(int,(x,y,x+w,y+h));pad=max(6,round(max(w,h)*.35));yy,xx=np.mgrid[max(0,y0-pad):min(192,y1+pad),max(0,x0-pad):min(256,x1+pad)];mask=(xx<x0)|(xx>=x1)|(yy<y0)|(yy>=y1);a=im[yy,xx][mask];return np.median(a,axis=0).astype(np.float32) if len(a) else np.array([80,100,80],np.float32)

def local_scores(im,d,q,bank,w,ids):
    p,t,v=bank;b=color(im,d['box']);z=p+sum(a*(b[j]/255) for j,a in enumerate(t));s,_,_=c.scores(c.latent(q[None],w),z,v,ids);return s[0]

def main():
    cv2.setNumThreads(1);B=e.banks();L,w=local_banks();rt=Runtime(P/'scale_complete_residual_fused.onnx',2);groups=json.loads((P/'scale_labels.json').read_text())['groups'];pred={};local={};raw={};t0=time.perf_counter()
    for rr in groups.values():
        for row in rr:
            s,f=row['seq'],row['frame'];name=e.map2(s,f);v,z=B[name];ims=r.clip(s,f);y=rt.run(dict(frames=e.rf.tensor(ims),threshold=np.array([-100],np.float32),**e.rf.st0(),teacher_embedding=z,teacher_valid=v,candidate_ids=np.array(e.IDS[name],np.int64)),e.rf.FULL+['roi_frames']);ds=[d for d in e.rf.convert(y) if e.rf.passgate(d,GATE)];pred[s,f]=e.physical_policy(ds);out=[]
            for d in ds:
                if name not in L:out.append(d);continue
                a=local_scores(ims[-1],d,y['roi_frames'][d['i']],L[name],w,e.IDS[name]);i=int(a.argmax());out.append(dict(d,species=e.IDS[name][i],similarity=float(a[i]),margin=float(np.sort(a)[-1]-np.sort(a)[-2]),candidate_scores=a.tolist()))
            local[s,f]=e.physical_policy(out)
    r.dump('local_teacher_metrics.json',{'fixed':e.metrics(groups,pred),'local':e.metrics(groups,local),'local_predictions':[dict(seq=s,frame=f,detections=v) for (s,f),v in local.items()]});print('local metrics',[(k,[(g,v['roi']['tp'],v['roi']['fp'],v['both']['tp']) for g,v in e.metrics(groups,p).items()]) for k,p in [('fixed',pred),('local',local)]],flush=True)
    print('fixture',local[195000,197070],local[195000,197350],flush=True)
    rt.close()
if __name__=='__main__':main()
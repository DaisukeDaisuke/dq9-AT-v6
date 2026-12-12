"""Closed-form real-to-ROM embedding residual; no fixed class logits.
Use only construction labels, choose ridge on calibration; test untouched labels.
Teacher vectors and IDs remain runtime inputs. The real query path has a separate
linear domain adapter, while the original 768d ROM encoder stays frozen.
"""
import repair as r
from size_probe import np,cv2,Runtime
from pathlib import Path
import json,sys
from scipy.linalg import solve
sys.path.insert(0,'/mnt/data/dq9_weight_diagnosis')
import analyze as c
import merge_adapter as m
P=r.P;e=r.e;GATE=(.625,.11544733494520187)
def scan(rt,B,rows):
    out=[]
    for row in rows:
        s,f=row['seq'],row['frame'];name=e.map2(s,f);v,z=B[name];y=rt.run(dict(frames=e.rf.tensor(r.clip(s,f)),threshold=np.array([-100],np.float32),**e.rf.st0(),teacher_embedding=z,teacher_valid=v,candidate_ids=np.array(e.IDS[name],np.int64)),e.rf.FULL+['roi_frames']);ds=e.rf.convert(y);q=c.unit(c.latent(y['roi_frames'],W));out.append((row,name,ds,q))
    return out
def fit_examples(rows,B):
    X=[];T=[];S=[];records=[]
    for row,name,ds,q in rows:
        v,z=B[name];ids=e.IDS[name]
        for obj in row['objects']:
            sid=obj[0]
            if sid not in ids:continue
            valid=[d for d in ds if e.iou(d['box'],obj[1:])>=.45]
            if not valid:continue
            for d in sorted(valid,key=lambda d:-e.iou(d['box'],obj[1:]))[:2]:
                x=q[d['i']];t=z[ids.index(sid)][v[ids.index(sid)]];target=t[np.argmax(t@x)];X.append(x);T.append(target);S.append(sid);records.append([row['seq'],row['frame'],sid,d['box'],float(target@x)])
    return np.array(X),np.array(T),np.array(S),records
def evaluate(rows,B,A):
    pred={}
    for row,name,ds,q in rows:
        v,z=B[name];ids=e.IDS[name];q=c.unit(q@A);out=[]
        for d in ds:
            if d['score']<GATE[0]:continue
            sim=np.where(v,z@q[d['i']],-2).max(1);i=int(sim.argmax());dd=dict(d,species=ids[i],similarity=float(sim[i]),margin=float(np.sort(sim)[-1]-np.sort(sim)[-2]));
            if e.rf.passgate(dd,GATE):out.append(dd)
        pred[row['seq'],row['frame']]=e.physical_policy(out)
    return pred
def main():
    global W
    cv2.setNumThreads(1);W=c.weights(c.OLD);B=e.banks();data=json.loads((P/'scale_labels.json').read_text());rt=Runtime(P/'scale_complete_residual_fused.onnx',2);tr=scan(rt,B,data['train']);cal=scan(rt,B,data['cal']);X,T,S,rec=fit_examples(tr,B);print('examples',len(X),np.unique(S,return_counts=True),flush=True);D=np.array([1/np.sum(S==s) for s in S],np.float32);D/=D.sum();I=np.eye(768,dtype=np.float32);G=X.T@(D[:,None]*X);R=X.T@(D[:,None]*(T-X));opts={};results=[]
    for ridge in (.0001,.0005,.002,.01,.05,1e9):
        A=I+solve(G+ridge*I,R,assume_a='pos');A=A.astype(np.float32);opts[ridge]=A;pr=evaluate(cal,B,A);score=e.metrics({'cal':data['cal']},pr)['cal'];results.append(dict(ridge=ridge,**score));print('cal',ridge,score['both'],flush=True)
    # Only calibration selects the adapter. Ties favor larger ridge.
    win=max(results,key=lambda x:(x['both']['f1'],x['both']['tp'],-x['both']['fp'],x['ridge']));A=opts[win['ridge']];test=scan(rt,B,sum(data['groups'].values(),[]));rt.close();before=evaluate(test,B,I);after=evaluate(test,B,A);m.DETECT=P/'scale_complete_residual_detector.onnx';m.HERE=P;m.export(adapter=A);(P/'fused_cached_teacher.onnx').replace(P/'repaired_fused.onnx');m.export(adapter=A,raw=True);(P/'fused_raw_teacher.onnx').replace(P/'repaired_raw_teacher.onnx');r.dump('species_adapter.json',dict(fit_count=len(X),species=np.unique(S,return_counts=True)[0].tolist(),calibration=results,selected=win,before=e.metrics(data['groups'],before),after=e.metrics(data['groups'],after),delta_norm=float(np.linalg.norm(A-I)),predictions=[dict(seq=s,frame=f,detections=v) for (s,f),v in after.items()],fit_examples=rec));print('FINAL',win['ridge'],[(k,v['roi']['tp'],v['roi']['fp'],v['both']['tp']) for k,v in e.metrics(data['groups'],after).items()]);print('FIXTURE',after[195000,197070],after[195000,197350],flush=True)
if __name__=='__main__':main()
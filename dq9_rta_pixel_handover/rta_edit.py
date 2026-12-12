"""Direct initializer-only residual repair. Whole segment holdout, zero gradients."""
import hashlib, json, pathlib, sys
import numpy as np
from scipy.linalg import solve
from baseline import P,R,K,Runtime,clip,make_trace,boxes,SCALES,FEATURES,HEADS,state,detections,suppress
from refine_roi import iou,edit,tensors,load_support

# Manual approximate visible rectangles in native lower-screen coordinates.
# (cx, cy, w, h, species); -1 = monster species not independently verified.
# Exclude clipped/ambiguous boundary observations, rather than label as negatives.
L={
20:{2:[(65,72,14,14,1)],3:[(41,72,14,14,1)],4:[(16,70,14,14,1)],5:[],6:[],7:[],9:[(219,174,18,19,1)],10:[(181,177,18,19,1)],11:[(150,176,18,19,1)],12:[(112,174,18,19,1)],13:[(76,172,18,19,1)],14:[(39,171,18,19,1)],17:[(228,135,23,43,-1)],18:[(189,140,23,44,-1)],19:[(158,140,24,44,-1)]},
30:{2:[(146,42,21,18,-1)],3:[(130,45,21,19,-1)],4:[(114,50,21,23,-1)],5:[(93,54,22,24,-1)],6:[(72,63,22,27,-1)],7:[(49,69,23,28,-1)],8:[(21,76,24,29,-1),(228,38,19,35,57)],10:[(198,26,18,34,57)],11:[(178,35,18,35,57)],12:[(159,43,19,35,57)],13:[(139,54,23,39,57)],14:[(122,64,25,40,57)],15:[(100,75,28,43,57)],16:[(77,83,28,44,57)],17:[(48,92,28,48,57)],18:[(15,102,28,48,57)]},
50:{2:[],4:[],6:[],8:[],10:[],12:[],13:[],15:[(226,97,15,16,1)],16:[(198,95,15,16,1)],17:[(176,92,15,15,1)],19:[(123,85,15,16,1)]},
40:{2:[],3:[],5:[(222,141,18,17,1)],6:[(194,149,18,18,1)],7:[(164,158,18,18,1)],8:[(132,168,19,19,1)],9:[(98,178,19,19,1)],11:[],12:[],13:[],14:[],15:[],16:[],17:[],18:[],19:[]},
60:{3:[],4:[],6:[(232,87,14,14,1)],7:[(205,87,14,14,1)],8:[(178,86,15,14,1)],9:[(152,84,14,14,1)],10:[(126,82,15,15,1)],11:[(100,79,14,14,1)],12:[(76,77,14,15,1)],13:[(58,71,14,13,1)],14:[(43,63,14,13,1)],15:[(30,55,13,13,1)],16:[(17,48,13,13,1)],18:[],19:[]}}
TRAIN=(20,30,50); TEST=(40,60)
def truth(t,i):
    return [[s,max(0,x-w/2),max(0,y-h/2),min(w,x+w/2),min(h,y+h/2)] for x,y,w,h,s in L[t][i]]
def read(t):return np.fromfile(P/f'clips/{t}.raw',np.uint8).reshape(-1,192,512,3)
def fit():
    a=make_trace(R/'refined.onnx',P/'trace.onnx',K); rt=Runtime(P/'trace.onnx',2)
    data={s:[] for s in SCALES}; debug=[]
    for t in TRAIN:
        im=read(t)
        for i in L[t]:
            y=rt.run({'frames':clip(im,i)},list(FEATURES)+list(HEADS))
            for s,feat,head in zip(SCALES,FEATURES,HEADS):
                h=y[head][0].transpose(1,2,0).reshape(-1,5); x=y[feat][0].transpose(1,2,0).reshape(len(h),-1)
                b=boxes(a['anchors'][a['anchors'][:,2]==s],h); sc=h[:,0]
                ov=np.array([iou(b,o[1:]) for o in truth(t,i)]).reshape(-1,len(b))
                maxov=ov.max(0) if len(ov) else np.zeros(len(b)); pos=[]
                for v in ov:
                    eligible=np.flatnonzero(v>=.30)
                    if len(eligible):
                        j=eligible[np.argmax(sc[eligible]+v[eligible])];pos.append(j)
                pos=np.unique(pos).astype(int); neg=np.flatnonzero(maxov<.06); neg=neg[np.argsort(-sc[neg])[:45]]
                sel=np.r_[pos,neg]; yy=np.r_[np.maximum(.79-sc[pos],0),np.minimum(.48-sc[neg],0)]
                # Avoid interpreting a weak overlap as certain negative, preserve existing positives.
                data[s].append((x[sel],yy,np.r_[np.ones(len(pos),bool),np.zeros(len(neg),bool)],sc[sel]))
                debug.append(dict(t=t,i=i,scale=s,best_iou=ov.max(1).tolist(),best_positive=[float(sc[v>=.3].max()) if (v>=.3).any() else None for v in ov],max_false=float(sc[neg].max()) if len(neg) else None))
        print('traced',t,flush=True)
    rt.close(); np.savez_compressed(P/'fit_data.npz',**{f'{s}_{k}':np.concatenate([v[j] for v in data[s]]) for s in SCALES for j,k in enumerate(('x','y','p','score'))});(P/'dense_debug.json').write_text(json.dumps(debug))
    (P/'labels.json').write_text(json.dumps({str(t):{str(i):truth(t,i) for i in L[t]} for t in L},indent=2))
def patch(lam=.001):
    fields,*_=load_support(K); a=tensors(next(v for k,v in fields((R/'refined.onnx').read_bytes()) if k==7),fields);d=np.load(P/'fit_data.npz'); changes={}; info={}
    for s in SCALES:
        x=d[f'{s}_x'];y=d[f'{s}_y'];p=d[f'{s}_p'];sc=d[f'{s}_score'];x=np.c_[x,np.ones(len(x))].astype(np.float64)
        w=np.where(p,.5/max(1,p.sum()),.5/max(1,(~p).sum())); w[(~p)&(sc>=.625)]*=4;w/=w.sum(); X=x*np.sqrt(w[:,None]);Y=y*np.sqrt(w)
        delta=solve(X.T@X+np.eye(x.shape[1])*lam,X.T@Y,assume_a='pos')
        W=a[f'k{s}_W'].copy(); B=a[f'k{s}_bias'].copy(); W[0,:,0,0]+=delta[:-1].astype(np.float32); B[0]+=np.float32(delta[-1]); changes[f'k{s}_W']=W; changes[f'k{s}_bias']=B
        info[s]=dict(positive=int(p.sum()),negative=int((~p).sum()),delta_l2=float(np.linalg.norm(delta)))
    np.savez(P/'patch.npz',**changes)
    for name in ('refined_detector.onnx','refined.onnx','refined_raw_teacher.onnx'):edit(R/name,P/('rta_'+name),changes,K)
    (P/'patch_info.json').write_text(json.dumps(dict(gradient_updates=0,lambda_=lam,scales=info),indent=2)); print(info,flush=True)
def evaluate(path,segments,output):
    rt=Runtime(path,2); records=[]
    for t in segments:
        im=read(t)
        for i in L[t]:
            y=rt.run(dict(frames=clip(im,i),threshold=np.array([.625],np.float32),**state()),['boxes','scores','valid']); ds=suppress(detections(y)); gt=truth(t,i); remaining=set(range(len(gt))); matches=[]
            for j,d in enumerate(ds):
                k=max(remaining,key=lambda k:iou(d['box'],gt[k][1:]),default=None)
                if k is not None and iou(d['box'],gt[k][1:])>=.3:remaining.remove(k);matches.append((j,k))
            records.append(dict(t=t,i=i,truth=gt,detections=ds,matches=matches,tp=len(matches),fp=len(ds)-len(matches),fn=len(remaining)))
    rt.close();(P/output).write_text(json.dumps(records,indent=2));print(output,{k:sum(r[k] for r in records) for k in ('tp','fp','fn')},flush=True)
if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='fit':fit()
    elif arg=='patch':patch(float(sys.argv[2]))
    elif arg=='base':evaluate(R/'refined_detector.onnx',TRAIN+TEST,'base_eval.json')
    elif arg=='new':evaluate(P/'rta_refined_detector.onnx',TRAIN+TEST,'new_eval.json')
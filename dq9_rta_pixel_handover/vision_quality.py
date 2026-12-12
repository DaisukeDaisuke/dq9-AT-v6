"""Direct zero-gradient candidate: separate presence and visible-box quality.

Historical builders and original ONNX are never modified. No time/map features.
The quality target is visible rectangle IoU, not a probability or mask.
"""
from pathlib import Path
import argparse, json, hashlib
import numpy as np
from scipy.linalg import solve
from baseline import P,K,Runtime,make_trace,boxes,clip,SCALES,FEATURES,HEADS,state,detections,suppress
from refine_roi import iou
from build_open import fields,names,pack_graph,write_graph,node,value

HOLD={15,55,180,325,750,1625,2120,2300}
LAMBDA=.02
ALPHA=.6

def visible(b):
    b=np.asarray(b,float)
    xy=np.maximum(b[:2],0)
    end=np.minimum(b[:2]+b[2:],[256,192])
    return np.r_[xy,np.maximum(0,end-xy)]

def labels():
    d=json.loads((P/'open_labels.json').read_text(encoding='utf-8'))
    rows=[('validation' if t in HOLD else 'fit',t,i,[visible(o[1:]) for o in gt]) for t,i,gt in d['dev']]
    rows += [('historical_holdout',t,i,[visible(o[1:]) for o in gt]) for t,i,gt in d['final_holdout']]
    rows += [('review',248.6,2,[np.array([190,106,24,42.])])]
    return rows

def read(t):
    return np.fromfile(P/f'clips/{t}.raw',np.uint8).reshape(-1,192,512,3)

def dense(rt,a,t,i):
    y=rt.run({'frames':clip(read(t),i)},list(FEATURES)+list(HEADS))
    for s,f,h in zip(SCALES,FEATURES,HEADS):
        h=y[h][0].transpose(1,2,0).reshape(-1,5)
        x=y[f][0].transpose(1,2,0).reshape(len(h),-1)
        yield s,x,h,boxes(a['anchors'][a['anchors'][:,2]==s],h)

def fit(a,rt,rows):
    data={s:[] for s in SCALES}
    for group,t,i,gt in rows:
        if group!='fit':continue
        for s,x,h,b in dense(rt,a,t,i):
            ov=np.array([iou(b,o) for o in gt]).reshape(-1,len(b))
            q=ov.max(0) if len(ov) else np.zeros(len(b))
            # Don't let score choose positive examples. Mine both competitors
            # and pure background; partial boxes have intermediate quality.
            good=np.flatnonzero(q>=.25)
            neg=np.flatnonzero(q<.02)
            neg=neg[np.argsort(-h[neg,0])[:24]]
            mid=np.flatnonzero((q>=.02)&(q<.25))
            mid=mid[np.argsort(-h[mid,0])[:12]]
            good=good[np.argsort(-q[good])[:24]]
            sel=np.r_[good,mid,neg]
            if not len(sel):continue
            xx=np.c_[x[sel],np.ones(len(sel))]
            qq=q[sel]
            # Separate existence target from quality. Low overlap is ambiguous,
            # not automatically background. Preserve old reliable positives.
            presence=np.where(qq>=.25,np.maximum(h[sel,0],.85),
                       np.where(qq<.02,np.minimum(h[sel,0],.30),np.clip(h[sel,0],.05,.65)))
            wp=np.where(qq>=.25,4.,np.where(qq<.02,1.,.5))
            wq=np.where(qq>=.25,4.,1.)
            data[s].append((xx,presence-h[sel,0],qq,wp,wq))
            # Within-object pair constraints: bias cancels. Quality should
            # reflect IoU difference even when the old score prefers a fragment.
            for v in ov:
                j=int(v.argmax())
                if v[j]<.25:continue
                bad=np.flatnonzero((v<v[j]-.12)&(q<.25)&(v>=.02))
                bad=bad[np.argsort(-h[bad,0])[:4]]
                if len(bad):
                    diff=np.c_[x[j]-x[bad],np.zeros(len(bad))]
                    data[s].append((diff,np.zeros(len(bad)),v[j]-v[bad],np.zeros(len(bad)),np.full(len(bad),4.)))
    out={}
    for s,parts in data.items():
        x,dp,q,wp,wq=(np.concatenate([r[k] for r in parts]) for k in range(5))
        def ridge(y,w):
            w=w/max(w.sum(),1)
            X=x*np.sqrt(w[:,None]); Y=y*np.sqrt(w)
            return solve(X.T@X+np.eye(x.shape[1])*LAMBDA,X.T@Y,assume_a='pos')
        dw=ridge(dp,wp)
        pw=np.r_[a[f'k{s}_W'][0,:,0,0],a[f'k{s}_bias'][0]]+dw
        qw=ridge(q,wq)
        out[f'{s}_W']=np.stack([pw[:-1],qw[:-1]]).astype(np.float32)[:,:,None,None]
        out[f'{s}_b']=np.array([pw[-1],qw[-1]],np.float32)
    return out

def export(src,dst,params):
    def transform(g):
        ns=[]; ini={'vq_alpha':np.array(ALPHA,np.float32),'vq_center':np.array(.5,np.float32),
                   'vq_lo':np.array(0.,np.float32),'vq_hi':np.array(1.,np.float32),
                   'vq_shape':np.array([-1,2],np.int64),'vq_pidx':np.array(0,np.int64),
                   'vq_qidx':np.array(1,np.int64)}
        for k,v in fields(g):
            if k!=1:continue
            inp,out=names(v)
            if out==['scores','top_index']:
                for s in SCALES:
                    prefix=f'vq{s}_'; feature=FEATURES[SCALES.index(s)]
                    ini[prefix+'W']=params[f'{s}_W'];ini[prefix+'b']=params[f'{s}_b']
                    ns.extend([node('Conv',[feature,prefix+'W',prefix+'b'],prefix+'out',kernel_shape=[1,1]),
                               node('Transpose',[prefix+'out'],prefix+'tr',perm=[0,2,3,1]),
                               node('Reshape',[prefix+'tr','vq_shape'],prefix+'flat')])
                ns.extend([node('Concat',[f'vq{s}_flat' for s in SCALES],'vq_dense',axis=0),
                           node('Gather',['vq_dense','vq_pidx'],'vq_presence_dense',axis=1),
                           node('Gather',['vq_dense','vq_qidx'],'vq_quality_raw',axis=1),
                           node('Clip',['vq_quality_raw','vq_lo','vq_hi'],'vq_quality_dense'),
                           node('Sub',['vq_quality_dense','vq_center'],'vq_quality_offset'),
                           node('Mul',['vq_quality_offset','vq_alpha'],'vq_quality_gain'),
                           node('Add',['vq_presence_dense','vq_quality_gain'],'vq_rank')])
                # Exact old TopK, change only its score input.
                from build_open import bs,vi
                v=b''.join(vi(j,x) if isinstance(x,int) else bs(j,b'vq_rank' if j==1 and x==b'v51' else x) for j,x in fields(v))
                ns.append(v)
                ns.extend([node('Gather',['vq_presence_dense','top_index'],'roi_presence',axis=0),
                           node('Gather',['vq_quality_dense','top_index'],'roi_quality',axis=0)])
            else:ns.append(v)
        return pack_graph(g,ns,ini,[value('roi_presence',[96]),value('roi_quality',[96])])
    write_graph(src,dst,transform)

def evaluate(rows,paths):
    result={}
    for name,path in paths.items():
        rt=Runtime(path,2); records=[]
        for group,t,i,gt in rows:
            if group=='fit':continue
            output=['boxes','scores','valid','top_index'] if False else ['boxes','scores','valid']
            if name=='quality': output+=['roi_presence','roi_quality']
            y=rt.run(dict(frames=clip(read(t),i),threshold=np.array([.625],np.float32),**state()),output)
            ds=suppress(detections(y))
            unmatched=set(range(len(gt))); matches=[]
            for j,b in enumerate(ds):
                k=max(unmatched,key=lambda k:iou(b['box'],gt[k]),default=None)
                if k is not None and iou(b['box'],gt[k])>=.3:
                    unmatched.remove(k);matches.append([j,k,float(iou(b['box'],gt[k]))])
            bb=y['boxes'].copy();bb[:,2:]-=bb[:,:2]
            top96=[float(iou(bb,o).max()) for o in gt]
            records.append(dict(group=group,t=t,i=i,gt=[o.tolist() for o in gt],detections=ds,
                                tp=len(matches),fp=len(ds)-len(matches),fn=len(unmatched),top96_best_iou=top96,matches=matches))
        rt.close()
        result[name]=records
        print(name,{g:{k:sum(r[k] for r in records if r['group']==g) for k in ('tp','fp','fn')} for g in ('validation','historical_holdout','review')},flush=True)
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--fit',action='store_true')
    args=parser.parse_args()
    rows=labels()
    if args.fit:
        a=make_trace(P/'rta_refined_detector.onnx',P/'vision_trace.onnx',K)
        rt=Runtime(P/'vision_trace.onnx',2)
        params=fit(a,rt,rows);rt.close()
        np.savez_compressed(P/'vision_quality_weights.npz',**params)
    else:params=dict(np.load(P/'vision_quality_weights.npz',allow_pickle=False))
    paths={'base':P/'rta_refined_detector.onnx','quality':P/'vision_quality_detector.onnx'}
    export(paths['base'],paths['quality'],params)
    export(P/'open_rta_refined.onnx',P/'vision_quality_open.onnx',params)
    export(P/'open_rta_refined_raw_teacher.onnx',P/'vision_quality_open_raw.onnx',params)
    if args.fit:
        result=evaluate(rows,paths)
        (P/'vision_quality_audit.json').write_text(json.dumps(dict(gradient_updates=0,alpha=ALPHA,lambda_=LAMBDA,
             holdout_groups=sorted(HOLD),results=result),indent=2),encoding='utf-8')
    print({n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in ('vision_quality_detector.onnx','vision_quality_open.onnx','vision_quality_open_raw.onnx')},flush=True)

if __name__=='__main__':main()
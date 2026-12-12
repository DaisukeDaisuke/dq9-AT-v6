"""Choose a conservative initializer-only residual on development segments only."""
from rta_edit import *
from scipy.linalg import solve
from itertools import product
def candidates():
    d=np.load(P/'fit_data.npz'); configs=[(p,l,g) for p,l,g in product((.025,.10,.25),(.005,.05,.25),(.5,1.))]; ds={s:[] for s in SCALES}
    for s in SCALES:
        xx=d[f'{s}_x'];p=d[f'{s}_p'];sc=d[f'{s}_score'];x=np.c_[xx,np.ones(len(xx))].astype(np.float64)
        for balance,lam,gain in configs:
            # Preserve good decisions; avoid forcing a non-discriminative small-scale head.
            w=np.where(p,balance/max(1,p.sum()),(1-balance)/max(1,(~p).sum())); w[(~p)&(sc>=.55)]*=6;w/=w.sum()
            y=np.where(p,np.maximum(.70-sc,0),np.minimum(.50-sc,0)); X=x*np.sqrt(w[:,None]);Y=y*np.sqrt(w)
            delta=solve(X.T@X+np.eye(x.shape[1])*lam,X.T@Y,assume_a='pos')*gain
            if s==16:delta[:]=0
            ds[s].append(delta.astype(np.float32))
    return configs,{s:np.stack(v,1) for s,v in ds.items()}
def metric(sc,b,gt):
    keep=[];rem=set(range(len(gt)));tp=0
    for j in np.argsort(-sc)[:96]:
        if sc[j]<.625:break
        if min(b[j,2:])<=0:continue
        if any(iou(b[j],b[k])>=.25 for k in keep):continue
        keep.append(j);k=max(rem,key=lambda k:iou(b[j],gt[k][1:]),default=None)
        if k is not None and iou(b[j],gt[k][1:])>=.3:rem.remove(k);tp+=1
    return np.array([tp,len(keep)-tp,len(rem)])
def main():
    configs,ds=candidates(); a=make_trace(R/'refined.onnx',P/'trace.onnx',K); rt=Runtime(P/'trace.onnx',2); stats=np.zeros((len(configs)+1,3),int); per={}
    for t in TRAIN:
        im=read(t); seg=np.zeros_like(stats)
        for i in L[t]:
            y=rt.run({'frames':clip(im,i)},list(FEATURES)+list(HEADS)+['v49']); h=y['v49']; b=boxes(a['anchors'],h); scores=[]
            for s,feat,head in zip(SCALES,FEATURES,HEADS):
                x=y[feat][0].transpose(1,2,0).reshape(-1,ds[s].shape[0]-1); sc=y[head][0,0].ravel(); scores.append(sc[:,None]+x@ds[s][:-1]+ds[s][-1])
            scores=np.c_[h[:,0],np.concatenate(scores,0)]; gt=truth(t,i)
            for j in range(scores.shape[1]):seg[j]+=metric(scores[:,j],b,gt)
        stats+=seg;per[t]=seg.tolist();print('dev',t,seg.tolist(),flush=True)
    rt.close(); f=2*stats[:,0]/np.maximum(1,2*stats[:,0]+stats[:,1]+stats[:,2]);print('configs',[(i,config,stats[i+1].tolist(),round(f[i+1],4)) for i,config in enumerate(configs)],flush=True)
    # Require at most baseline FP count; among those maximize true positives.
    eligible=[i for i in range(1,len(f)) if stats[i,1]<=stats[0,1]+2 and stats[i,0]>stats[0,0]]
    j=max(eligible,key=lambda i:f[i]) if eligible else 0
    if j==0: print('NO ACCEPTABLE PATCH',flush=True);return
    changes={}
    for s in SCALES:
        d=ds[s][:,j-1];W=a[f'k{s}_W'].copy();B=a[f'k{s}_bias'].copy();W[0,:,0,0]+=d[:-1];B[0]+=d[-1];changes[f'k{s}_W']=W;changes[f'k{s}_bias']=B
    for name in ('refined_detector.onnx','refined.onnx','refined_raw_teacher.onnx'):edit(R/name,P/('rta_'+name),changes,K)
    np.savez(P/'patch.npz',**changes);(P/'tune.json').write_text(json.dumps(dict(configs=configs,stats=stats.tolist(),per=per,selected=j,selected_config=configs[j-1],gradient_updates=0),indent=2));print('selected',j,stats[j],flush=True)
if __name__=='__main__':main()
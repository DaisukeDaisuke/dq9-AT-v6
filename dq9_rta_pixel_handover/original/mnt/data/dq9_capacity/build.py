"""Build two neural graphs directly by covariance eigendecomposition and ridge solves.
No autograd, optimizer, or previous hand-designed detector. Input labels are visual
annotations and rendered clips. The tracking ID bookkeeping is explicit ONNX logic.
"""
import pathlib,time,json,sys
import cv2,numpy as np
from data import *
from graph import Graph

OUT=pathlib.Path(__file__).parent; K=96

def basis(X,n,extra,rng):
    mu=X.mean(0);C=X-mu;cov=C.T@C/len(C);e,V=np.linalg.eigh(cov);idx=np.argsort(e)[-n:][::-1];A=V[:,idx]/np.sqrt(e[idx]+.0015);a=-mu@A;Z=X@A+a
    # Hidden directions are data-selected, whitened observations, not fitted with SGD.
    v=Z[rng.choice(len(Z),extra,replace=False)].T.copy();v/=np.maximum(np.linalg.norm(v,axis=0),1e-6)
    B=np.concatenate([np.eye(n,dtype=np.float32),-np.eye(n,dtype=np.float32),v],1);b=np.r_[np.zeros(2*n),np.full(extra,-.6)].astype(np.float32)
    H=np.maximum(Z@B+b,0);return A.astype(np.float32),a.astype(np.float32),B,b,H

def solve(H,Y,w,ridge=.008):
    Y=np.asarray(Y,np.float32);w=np.asarray(w,np.float32);w=w/w.sum();mean=w@H;ym=w@Y;X=H-mean;T=Y-ym;G=X.T@(X*w[:,None]);G.flat[::G.shape[0]+1]+=ridge;W=np.linalg.solve(G,X.T@(T*w[:,None]));return W.astype(np.float32),(ym-mean@W).astype(np.float32)

def detector_weights(X,Y,w,motion,rng):
    A,a,B,b,H=basis(X,128,384,rng);pos=Y[:,0]>0
    weights=w.copy();weights[pos]*=weights[~pos].sum()/weights[pos].sum();W0,c0=solve(H,Y[:,:1],weights,.006)
    W1,c1=solve(H[pos],Y[pos,1:5],w[pos],.008)
    sel=pos&motion;W2,c2=solve(H[sel],Y[sel,5:7],w[sel],.012)
    W=np.concatenate([W0,W1,W2],1);c=np.concatenate([c0,c1,c2]);return A,a,B,b,W,c,{'samples':len(X),'positive':int(pos.sum()),'motion':int(sel.sum()),'hidden':H.shape[1]}

def export_detector(params,path,rbf_temp=None):
    A,a,B,b,W,c=params;g=Graph('DQ9TemporalClassAgnosticDetectorTracker');op=g.op;C=g.constant
    g.c('A',A.T.reshape(A.shape[1],9,P,P));g.c('a',a);g.c('B',B.T[:,:,None,None]);g.c('b',b);g.c('W',W.T[:,:,None,None]);g.c('bias',c)
    scores=[];anchors=[]
    for k in SCALES:
        factor=k//P;v=op('AveragePool','frames',kernel_shape=[factor,factor],strides=[factor,factor]);v=op('Conv',v,'A','a',kernel_shape=[P,P],pads=[P//2]*4,strides=[P//4,P//4]);z=op('Conv',v,'B','b',kernel_shape=[1,1]);
        if rbf_temp is None:v=op('Relu',z)
        else:
            norm=op('ReduceSum',op('Mul',v,v),C(np.array([1],np.int64)),keepdims=1);v=op('Exp',op('Min',op('Sub',z,op('Div',norm,C(np.float32(rbf_temp)))),C(np.float32(0))))
        v=op('Conv',v,'W','bias',kernel_shape=[1,1]);scores.append(op('Reshape',op('Transpose',v,perm=[0,2,3,1]),C(np.array([-1,7],np.int64))))
        yy,xx=np.meshgrid(np.arange(0,192+1,(P//4)*factor),np.arange(0,256+1,(P//4)*factor),indexing='ij');anchors.extend(np.c_[xx.ravel(),yy.ravel(),np.full(xx.size,k)])
    y=op('Concat',*scores,axis=0);g.c('anchors',np.asarray(anchors,np.float32))
    def col(x,j):return op('Gather',x,C(np.array(j,np.int64)),axis=1)
    def uns(x,axis):return op('Unsqueeze',x,C(np.array([axis],np.int64)))
    def half(x):return op('Mul',x,C(np.float32(.5)))
    def add(x,y):return op('Add',x,y)
    def sub(x,y):return op('Sub',x,y)
    def mul(x,y):return op('Mul',x,y)
    def div(x,y):return op('Div',x,y)
    def square(x):return mul(x,x)
    def clamp(x,lo,hi):return op('Clip',x,C(np.float32(lo)),C(np.float32(hi)))
    op('TopK',col(y,0),C(np.array([K],np.int64)),out=('scores','top_index'),axis=0,largest=1,sorted=1)
    y=op('Gather',y,'top_index',axis=0);a=op('Gather','anchors','top_index',axis=0);s=col(a,2);cx=add(col(a,0),mul(col(y,1),s));cy=add(col(a,1),mul(col(y,2),s));w=mul(clamp(col(y,3),.15,1.4),s);h=mul(clamp(col(y,4),.15,1.4),s)
    x1=clamp(sub(cx,half(w)),0,256);y1=clamp(sub(cy,half(h)),0,192);x2=clamp(add(cx,half(w)),0,256);y2=clamp(add(cy,half(h)),0,192)
    op('Concat',*[uns(x,1) for x in (x1,y1,x2,y2)],out='boxes',axis=1)
    # Parallel NMS: suppress when a higher-ranked overlapping proposal exists.
    def overlap(a,b):return op('Max',C(np.float32(0)),sub(op('Min',uns(b,1),uns(b,0)),op('Max',uns(a,1),uns(a,0))))
    it=mul(overlap(x1,x2),overlap(y1,y2));area=mul(sub(x2,x1),sub(y2,y1));iou=div(it,op('Max',C(np.float32(1e-6)),sub(add(uns(area,1),uns(area,0)),it)))
    valid0=op('And',op('GreaterOrEqual','scores','threshold'),op('Greater',area,C(np.float32(9))))
    prior=np.arange(K)[None,:]<np.arange(K)[:,None];supp=op('And',op('And',op('Greater',iou,C(np.float32(.35))),C(prior)),uns(valid0,0));count=op('ReduceSum',op('Cast',supp,to=7),C(np.array([1],np.int64)),keepdims=0);valid=op('And',valid0,op('Equal',count,C(np.int64(0))),out='valid')
    # Reverse displacement is a learned regression head. State association and unique
    # integer-ID allocation are deterministic graph operations (not learned names).
    px=half(add(col('prev_boxes',0),col('prev_boxes',2)));py=half(add(col('prev_boxes',1),col('prev_boxes',3)))
    pw=op('Max',sub(col('prev_boxes',2),col('prev_boxes',0)),C(np.float32(4)));ph=op('Max',sub(col('prev_boxes',3),col('prev_boxes',1)),C(np.float32(4)))
    predx=add(cx,mul(col(y,5),s));predy=add(cy,mul(col(y,6),s))
    op('Concat',uns(predx,1),uns(predy,1),axis=1,out='predicted_previous_center')
    def pairdist(v,p,dim,pdim):return square(div(sub(uns(v,1),uns(p,0)),op('Max',op('Max',uns(dim,1),uns(pdim,0)),C(np.float32(8)))))
    dist=add(pairdist(predx,px,w,pw),pairdist(predy,py,h,ph));dist=add(dist,mul(C(np.float32(.25)),add(pairdist(w,pw,w,pw),pairdist(h,ph,h,ph))))
    allowed=op('And',uns(valid,1),uns(op('GreaterOrEqual','prev_ids',C(np.int64(0))),0));cost=op('Where',allowed,dist,C(np.float32(1e6)))
    j=op('ArgMin',cost,axis=1,keepdims=0);i=op('ArgMin',cost,axis=0,keepdims=0);idx=C(np.arange(K,dtype=np.int64));which=op('Concat',uns(idx,1),uns(j,1),axis=1);d=op('GatherND',cost,which)
    matched=op('And',op('Equal',op('Gather',i,j,axis=0),idx),op('Less',d,C(np.float32(.85))));ids=op('Where',matched,op('Gather','prev_ids',j,axis=0),add('next_id',idx));op('Where',valid,ids,C(np.int64(-1)),out='track_ids');op('Add','next_id',C(np.array([K],np.int64)),out='next_id_out')
    ins=[('frames',[1,9,192,256]),('prev_boxes',[K,4]),('prev_ids',[K],7),('next_id',[1],7),('threshold',[1])]
    outs=[('boxes',[K,4]),('scores',[K]),('valid',[K],9),('track_ids',[K],7),('next_id_out',[1],7),('predicted_previous_center',[K,2])]
    return g.save(path,ins,outs)

def species_weights(X,y,rng):
    classes,idx,count=np.unique(y,return_inverse=True,return_counts=True);A,a,B,b,H=basis(X,256,768,rng)
    target=np.eye(len(classes),dtype=np.float32)[idx];w=(1/count[idx]).astype(np.float32);W,c=solve(H,target,w,.0025);return (A,a,B,b,W,c,classes),{'samples':len(X),'classes':len(classes),'hidden':H.shape[1]}

def export_species(params,path):
    A,a,B,b,W,c,classes=params;g=Graph('DQ9TemporalROIClassifier');op=g.op
    for name,v in zip(('A','a','B','b','W','bias','species_ids'),params):g.c(name,v)
    x=op('Flatten',op('AveragePool','roi_frames',kernel_shape=[2,2],strides=[2,2]),axis=1);x=op('Add',op('MatMul',x,'A'),'a');x=op('Relu',op('Add',op('MatMul',x,'B'),'b'));op('Add',op('MatMul',x,'W'),'bias',out='species_scores');op('Gather','species_ids',op('ArgMax','species_scores',axis=1,keepdims=0),axis=0,out='species_id')
    return g.save(path,[('roi_frames',['batch',9,24,24])],[('species_scores',['batch',len(classes)]),('species_id',['batch'],7)])

def main():
    cv2.setNumThreads(1);rng=np.random.default_rng(20261211);t=time.perf_counter();grid,detail,rows=labels();meta=json.loads((ATLAS/'meta.json').read_text(encoding='utf-8'))
    (X,Y,w,motion,nreal),(U,v),preview=synthetic_data(rows,ATLAS,rng);seconds=time.perf_counter()-t;print('data',X.shape,U.shape,nreal,seconds,flush=True)
    # Preserve source label split and rendering errors, not ROM sprites in archive.
    montage=np.full((8*72,12*72,3),240,np.uint8)
    for i,(sid,p) in enumerate(preview[:96]):
        x=i%12*72;y=i//12*72;montage[y+15:y+63,x+9:x+57]=cv2.resize(p[-1,:,:,::-1],(48,48),interpolation=cv2.INTER_NEAREST);cv2.putText(montage,str(sid),(x+5,y+12),0,.38,(20,20,20),1)
    cv2.imwrite(str(OUT/'synthetic-review.jpg'),montage)
    t=time.perf_counter();*p,d=detector_weights(X,Y,w,motion,rng);d['solve_seconds']=time.perf_counter()-t;d['real_samples']=nreal;d.update(export_detector(p,OUT/'detect_track.onnx'));np.savez_compressed('/tmp/dq9detweights.npz',*p);print('detector',d,flush=True);del X,Y,w,motion,p
    t=time.perf_counter();p,s=species_weights(U,v,rng);s['solve_seconds']=time.perf_counter()-t;s.update(export_species(p,OUT/'species.onnx'));np.savez_compressed('/tmp/dq9speciesweights.npz',*p);print('species',s,flush=True)
    (OUT/'species_ids.json').write_text(json.dumps([{'id':int(i),'name':meta['classes'][str(i)]['name'],'stem':meta['classes'][str(i)]['stem']} for i in p[-1]],ensure_ascii=False,indent=2),encoding='utf-8');(OUT/'atlas_manifest.json').write_text(json.dumps(meta,ensure_ascii=False),encoding='utf-8')
    (OUT/'build_metrics.json').write_text(json.dumps(dict(detector=d,species=s,data_seconds=seconds,gradient_updates=0,gpu_seconds=0),indent=2),encoding='utf-8')

if __name__=='__main__':main()
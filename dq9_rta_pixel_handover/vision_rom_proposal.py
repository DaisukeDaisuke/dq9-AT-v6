"""ROM-rendered foreground proposals with an analytic background nuisance model.

This is an independent candidate generator, not a trusted species classifier.
No optimizer/gradient or real-frame fit; no timestamp or map-dependent rules.
The existing ROI and tracking remain untouched. The complete output is 96
xywh proposals in native pixels plus a relative appearance score and hint.
"""
import argparse, hashlib, json
from pathlib import Path
import cv2
import numpy as np
from baseline import P,K,Runtime
from build_open import bs,vi,node,tensor,value
from vision_quality import labels,read,iou

IDS=(1,4,7,20,23,30,32,43,56,57,63)
SCALES=(16,32,64)
TILE=16

def bank(atlas):
    meta=json.loads((atlas/'meta.json').read_text(encoding='utf-8'))
    U=[]; F=[]; E=[]; rect=[]; ids=[]
    for sid,cls in meta['classes'].items():
        for key in cls['clips'][::2]:
            with np.load(atlas/(key+'.npz'),allow_pickle=False) as z:
                raw=z['rgba'][2]
            x0,y0,w,h=cv2.boundingRect(raw[:,:,3])
            if min(w,h)<=0:continue
            raw=raw[y0:y0+h,x0:x0+w]
            scale=12/max(w,h);ww=max(1,round(w*scale));hh=max(1,round(h*scale))
            a=raw[:,:,3:4].astype(np.float32)/255
            rgb=raw[:,:,[2,1,0]].astype(np.float32)/255
            sm=cv2.resize(np.concatenate([rgb*a,a],2),(ww,hh),interpolation=cv2.INTER_AREA)
            c=np.zeros((16,16,4),np.float32)
            x=(16-ww)//2;y=(16-hh)//2;c[y:y+hh,x:x+ww]=sm
            u=(1-c[:,:,3]).reshape(-1);u/=np.linalg.norm(u)
            f=c[:,:,:3].transpose(2,0,1).reshape(3,-1)
            ff=f-(f@u)[:,None]*u[None]
            U.append(u);F.append(ff.reshape(-1));E.append(np.sum(ff**2))
            rect.append([x,y,ww,hh]);ids.append(int(sid))
    if not set(IDS)==set(ids):raise ValueError('ROM renderer did not cover requested species')
    return dict(U=np.array(U,np.float32),F=np.array(F,np.float32),E=np.array(E,np.float32),
                rect=np.array(rect,np.float32),ids=np.array(ids,np.int64))

def export(b,path):
    U,F,E,rect,ids=(b[k] for k in ('U','F','E','rect','ids'))
    n=len(ids)
    ini={'u':np.tile(U.reshape(n,1,16,16),(3,1,1,1)),
         'f':F.reshape(n,3,16,16),'energy':E.reshape(1,n,1,1),
         'one16':np.full((3,1,16,16),1/16,np.float32),
         'ones':np.ones((1,3,16,16),np.float32),'shape_u':np.array([3,n,-1],np.int64),
         'ax0':np.array([0],np.int64),'ax1':np.array([1],np.int64),
         'shape_flat':np.array([-1],np.int64),'low_gain':np.array(.5,np.float32),
         'high_gain':np.array(1.5,np.float32),'floor':np.array(.01,np.float32),
         'var_min':np.array(.7,np.float32),'minus1':np.array(-1,np.float32),
         'two':np.array(2,np.float32),'rect':rect,'ids':ids,'top96':np.array([96],np.int64)}
    ns=[];scores=[];boxes=[];hints=[]
    for s in SCALES:
        fac=s//16;pref=f's{s}_'
        def op(kind,args,suffix,**attrs):
            name=pref+suffix;ns.append(node(kind,args,name,**attrs));return name
        im=op('AveragePool',['frame'],'im',kernel_shape=[fac,fac],strides=[fac,fac])
        h=(192//fac-16)//4+1;w=(256//fac-16)//4+1
        shape=pref+'shape';ini[shape]=np.array([1,n,h,w],np.int64)
        nullshape=pref+'nullshape';ini[nullshape]=np.array([1,3,h,w],np.int64)
        conv=dict(kernel_shape=[16,16],strides=[4,4])
        bu=op('Conv',[im,'u'],'bu',group=3,**conv)
        bu2=op('Mul',[bu,bu],'bu2')
        bu3=op('Reshape',[bu2,'shape_u'],'bu3')
        bg=op('ReduceSum',[bu3,'ax0'],'bg',keepdims=0)
        bg=op('Reshape',[bg,shape],'bg4')
        z=op('Conv',[im,'one16'],'null_dot',group=3,**conv)
        z=op('Mul',[z,z],'null_sq')
        null=op('ReduceSum',[z,'ax1'],'null',keepdims=1)
        im2=op('Mul',[im,im],'im2')
        energy=op('Conv',[im2,'ones'],'image_energy',**conv)
        var=op('Sub',[energy,null],'var')
        dot=op('Conv',[im,'f'],'dot',**conv)
        gain=op('Div',[dot,'energy'],'gain0')
        gain=op('Clip',[gain,'low_gain','high_gain'],'gain')
        plus=op('Mul',[op('Mul',[gain,dot],'gd'),'two'],'plus')
        minus=op('Mul',[op('Mul',[gain,gain],'gain2'),'energy'],'minus')
        diff=op('Sub',[op('Add',[op('Sub',[bg,null],'bgdelta'),plus],'total'),minus],'diff')
        score=op('Div',[diff,op('Max',[var,'floor'],'var_safe')],'score0')
        score=op('Where',[op('GreaterOrEqual',[var,'var_min'],'var_valid'),score,'minus1'],'score')
        best=op('ReduceMax',[score],'best',axes=[1],keepdims=0)
        idx=op('ArgMax',[score],'idx',axis=1,keepdims=0)
        idx=op('Reshape',[idx,'shape_flat'],'idx_flat')
        sc=op('Reshape',[best,'shape_flat'],'best_flat')
        box=op('Gather',['rect',idx],'box',axis=0)
        coords=pref+'coords';factors=pref+'factor'
        yy,xx=np.mgrid[:h,:w]
        ini[coords]=np.c_[xx.ravel()*4,yy.ravel()*4,np.zeros(h*w),np.zeros(h*w)].astype(np.float32)
        ini[factors]=np.array(fac,np.float32)
        box=op('Mul',[op('Add',[box,coords],'shifted'),factors],'scaled')
        hint=op('Gather',['ids',idx],'hint',axis=0)
        scores.append(sc);boxes.append(box);hints.append(hint)
    ns.extend([node('Concat',scores,'all_scores',axis=0),node('Concat',boxes,'all_boxes',axis=0),node('Concat',hints,'all_hints',axis=0)])
    ns.append(bs(1,'all_scores')+bs(1,'top96')+bs(2,'scores')+bs(2,'selected')+bs(4,'TopK')+bs(5,bs(1,'axis')+vi(3,0)+vi(20,2)))
    ns.extend([node('Gather',['all_boxes','selected'],'boxes',axis=0),node('Gather',['all_hints','selected'],'species_hint',axis=0)])
    graph=b''.join(bs(1,x) for x in ns)+bs(2,'ROM foreground projection')
    graph+=b''.join(bs(5,tensor(k,v)) for k,v in ini.items())
    graph+=bs(11,value('frame',[1,3,192,256]))
    for k,d,dt in [('scores',[96],1),('boxes',[96,4],1),('species_hint',[96],7)]:graph+=bs(12,value(k,d,dt))
    path.write_bytes(vi(1,8)+bs(7,graph)+bs(8,vi(2,13)))

def evaluate(path):
    r=Runtime(path,2)
    rec=[]
    for group,t,i,gt in labels():
        if group=='fit':continue
        frame=read(t)[i,:,256:,::-1].transpose(2,0,1)[None].astype(np.float32)/255
        y=r.run({'frame':frame},['boxes','scores','species_hint'])
        bb=y['boxes'];sc=y['scores'];hi=y['species_hint']
        ov=np.array([iou(bb,b) for b in gt]).reshape(-1,len(bb))
        rec.append(dict(group=group,t=t,i=i,gt=[b.tolist() for b in gt],
                        best96=ov.max(1).tolist(),best32=ov[:,:32].max(1).tolist(),
                        best_boxes=[dict(box=bb[int(v.argmax())].tolist(),score=float(sc[int(v.argmax())]),
                                        species_hint=int(hi[int(v.argmax())]),rank=int(v.argmax())+1) for v in ov],
                        top_score=float(sc[0]),top_box=bb[0].tolist(),top_hint=int(hi[0]),
                        # Preserve score and IoU distribution for inspecting false proposals.
                        proposals=[dict(box=b.tolist(),score=float(s),species_hint=int(k)) for b,s,k in zip(bb,sc,hi)]))
    r.close()
    return rec

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--atlas',type=Path,default=P/'vision_atlas')
    ap.add_argument('--evaluate',action='store_true')
    ap.add_argument('--weights',type=Path)
    args=ap.parse_args()
    cv2.setNumThreads(1)
    b=dict(np.load(args.weights,allow_pickle=False)) if args.weights else bank(args.atlas)
    out=P/'vision_rom_proposal.onnx';export(b,out)
    if not args.weights:
        np.savez_compressed(P/'vision_rom_weights.npz',**b)
    sha=hashlib.sha256(out.read_bytes()).hexdigest()
    print('ONNX',sha,'views',len(b['ids']),flush=True)
    if args.evaluate:
        rec=evaluate(out)
        (P/'vision_rom_audit.json').write_text(json.dumps(dict(gradient_updates=0,model_sha256=sha,views=len(b['ids']),records=rec),indent=2),encoding='utf-8')
        for group in ('validation','historical_holdout','review'):
            rr=[q for q in rec if q['group']==group]; n=sum(len(q['gt']) for q in rr)
            print(group,'objects',n, {k:sum(x>=.3 for q in rr for x in q[k]) for k in ('best96','best32')},flush=True)
            if group=='review':print(rr[0]['best_boxes'],flush=True)

if __name__=='__main__':main()
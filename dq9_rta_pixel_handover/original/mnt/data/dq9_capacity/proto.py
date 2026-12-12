"""Compile a finite RGBA forward model to Gaussian profile likelihood ONNX.

No DQ9-specific features, labels, optimisation, or candidate detector in the
graph. The only per-object parameters are the renderer's RGBA output.
Input: float32 RGB NCHW crops, 24x24; object box occupies the middle 20x20.
The background is an unknown spatially constant RGB vector. The foreground
has the renderer's RGB, optionally multiplied by an unknown nonnegative gain.
This is a generic inverse observation model, not a JS/WGSL-to-ONNX compiler.
"""
import argparse, json, pathlib, time
import cv2
import numpy as np

SIZE=24
N=SIZE*SIZE

def bank(atlas):
    images=[]; ids=[]; names=[]
    for path in sorted(atlas.glob('*.png'),key=lambda p:(int(p.name.split('-')[0]),p.name)):
        rgba=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
        if rgba is None or rgba.ndim!=3 or rgba.shape[2]!=4:raise ValueError(path)
        a=rgba[:,:,3].astype(np.float32)/255
        f=rgba[:,:,2::-1].astype(np.float32)/255*a[:,:,None]
        af=cv2.resize(a,(20,20),interpolation=cv2.INTER_AREA)
        ff=cv2.resize(f,(20,20),interpolation=cv2.INTER_AREA)
        A=np.zeros((SIZE,SIZE),np.float32); F=np.zeros((SIZE,SIZE,3),np.float32)
        A[2:-2,2:-2]=af;F[2:-2,2:-2]=ff
        images.append((A,F));ids.append(int(path.name.split('-')[0]));names.append(path.name)
    if not images:raise ValueError('Empty RGBA atlas')
    a=np.stack([x[0] for x in images]).reshape(-1,N)
    f=np.stack([x[1] for x in images]).transpose(0,3,1,2).reshape(-1,3,N)
    # Orthogonal projection onto the background basis 1-alpha.
    u=1-a;u/=np.linalg.norm(u,axis=1)[:,None]
    fp=f-(f*u[:,None,:]).sum(2)[:,:,None]*u[:,None,:]
    energy=np.sum(fp**2,axis=(1,2));scale=np.sqrt(np.maximum(energy,1e-12))
    return dict(U=u.T.copy(),F=fp.reshape(-1,3*N).T.copy(),V=(fp/scale[:,None,None]).reshape(-1,3*N).T.copy(),E=energy,ids=np.array(ids),names=names)

def predict(p,b):
    rgb=p.reshape(-1,3,N);flat=rgb.reshape(-1,3*N)
    bg=np.sum((rgb@b['U'])**2,axis=1)
    null=np.sum(rgb.sum(2)**2/N,axis=1)[:,None]
    dot=flat@b['F'];var=flat@b['V']
    fixed=bg+2*dot-b['E']-null
    gain=bg+np.maximum(var,0)**2-null
    species=np.unique(b['ids'])
    return [np.stack([q[:,b['ids']==s].max(1) for s in species],1) for q in (fixed,gain)]

def var(n):
    n=int(n)&((1<<64)-1);b=bytearray()
    while n>127:b.append((n&127)|128);n>>=7
    b.append(n);return bytes(b)
def vi(i,n):return var(i<<3)+var(n)
def bs(i,s):
    if isinstance(s,str):s=s.encode('utf-8')
    return var((i<<3)|2)+var(len(s))+s
def tensor(name,a):
    a=np.asarray(a);dt=7 if a.dtype.kind in 'iu' else 1;a=np.asarray(a,dtype='<i8' if dt==7 else '<f4')
    return b''.join(vi(1,n) for n in a.shape)+vi(2,dt)+bs(8,name)+bs(9,a.tobytes())
def value(name,dims,dt=1):
    sh=b''.join(bs(1,bs(2,n) if isinstance(n,str) else vi(1,n)) for n in dims)
    return bs(1,name)+bs(2,bs(1,vi(1,dt)+bs(2,sh)))
def node(op,ins,out,**attrs):
    n=b''.join(bs(1,x) for x in ins)+bs(2,out)+bs(4,op)
    for k,v in attrs.items():
        a=bs(1,k)+(b''.join(vi(8,x) for x in v)+vi(20,7) if isinstance(v,(tuple,list)) else vi(3,v)+vi(20,2))
        n+=bs(5,a)
    return n

def export(b,path):
    species,counts=np.unique(b['ids'],return_counts=True);K=len(species);M=len(b['ids'])
    if len(set(counts))!=1:raise ValueError('This compact graph requires equal view counts per class')
    ini={'U':b['U'],'F':b['F'],'V':b['V'],'E':b['E'],'twice':np.array(2,np.float32),
         'U0':np.full((N,1),1/np.sqrt(N),np.float32),'shape_rgb':np.array([0,3,N]),
         'shape_cls':np.array([0,K,counts[0]]),'axis_channel':np.array([1]),'species_ids':species}
    ns=[]
    def n(op,ins,out,**attrs):ns.append(node(op,ins,out,**attrs));return out
    n('Reshape',['image','shape_rgb'],'rgb');n('Flatten',['image'],'flat',axis=1)
    n('MatMul',['rgb','U'],'bg');n('Mul',['bg','bg'],'bg2');n('ReduceSum',['bg2','axis_channel'],'bg_energy',keepdims=0)
    n('MatMul',['rgb','U0'],'null');n('Mul',['null','null'],'null2');n('ReduceSum',['null2','axis_channel'],'null_energy',keepdims=0)
    n('Sub',['bg_energy','null_energy'],'delta_bg')
    n('MatMul',['flat','F'],'fixed_dot');n('Mul',['fixed_dot','twice'],'fixed_twice');n('Sub',['fixed_twice','E'],'fixed_delta');n('Add',['delta_bg','fixed_delta'],'fixed_views')
    n('MatMul',['flat','V'],'gain_dot');n('Relu',['gain_dot'],'gain_positive');n('Mul',['gain_positive','gain_positive'],'gain_delta');n('Add',['delta_bg','gain_delta'],'gain_views')
    outs=[]
    for name in ('fixed','gain'):
        n('Reshape',[name+'_views','shape_cls'],name+'_classviews')
        n('ReduceMax',[name+'_classviews'],name+'_scores',axes=[2],keepdims=0)
        n('ArgMax',[name+'_scores'],name+'_index',axis=1,keepdims=0)
        n('Gather',['species_ids',name+'_index'],name+'_species',axis=0)
        n('ReduceMax',[name+'_scores'],name+'_score',axes=[1],keepdims=0)
        outs.extend([value(name+'_scores',['batch',K]),value(name+'_species',['batch'],7),value(name+'_score',['batch'])])
    graph=b''.join(bs(1,x) for x in ns)+bs(2,'RGBAForwardModelInverse')+b''.join(bs(5,tensor(k,v)) for k,v in ini.items())+bs(11,value('image',['batch',3,SIZE,SIZE]))+b''.join(bs(12,x) for x in outs)
    model=vi(1,8)+bs(2,'RGBA forward model compiler')+bs(7,graph)+bs(8,vi(2,13));path.write_bytes(model)
    import torch
    torch._C._check_onnx_proto(model)
    return dict(views=M,species=species.tolist(),size_bytes=len(model),nodes=len(ns),opset=13,validation='torch ONNX structural checker')

def crop(im,b):
    x,y,w,h=map(float,b)
    # A purely geometric resampling to the graph input convention.
    sx,sy=w/20,h/20
    mat=np.array([[sx,0,x-2*sx+(sx-1)*.5],[0,sy,y-2*sy+(sy-1)*.5]],np.float32)
    p=cv2.warpAffine(im,mat,(SIZE,SIZE),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
    return p[:,:,::-1].transpose(2,0,1).astype(np.float32)/255

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('atlas',type=pathlib.Path);p.add_argument('output',type=pathlib.Path);a=p.parse_args();t=time.perf_counter();b=bank(a.atlas);meta=export(b,a.output);meta['seconds']=time.perf_counter()-t;print(json.dumps(meta,indent=2));a.output.with_suffix('.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
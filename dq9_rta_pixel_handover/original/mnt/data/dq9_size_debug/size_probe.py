"""Pixel-only size diagnostic. ROM vertices + native natural scale, no RAM/Lua.
Ordinary field camera, ground-plane uncertainty envelope, NOT exact camera tracking.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import sys,pathlib,json,math,struct,collections,time
import numpy as np,cv2
P=pathlib.Path(__file__).resolve().parent;S=pathlib.Path('/mnt/data/dq9_dynamic_scale')
sys.path.insert(0,str(S))
from replay_fused import *
import replay_fused as rf
from prior_build import fields
from graph import Graph
from merge import load_detector
sys.path.insert(0,'/mnt/data/dq9_silhouette_probe')
from extract import extract
sys.path.insert(0,'/mnt/data/dq9_position_poc')
from rom_assets import nitro,script,blz,u32
ROM=pathlib.Path('/tmp/dq9research/game.nds');SID=sorted(set(sum(IDS.values(),[])+[3]))
def dump(name,x): (P/name).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

def physical():
    b=ROM.read_bytes();fs=nitro(b);get=lambda p:b[slice(*fs[p])]
    o,n=struct.unpack_from('<II',b,0x50);fat=u32(b,0x48)
    a=next(struct.unpack_from('<8I',b,i) for i in range(o,o+n,32) if u32(b,i)==17)
    start,end=struct.unpack_from('<II',b,fat+8*a[6]);ov=blz(b[start:end]);base=a[1]
    expected=[0xe59d0004,0xe59f109c,0xe1a02fc0,0xe0835190,0xe0233192,0xe2955b02,0xe2a30000,0xe1a01625,0xe1811a00,0xe1a00008,0xe1a02001,0xe1a03001]
    assert list(struct.unpack_from('<12I',ov,0x021a2d94-base))==expected
    scale=u32(ov,0x021a2e3c-base)/4096
    scales=collections.defaultdict(set)
    for op,v in script(get('data/prm/encfld.bin')):
        if op==103 and (v[0]>>12&7) and (sid:=v[0]&4095) in SID:scales[sid].add(float(v[1]) or 1.)
    print('scale',scale,'scales',dict(scales),flush=True)
    poses=collections.defaultdict(list);names={};unsupported=set()
    for sid,name,k,v,t,bb,pose in extract(str(ROM),set(SID),True):
        if pose.startswith('appear'):continue
        if bb:unsupported.add(sid)
        if not np.isfinite(v).all() or not len(v):continue
        if len(t):v=v[np.unique(t)]
        poses[sid].append(v*scale);names[sid]=name
    h0=0x7999/4096;d0=0xe000/4096;ang=(0xf000*0x47+0x800)>>12
    f=95.5/math.tan(ang/4096);s=h0/d0;q=math.sqrt(1-s*s)
    result={};bins=np.arange(0,193,4)
    for sid,ps in poses.items():
        mins=np.full((len(bins),2),np.inf);maxs=np.zeros((len(bins),2));n=0
        rawext=[np.ptp(v,axis=0).tolist() for v in ps]
        for v in ps:
            for yaw in np.arange(8)*np.pi/4:
                X=v[:,0]*np.cos(yaw)-v[:,2]*np.sin(yaw);Z=v[:,0]*np.sin(yaw)+v[:,2]*np.cos(yaw);Y=v[:,1]
                for H in np.linspace(h0-2,h0+4,4):
                    L=np.linspace(2,65,100)[:,None]+Z[None,:];d=q*L+s*(H-Y)
                    good=np.all(d>1,axis=1)
                    if not good.any():continue
                    d=d[good];L=L[good];u=f*X/d;vv=95.5+f*(q*(H-Y)-s*L)/d
                    w=np.ptp(u,axis=1);h=np.ptp(vv,axis=1);c=(vv.max(1)+vv.min(1))/2
                    for j,y in enumerate(bins):
                        sel=abs(c-y)<=8
                        if sel.any():mins[j]=np.minimum(mins[j],[w[sel].min(),h[sel].min()]);maxs[j]=np.maximum(maxs[j],[w[sel].max(),h[sel].max()])
                    n+=int(good.sum())
        valid=np.isfinite(mins).all(1);lower=np.where(valid,mins[:,1],0)
        if sid in unsupported or np.max(rawext)>12 or scales[sid]-{1.}:lower[:]=0
        result[sid]=dict(name=names[sid],pose_count=len(ps),billboard=sid in unsupported,world_bounds=rawext,projected_min_h=lower.tolist(),projected_min_w=np.where(valid,mins[:,0],0).tolist(),samples=n)
    dump('size_envelopes.json',dict(scale=scale,focal=f,camera_height=h0,camera_distance=d0,eye_height_range=[h0-2,h0+4],rows=bins.tolist(),models=result))
    print('envelopes',[(i,names[i],np.round(np.array(a['projected_min_h'])[[0,12,24,36,48]],1).tolist()) for i,a in result.items()],flush=True)

def export_trace():
    g=Graph('DetectorWithInternalOutputs');load_detector(g)
    return g.save(P/'trace.onnx',[('frames',[1,9,192,256]),('prev_boxes',[96,4]),('prev_ids',[96],7),('next_id',[1],7),('threshold',[1])],[('boxes',[96,4]),('scores',[96]),('valid',[96],9),('track_ids',[96],7),('next_id_out',[1],7),('top_index',[96],7),('v54',[96,7]),('v55',[96,3])])

def trace_weights():
    g=Graph('weights');load_detector(g);a=g.ini
    A=a['A'].reshape(96,-1);B=a['B'].reshape(-1,96);W=a['W'].reshape(7,-1);bias=a['bias'];print('weights',A.shape,B.shape,W.shape,'bias',bias,flush=True)
    for node in g.nodes:
        f=list(fields(node));op=next(v.decode() for k,v in f if k==4);ins=[v.decode() for k,v in f if k==1]
        if op=='Div' and ins[1] in a and np.asarray(a[ins[1]]).shape==():temp=float(a[ins[1]]);break
    rt=Runtime(P/'trace.onnx',2);res=[]
    old={(r['seq'],r['frame']):r['detections'] for r in json.loads((S/'fused_predictions.json').read_text())}
    for seq,f in [(98800,f) for f in [99100,99170,99270,99320,99390]]+[(195000,197360)]:
        ims=clip(seq,f);y=rt.run(dict(frames=rf.tensor(ims),threshold=np.array([.7173647905389468],np.float32),**ev.state()),['boxes','scores','valid','top_index','v54','v55'])
        for d in old[seq,f]:
            i=d['i'];cx,cy,k=map(int,y['v55'][i]);factor=k//16;x0=cx-k//2;y0=cy-k//2
            patch=np.zeros((3,k,k,3),np.float32);xa=max(0,x0);xb=min(256,x0+k);ya=max(0,y0);yb=min(192,y0+k)
            patch[:,ya-y0:yb-y0,xa-x0:xb-x0]=ims[:,ya:yb,xa:xb]/255.
            X=patch.reshape(3,16,factor,16,factor,3).mean((2,4)).transpose(0,3,1,2).reshape(-1)
            z=A@X+a['a'];r=np.exp(np.minimum(B@z+a['b']-np.sum(z*z)/temp,0));terms=W*r;pred=terms.sum(1)+bias
            err=float(np.max(abs(pred-y['v54'][i])));assert err<.002,(f,i,err,temp)
            idx=np.argsort(-abs(terms[0]))[:8]
            res.append(dict(seq=seq,frame=f,box=d['box'],species=d['species'],anchor=[cx,cy,k],raw=y['v54'][i].tolist(),bias=bias.tolist(),positive_score_sum=float(terms[0][terms[0]>0].sum()),negative_score_sum=float(terms[0][terms[0]<0].sum()),largest_terms=[dict(index=int(j),activation=float(r[j]),weight=float(W[0,j]),contribution=float(terms[0,j]),height_contribution=float(terms[4,j])) for j in idx],reconstruction_error=err))
    rt.close();dump('weight_trace.json',dict(temperature=temp,rows=res));print('trace',[(r['frame'],r['anchor'][2],round(r['raw'][0],3),round(r['raw'][4],3),round(r['box'][3],1)) for r in res],flush=True)

if __name__=='__main__':
    export_trace();trace_weights();physical()
"""Build original-format teacher NPZ from selected ROM species and backgrounds.

Uses the kit's selected-ID renderer. Subset rendering and alternative
backgrounds are not byte-identical to historical all-species banks.
"""
import argparse,json,pathlib,subprocess,sys
import cv2,numpy as np

def lit_paste(a,b,rng):
    h,w=a.shape[1:3];size=24;sc=rng.uniform(.74,.94)*size/max(h,w);sw=max(3,round(w*sc));sh=max(3,round(h*sc));center=np.array([12.,12.])+rng.uniform(-.025,.025,2)*size
    canvas=np.stack([cv2.resize(x,(size,size),interpolation=cv2.INTER_AREA) for x in b]);x=int(round(center[0]-sw/2));y=int(round(center[1]-sh/2));x0=max(x,0);y0=max(y,0);x1=min(x+sw,size);y1=min(y+sh,size)
    for j,im in enumerate(a):
        aa=im[:,:,3:4].astype(np.float32)/255;prem=np.concatenate([im[:,:,2::-1]*aa,aa],axis=2);sp=cv2.resize(prem,(sw,sh),interpolation=cv2.INTER_AREA)[y0-y:y1-y,x0-x:x1-x];p=canvas[j,y0:y1,x0:x1];p[:]=np.rint(np.clip(p*(1-sp[:,:,3:])+sp[:,:,:3],0,255)).astype(np.uint8)
    return canvas

def background_samples(frames,labels):
    from refine_roi import clip
    rows=json.loads(labels.read_text(encoding='utf-8'))['train'];rows=[r for r in rows if not r['objects']]
    if not rows:raise ValueError('No labelled negative background frames')
    rng=np.random.default_rng(482);out=[]
    for _ in range(128):
        row=rows[int(rng.integers(len(rows)))];a=(clip(frames,row['frame']).reshape(3,3,192,256).transpose(0,2,3,1)*255+.5).astype(np.uint8)
        k=int(rng.choice([24,32,48,64]));x=int(rng.integers(0,256-k));y=int(rng.integers(36,192-k))
        out.append(np.stack([cv2.resize(im[y:y+k,x:x+k],(32,32),interpolation=cv2.INTER_AREA) for im in a]))
    return np.stack(out)

def make(kit,rom,ids,backgrounds,out,cache):
    renderer=kit/'mnt/data/dq9_dynamic_teacher/renderer';sys.path.insert(0,str(kit/'mnt/data/dq9_lighting_nn'));import data
    cache.mkdir(parents=True,exist_ok=True);old,lit=cache/'unlit',cache/'lit'
    for target,script in [(old,'atlas.py'),(lit,'lighting.py')]:
        if not (target/'meta.json').exists():subprocess.run([sys.executable,str(renderer/script),str(rom),str(target),','.join(map(str,ids))],check=True)
    meta=json.loads((old/'meta.json').read_text(encoding='utf-8'));lm=json.loads((lit/'meta.json').read_text(encoding='utf-8'));ps=json.loads((lit/'profiles.json').read_text(encoding='utf-8'))['profiles'];rng=np.random.default_rng(482);allclips=[]
    missing=[i for i in ids if str(i) not in meta['classes'] or str(i) not in lm['classes']]
    if missing:raise ValueError(f'Missing ROM teacher species {missing}')
    for sid in ids:
        clips=[]
        for key in meta['classes'][str(sid)]['clips']:
            a=np.load(old/(key+'.npz'))['rgba'];p=lit/(key+'.npz');z=np.load(p) if p.exists() else None
            for j in range(2):
                b=backgrounds[int(rng.integers(len(backgrounds)))];clips.append(data.paste(a,b,rng,False)[0])
                if z is None:continue
                f=ps[int(z['profiles'][j])]['fog'];g=min(128,f['density'][int(z['depth'][j])])/128 if f and f['enabled'] and f['mode']==0 else 0
                l=z['rgba'][j];vis=l[:,:,:,3]>127;colors=l[:,:,:,:3][vis]
                if g<=.5 and len(colors) and np.std(colors,axis=0).mean()>=8:clips.append(lit_paste(l,b,rng))
            if z is not None:z.close()
        if not clips:raise ValueError(f'No views for {sid}')
        a=np.asarray(clips);allclips.append(a.transpose(0,1,4,2,3).reshape(-1,9,24,24))
    v=np.zeros((len(ids),max(map(len,allclips))),bool)
    for k,a in enumerate(allclips):v[k,:len(a)]=True
    np.savez_compressed(out,x=np.concatenate(allclips),valid=v,ids=np.array(ids,np.int64));print(json.dumps({'ids':ids,'views':v.sum(1).tolist(),'total':int(v.sum())}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('kit','rom','out','cache'):p.add_argument('--'+k,type=pathlib.Path,required=True)
    p.add_argument('--ids',required=True);p.add_argument('--backgrounds',type=pathlib.Path);p.add_argument('--frames',type=pathlib.Path);p.add_argument('--labels',type=pathlib.Path);a=p.parse_args();ids=sorted(set(map(int,a.ids.split(','))))
    b=np.load(a.backgrounds,allow_pickle=False) if a.backgrounds else background_samples(a.frames,a.labels)
    if b.dtype!=np.uint8 or b.ndim!=5 or b.shape[1:]!=(3,32,32,3):raise ValueError('Expected uint8 [N,3,32,32,3] RGB backgrounds')
    make(a.kit.resolve(),a.rom.resolve(),ids,b,a.out,a.cache)
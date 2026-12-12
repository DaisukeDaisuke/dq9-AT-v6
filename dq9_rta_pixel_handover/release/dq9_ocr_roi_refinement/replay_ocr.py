"""Pixel-only dynamic candidate routing for repaired_fused.onnx.

The teacher NPZ contract is identical to the original reconstruction kit.
No fixed map intervals. No runtime emulator memory. Missing teachers are
reported, never silently removed from the candidate universe.
"""
import argparse,json,pathlib,sys
import cv2,numpy as np
from map_ocr import MapOCR,MapRouter
from refine_roi import load_support
from verify_roi import state,suppress

OUTPUTS=['boxes','scores','valid','track_ids','next_id_out','candidate_scores','species_id','best_score']

class Banks:
    def __init__(self,encoder,paths):
        self.rows={};self.cache={};self.encoder=encoder
        for p in paths:self.add(p)
    def add(self,p):
        with np.load(p,allow_pickle=False) as a:
            ids,v,x=a['ids'],a['valid'],a['x']
            if v.dtype!=np.bool_ or v.ndim!=2 or ids.shape!=(v.shape[0],) or len(set(map(int,ids)))!=len(ids) or x.dtype!=np.uint8 or x.shape!=(int(v.sum()),9,24,24):raise ValueError(f'Invalid teacher bank {p}')
            start=0
            for sid,n in zip(ids,v.sum(1)):
                n=int(n);row=x[start:start+n];start+=n
                if n:
                    self.rows.setdefault(int(sid),[]).append(row);self.cache.pop(int(sid),None)
    def get(self,ids):
        missing=[i for i in ids if i not in self.rows]
        if missing:return None,missing
        for i in ids:
            if i in self.cache:continue
            a=np.concatenate(self.rows[i]);self.cache[i]=np.concatenate([self.encoder.run({'roi_frames':a[k:k+128].astype(np.float32)/255},['embedding'])['embedding'] for k in range(0,len(a),128)])
        z=[self.cache[i] for i in ids];v=np.zeros((len(z),max(map(len,z))),bool);e=np.zeros((*v.shape,z[0].shape[1]),np.float32)
        for k,a in enumerate(z):v[k,:len(a)]=True;e[k,:len(a)]=a
        return (v,e),[]

def st0(next_id=1):
    s=state();s['next_id']=np.array([next_id],np.int64)
    return dict(**s,prev2_boxes=np.zeros((96,4),np.float32),prev2_ids=np.full(96,-1,np.int64))

def convert(y,ids,score=.625,similarity=.11544733494520187,nms=.25):
    ds=[]
    for i in np.flatnonzero(y['valid']&(y['scores']>=score)&(y['best_score']>=similarity)):
        x,z,X,Z=map(float,y['boxes'][i]);sid=int(y['species_id'][i]);a=np.sort(y['candidate_scores'][i])
        if X<=x or Z<=z or sid not in ids:continue
        ds.append(dict(box=[x,z,X-x,Z-z],score=float(y['scores'][i]),similarity=float(y['best_score'][i]),margin=float(a[-1]-a[-2]) if len(a)>1 else None,species=sid,id=int(y['track_ids'][i]),i=int(i)))
    return suppress(ds,nms) if nms is not None else ds

def advance(st,y,ds):
    ids=np.full(96,-1,np.int64)
    for d in ds:ids[d['i']]=d['id']
    return dict(prev2_boxes=st['prev_boxes'],prev2_ids=st['prev_ids'],prev_boxes=y['boxes'],prev_ids=ids,next_id=y['next_id_out'])

def physical_policy(ds,envelope,nms=.25):
    """Preserve the kit's ordinary-camera size/containment policy, optionally
    suppress additional overlap. Not a proof of visibility under occlusion.
    V4 camera constants: func_020a27cc, 0x7999 / 0xe000 / 0xf000.
    """
    valid=[]
    for d in ds:
        x,y,w,h=d['box'];m=envelope['models'].get(str(d['species'])) if envelope else None
        cutoff=max(0.,.85*float(np.interp(y+h/2,envelope['rows'],m['projected_min_h']))-1.5) if m and min(x,y,256-x-w,192-y-h)>=2 else 0.
        d['size_cutoff']=cutoff
        if h>=cutoff:valid.append(d)
    def area(d):return d['box'][2]*d['box'][3]
    def intersection(a,b):
        x,y,w,h=a['box'];X,Y,W,H=b['box'];return max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y))
    valid=[a for a in valid if not any(b is not a and area(a)<.5*area(b) and intersection(a,b)>=.9*area(a) and b['score']>=a['score'] for b in valid)]
    return suppress(valid,nms) if nms is not None else valid

def run(a):
    _,_,_,_,Runtime=load_support(a.kit);cv2.setNumThreads(1)
    o=MapOCR(a.rom,a.kit/'mnt/data/dq9_dynamic_teacher/renderer',a.map_csv,a.enc_json,a.enc_snapshot);router=MapRouter(o)
    envpath=a.size_envelopes or a.kit/'mnt/data/dq9_size_debug/size_envelopes.json'
    envelope=None if a.no_size_gate else json.loads(envpath.read_text(encoding='utf-8'))
    if envelope is not None and (abs(envelope['camera_height']-0x7999/4096)>1e-8 or abs(envelope['camera_distance']-0xe000/4096)>1e-8):raise ValueError('Unexpected camera envelope')
    if not a.ocr_only:
        if not a.model or not a.encoder:raise ValueError('--model and --encoder required')
        encoder=Runtime(a.encoder,2);model=Runtime(a.model,2);banks=Banks(encoder,a.bank)
    else:encoder=model=None
    if a.auto_bank_cache and not a.backgrounds:raise ValueError('--auto-bank-cache requires --backgrounds')
    backgrounds=np.load(a.backgrounds,allow_pickle=False) if a.auto_bank_cache else None
    if backgrounds is not None and (backgrounds.dtype!=np.uint8 or backgrounds.ndim!=5 or backgrounds.shape[1:]!=(3,32,32,3) or not len(backgrounds)):raise ValueError('Invalid RGB background clips')
    failed={};st=st0();ims=[];last=None;rows=[];current=None
    try:
        for p in sorted(a.frames.glob('frame-*.ppm'),key=lambda p:int(p.stem.split('-')[1])):
            f=int(p.stem.split('-')[1]);im=cv2.imread(str(p))
            if im is None or im.shape!=(384,256,3):raise ValueError(f'Invalid native frame {p}')
            if last is None or f-last!=10:router=MapRouter(o);ims=[];st=st0(int(st['next_id'][0]));current=None
            last=f;route=router.update(im[:192],im[192:]);ids=route['species_ids'];key=(route['name'],tuple(ids)) if route['ready'] else None
            if key!=current or not route['ready']:ims=[];st=st0(int(st['next_id'][0]));current=key
            row=dict(frame=f,**route,detections=[],status='map-unresolved' if not route['ready'] else 'warmup')
            if route['ready']:
                if a.ocr_only:row['status']='ocr-only'
                else:
                    bank,missing=banks.get(ids)
                    if missing and a.auto_bank_cache:
                        from make_bank import make
                        import hashlib
                        # The cache key binds the ROM/background content and species set.
                        # A different map can reuse existing species but never stale images.
                        if 'cache_base' not in locals():cache_base=hashlib.sha256(a.rom.read_bytes()+backgrounds.tobytes()).hexdigest()[:20]
                        mk=tuple(missing);folder=a.auto_bank_cache/cache_base/('-'.join(map(str,mk)));folder.mkdir(parents=True,exist_ok=True);p=folder/'bank.npz'
                        if mk not in failed:
                            try:
                                if not p.exists():make(a.kit.resolve(),a.rom.resolve(),list(mk),backgrounds,p,folder/'atlas')
                                banks.add(p);bank,missing=banks.get(ids)
                            except Exception as ex:failed[mk]=str(ex)
                        if mk in failed:row['teacher_error']=failed[mk]
                    if missing:row.update(status='missing-teachers',missing_species=missing);ims=[]
                    else:
                        ims.append(im[192:,:,::-1].copy());ims=ims[-3:]
                        if len(ims)==3:
                            v,z=bank;t=np.stack(ims).transpose(0,3,1,2).reshape(1,9,192,256).astype(np.float32)/255
                            y=model.run(dict(frames=t,threshold=np.array([-100],np.float32),**st,teacher_embedding=z,teacher_valid=v,candidate_ids=np.asarray(ids,np.int64)),OUTPUTS)
                            ds=physical_policy(convert(y,ids,nms=None),envelope,nms=None if a.no_nms else .25);st=advance(st,y,ds);row.update(status='inferred',detections=ds)
            rows.append(row)
    finally:
        if model:model.close();encoder.close()
    a.out.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    actual={tid:ids for ts in o.rom_tables.values() for tid,ids in ts.items()}
    print(json.dumps(dict(frames=len(rows),ocr_templates=len(o.templates),source=o.enc_source,approved_tables=len(o.enc or {}),mismatches=[k for k,v in (o.enc or {}).items() if actual.get(k)!=v],status_counts={s:sum(r['status']==s for r in rows) for s in sorted({r['status'] for r in rows})}),ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('kit','rom','map-csv','frames','out'):p.add_argument('--'+k,type=pathlib.Path,required=True)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--enc-json',type=pathlib.Path);g.add_argument('--enc-snapshot',type=pathlib.Path)
    for k in ('model','encoder'):p.add_argument('--'+k,type=pathlib.Path)
    p.add_argument('--bank',type=pathlib.Path,action='append',default=[]);p.add_argument('--ocr-only',action='store_true');p.add_argument('--no-nms',action='store_true');p.add_argument('--no-size-gate',action='store_true');p.add_argument('--size-envelopes',type=pathlib.Path);p.add_argument('--auto-bank-cache',type=pathlib.Path);p.add_argument('--backgrounds',type=pathlib.Path);run(p.parse_args())
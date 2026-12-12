"""RTA-only pixel adapter: ROM-initialized OCR/arrow assets and causal evidence.

No runtime ROM rendering, RAM, AT, gradient or fabricated hidden detections.
The detector receives unmodified RGB pixels; the arrow mask is metadata, not
an inpainting or global blue-pixel deletion. All coordinates native DS pixels.
"""
import pathlib, sys, struct, json
from collections import deque
import cv2, numpy as np
from scipy.optimize import linear_sum_assignment
from baseline import P,R,K,Runtime,clip,OUTPUTS
from map_ocr import MapOCR,MapRouter,panel,trim
from replay_ocr import Banks,st0,convert,advance,physical_policy
from verify_roi import state
from open_decode import OPEN_OUTPUTS,decode_open,decode_unclassified_roi

class RtaOCR(MapOCR):
    def read(self,upper):
        p=panel(upper)
        if p is None:return {'name':None,'reason':'no-map-panel'}
        # Downsampled capture: opaque text is often only 150–200 in min(RGB).
        # Keep original geometric panel and ambiguity safeguards; native path unchanged.
        q=trim((p.min(2)>130).astype(np.uint8))
        if q is None:return {'name':None,'reason':'no-text'}
        q=q.astype(np.float32); n=float(q.sum());pad=np.pad(q,((4,4),(8,8))); scores={}
        for name,w,h,sp,t in self.templates:
            if abs(t.shape[1]-q.shape[1])>6 or abs(t.shape[0]-q.shape[0])>3:continue
            overlap=float(cv2.matchTemplate(pad,t,cv2.TM_CCORR).max());err=max(0.,(n+float(t.sum())-2*overlap)/max(n,float(t.sum()),1))
            scores[name]=min(scores.get(name,2.),err)
        ranks=sorted(scores.items(),key=lambda p:p[1])
        if not ranks:return {'name':None,'reason':'no-template'}
        name,e=ranks[0]; margin=ranks[1][1]-e if len(ranks)>1 else 1.
        if e>.25 or margin<.08:return {'name':None,'reason':'ambiguous','best':name,'error':e,'margin':margin}
        return {'name':name,'reason':'matched','error':e,'margin':margin,'zone_ids':sorted(self.names[name])}

def load_arrow_assets(rom,renderer):
    # SPRSprite::LoadFromSPR, TextureFileData, TexturePieceFileData (v4).
    sys.path.insert(0,str(renderer)); from rom_assets import nitro
    raw=pathlib.Path(rom).read_bytes(); fs=nitro(raw); result={}
    for k in range(4):
        name=f'data/ani/arrow{k}.spr'; b=raw[slice(*fs[name])]; n,fmt=struct.unpack_from('<HH',b); off=4; textures=[]
        if fmt!=3:raise ValueError('Expected 4bpp arrow')
        for _ in range(n):
            w,h,count=struct.unpack_from('<HHI',b,off);off+=8; im=np.zeros((h,w),np.uint8)
            for _ in range(count):
                x,y,lw,lh=struct.unpack_from('<HHHH',b,off);off+=8;pw,ph=8<<lw,8<<lh;size=pw*ph//2
                packed=np.frombuffer(b[off:off+size],np.uint8);off+=size
                im[y:y+ph,x:x+pw]=np.stack((packed&15,packed>>4),-1).reshape(ph,pw)
            textures.append(im)
        count,=struct.unpack_from('<I',b,off);off+=4
        if count!=16:raise ValueError('Expected 16-color arrow palette')
        c=np.frombuffer(b[off:off+count*2],'<u2'); rgb=np.stack([(c>>(5*j))&31 for j in range(3)],1);rgb=((rgb<<3)|(rgb>>2)).astype(np.uint8)
        used=np.unique(np.concatenate([x.ravel() for x in textures])); used=used[used!=0]
        result[name]=dict(textures=textures,palette=rgb,used=used)
    return result

class ArrowMask:
    def __init__(self,assets):
        pal=np.concatenate([a['palette'][a['used']] for a in assets.values()]).astype(np.int16)
        self.blue=np.unique(pal[(pal[:,2]>180)&(pal[:,2]-pal[:,0]>95)&(pal[:,1]-pal[:,0]>40)],axis=0)
        if not len(self.blue):raise ValueError('No blue arrow texture colors')
    def __call__(self,bgr):
        rgb=bgr[:,:,::-1].astype(np.int16);r,g,b=rgb.transpose(2,0,1)
        # Codec-tolerant palette proximity plus hue direction. Geometry, not
        # the mere presence of blue, is required for a positive arrow mask.
        near=np.zeros(bgr.shape[:2],np.uint8)
        for p in self.blue:
            lo=np.maximum(0,p-63).astype(np.uint8);hi=np.minimum(255,p+63).astype(np.uint8)
            near|=cv2.inRange(bgr,lo[::-1].copy(),hi[::-1].copy())
        color=((near!=0)&(b-r>62)&(g-r>25)&(b>130)).astype(np.uint8)
        joined=cv2.morphologyEx(color,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        n,lab,stats,_=cv2.connectedComponentsWithStats(joined,8); best=None
        for j in range(1,n):
            yy,xx=np.where((lab==j)&(color!=0)); pts=np.c_[xx,yy].astype(np.float32)
            if len(pts)<35:continue
            mu=pts.mean(0); _,_,v=np.linalg.svd(pts-mu,full_matrices=False); axis=v[0]; along=(pts-mu)@axis; across=(pts-mu)@v[1]
            length=float(np.ptp(along)); width=float(np.ptp(across)); line=np.mean(np.abs(across)<4.5)
            if not(24<=length<=170 and width<=22 and length/max(width,1)>2.2 and line>.65):continue
            # The game's camera keeps touch origin near the central actor, but
            # no assumption about arrow direction or monster color is made.
            ends=[mu+axis*along.min(),mu+axis*along.max()]
            if min(np.linalg.norm(p-np.array([128,112])) for p in ends)>36:continue
            quality=length*line
            if best is None or quality>best[0]:best=(quality,j,length,width)
        if best is None:return np.zeros(bgr.shape[:2],bool),None
        _,j,length,width=best;mask=cv2.dilate((lab==j).astype(np.uint8),np.ones((3,3),np.uint8))!=0
        return mask,dict(length=length,width=width,pixels=int(mask.sum()))

def center(b):return np.asarray(b[:2])+np.asarray(b[2:])/2
def motion(prev,cur,tracks,prev_arrow):
    g0=cv2.cvtColor(prev,cv2.COLOR_BGR2GRAY);g1=cv2.cvtColor(cur,cv2.COLOR_BGR2GRAY)
    mask=np.full(g0.shape,255,np.uint8);mask[prev_arrow]=0;mask[:35,210:]=0
    mask[70:135,75:155]=0 # exclude camera-following actors from global flow
    pts=cv2.goodFeaturesToTrack(g0,160,.012,5,mask=mask)
    shift=np.zeros(2,np.float32); good=0
    if pts is not None and len(pts)>=8:
        q,ok,_=cv2.calcOpticalFlowPyrLK(g0,g1,pts,None,winSize=(21,21),maxLevel=3)
        back,ok2,_=cv2.calcOpticalFlowPyrLK(g1,g0,q,None,winSize=(21,21),maxLevel=3)
        valid=(ok.ravel()!=0)&(ok2.ravel()!=0)&(np.linalg.norm((pts-back).reshape(-1,2),axis=1)<1.5)
        if valid.sum()>=8:
            d=(q-pts).reshape(-1,2)[valid];shift=np.median(d,0);good=int(valid.sum())
    out=[]
    for t in tracks:
        x,y,w,h=t['box']; local=np.zeros_like(mask);x0=max(0,int(x));y0=max(0,int(y));x1=min(256,int(x+w+1));y1=min(192,int(y+h+1));local[y0:y1,x0:x1]=255;local[prev_arrow]=0
        pts=cv2.goodFeaturesToTrack(g0,24,.015,2,mask=local); delta=shift
        if pts is not None and len(pts)>=3:
            q,ok,_=cv2.calcOpticalFlowPyrLK(g0,g1,pts,None,winSize=(15,15),maxLevel=3)
            back,ok2,_=cv2.calcOpticalFlowPyrLK(g1,g0,q,None,winSize=(15,15),maxLevel=3)
            valid=(ok.ravel()!=0)&(ok2.ravel()!=0)&(np.linalg.norm((pts-back).reshape(-1,2),axis=1)<1.5)
            if valid.sum()>=3:
                d=(q-pts).reshape(-1,2)[valid];med=np.median(d,0)
                if np.median(np.linalg.norm(d-med,axis=1))<5 and np.linalg.norm(med-shift)<30:delta=med
        out.append(center(t['box'])+delta)
    return out,good

class TemporalEvidence:
    """Consecutive visible observations only; no gap filling and no forced ID.

    Independently preserve tentative single observations; support is metadata.
    A causal confirmed output is deliberately delayed until a second observation.
    """
    def __init__(self):self.tracks=[];self.last=None;self.mask=None;self.next=1
    def update(self,im,mask,ds,ids):
        targets,flow=motion(self.last,im,self.tracks,self.mask) if self.last is not None else ([],0)
        cost=np.full((len(self.tracks),len(ds)),1e6)
        for i,(old,p) in enumerate(zip(self.tracks,targets)):
            for j,d in enumerate(ds):
                a=np.asarray(old['box'][2:]);b=np.asarray(d['box'][2:]); ratio=np.abs(np.log(np.maximum(b,1)/np.maximum(a,1))).max()
                dist=float(np.linalg.norm(center(d['box'])-p));gate=max(9,min(28,6+.40*max(*a,*b)))
                if dist<=gate and ratio<.75:cost[i,j]=dist/gate+.25*ratio
        assignments={}
        if cost.size:
            ii,jj=linear_sum_assignment(cost)
            for i,j in zip(ii,jj):
                if cost[i,j]>=1e5:continue
                # Ambiguous competing matches do not propagate identity.
                rivals=np.r_[np.delete(cost[i],j),np.delete(cost[:,j],i)]
                if len(rivals) and rivals.min()-cost[i,j]<.15:continue
                assignments[int(j)]=self.tracks[i]
        new=[];out=[]
        for j,d in enumerate(ds):
            old=assignments.get(j); hist=deque(old['history'] if old else (),maxlen=3)
            scores=np.asarray(d['candidate_scores']); hist.append((scores,float(d['unknown_score']),int(d['species'])))
            avg=np.mean([h[0] for h in hist],axis=0);rank=np.argsort(-avg);margin=float(avg[rank[0]]-avg[rank[1]]) if len(rank)>1 else 1.
            floor=float(np.mean([h[1] for h in hist]))
            aggregate=int(ids[rank[0]]) if avg[rank[0]]>floor and margin>=.025 and int(ids[rank[0]])==int(d['species']) else None
            ident=old['id'] if old else self.next
            if old is None:self.next+=1
            # Arrow intersection is an occlusion hint, not evidence against the monster.
            x,y,w,h=d['box'];m=mask[max(0,int(y)):min(192,int(np.ceil(y+h))),max(0,int(x)):min(256,int(np.ceil(x+w)))]
            occluded=float(m.mean()) if m.size else 0.
            result=dict(d,temporal_id=ident,support=len(hist),aggregate_species=aggregate,aggregate_margin=margin,arrow_overlap=occluded,flow_features=flow)
            new.append(dict(id=ident,box=d['box'],history=hist));out.append(result)
        self.tracks=new;self.last=im.copy();self.mask=mask.copy();return out

def infer_segment(a,model,bank,ids,router,arrow,envelope,model_threshold=.625,detector=None,debug_unknown=False):
    st=st0();temporal=TemporalEvidence();current=None;ims=[];rows=[]
    for i,im in enumerate(a):
        upper,lower=im[:,:256],im[:,256:];route=router.update(upper,lower); mask,ainfo=arrow(lower)
        key=(route['name'],tuple(route['species_ids']),tuple(route.get('zone_ids',())),tuple(route.get('table_ids',()))) if route['ready'] else None
        if key!=current or route.get('reset',False):st=st0();temporal=TemporalEvidence();ims=[];current=key
        row=dict(i=i,route=route,arrow=ainfo,detections=[],status=('settlement' if route.get('settlement') else route.get('state','map-unresolved')) if key is None else 'warmup')
        if key is not None:
            active_ids=list(key[1]);active_bank=bank;missing=[]
            ims.append(lower[:,:,::-1].copy());ims=ims[-3:]
            if isinstance(bank,Banks):
                active_bank,missing=bank.get(active_ids)
            elif tuple(ids)!=key[1]:missing=active_ids
            if missing:
                row.update(status='missing-teachers',missing_species=missing)
                st=st0();temporal=TemporalEvidence()
                if detector is not None and len(ims)==3:
                    x=np.stack(ims).transpose(0,3,1,2).reshape(1,9,192,256).astype(np.float32)/255
                    y=detector.run(dict(frames=x,threshold=np.array([model_threshold],np.float32),**state()),['boxes','scores','valid'])
                    unclassified=decode_unclassified_roi(y,model_threshold)
                    row['unknown_count']=len(unclassified)
                    if debug_unknown:row['roi_unknown']=unclassified
                rows.append(row);continue
            if len(ims)==3:
                v,z=active_bank;x=np.stack(ims).transpose(0,3,1,2).reshape(1,9,192,256).astype(np.float32)/255
                active_model=model(key[0]) if callable(model) else model
                y=active_model.run(dict(frames=x,threshold=np.array([model_threshold],np.float32),**st,teacher_embedding=z,teacher_valid=v,candidate_ids=np.asarray(active_ids,np.int64)),OUTPUTS+OPEN_OUTPUTS)
                ds,unknown=decode_open(y,active_ids,model_threshold)
                ds=physical_policy(ds,envelope);st=advance(st,y,ds)
                row['unknown_count']=len(unknown)
                if debug_unknown:row['roi_unknown']=unknown
                row['detections']=temporal.update(lower,mask,ds,active_ids);row['status']='inferred'
        rows.append(row)
    return rows
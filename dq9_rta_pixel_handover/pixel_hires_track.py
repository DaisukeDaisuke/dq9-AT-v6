"""Diagnostic: compare ROM detail on the same native pixels; one actor per path.

Uses saved *automatic* candidate geometry, never labels or species_hint.
Not a detector rerun or calibrated AT evidence. No gradients.
"""
import argparse
import json
from pathlib import Path
import sys
import subprocess
import numpy as np
import cv2
from pixel_evidence import background
from rta_adapter import ArrowMask, load_arrow_assets

P=Path(__file__).resolve().parent

def render_atlas(rom, out, size):
    sys.path.insert(0,str(P/'original/mnt/data/dq9_dynamic_teacher/renderer'))
    import atlas
    original=atlas.raster_clip
    atlas.raster_clip=lambda poses,mats,yaw,pitch: original(poses,mats,yaw,pitch,size=size)
    atlas.main(str(rom),out,{1,4,7,20,23,30,32,43,56,57,63})

def bank(path):
    meta=json.loads((path/'meta.json').read_text(encoding='utf-8'))
    out=[]
    for sid,cls in sorted(meta['classes'].items(),key=lambda t:int(t[0])):
        for key in cls['clips'][::2]:
            with np.load(path/(key+'.npz'),allow_pickle=False) as z:
                raw=z['rgba'][2]
            x,y,w,h=cv2.boundingRect(raw[:,:,3])
            raw=raw[y:y+h,x:x+w].astype(np.float32)/255
            raw[:,:,:3]*=raw[:,:,3:4] # renderer outputs BGR(A); premultiply once
            low=cv2.resize(raw,(max(1,round(12*w/max(w,h))),max(1,round(12*h/max(w,h)))),interpolation=cv2.INTER_AREA)
            out.append((int(sid),key,raw,low))
    return out

def sized(bank, side, detail):
    # All hypotheses have the same square support; alpha zero outside silhouette.
    a=[]
    for sid,key,high,low in bank:
        raw=high if detail=='high' else low
        h,w=raw.shape[:2]; q=cv2.resize(raw,(max(1,round(side*w/max(w,h))),max(1,round(side*h/max(w,h)))),interpolation=cv2.INTER_AREA if side<max(h,w) else cv2.INTER_LINEAR)
        im=np.zeros((side,side,4),np.float32)
        y=(side-q.shape[0])//2;x=(side-q.shape[1])//2
        im[y:y+q.shape[0],x:x+q.shape[1]]=q
        a.append(im)
    return np.stack(a)

def score_frame(frames,i,boxes,bank,detail,arrow,local_screen=False):
    bg=background(frames,i)
    if bg is None:return None
    b,w,s,meta=bg;w=w*(~arrow)
    x=frames[i].astype(np.float32)/255
    # Same full-screen X,B,S,W for every proposal; no candidate-dependent denominator.
    mass=float(w.sum()*3)
    if mass==0:return None
    backgrounds=[b,s]
    if local_screen:
        # Fixed camera-following actor and UI regions from rta_adapter.motion.
        # This is an alternative explanation, not a central enemy veto.
        region=np.zeros(w.shape,np.float32)
        region[70:135,75:155]=1
        region[:35,210:]=1
        region=cv2.GaussianBlur(region,(17,17),4)[:,:,None]
        backgrounds.append(b*(1-region)+s*region)
    e0=[float(np.sum(w[:,:,None]*(x-l)**2)) for l in backgrounds]
    base=min(e0); ids=np.array([t[0] for t in bank])
    cache={};out=[]
    for box in boxes:
        xx,yy,ww,hh=map(float,box)
        side=max(4,min(96,round(max(ww,hh))))
        # Integer placement, identical low/high; no hidden ground truth.
        x0=round(xx+ww/2-side/2);y0=round(yy+hh/2-side/2)
        l,t=max(0,x0),max(0,y0);r,d=min(256,x0+side),min(192,y0+side)
        if l>=r or t>=d:
            out.append({});continue
        if side not in cache:cache[side]=sized(bank,side,detail)
        full=cache[side]; p=full[:,t-y0:d-y0,l-x0:r-x0]
        a=p[:,:,:,3:4];c=p[:,:,:,:3]
        W=w[t:d,l:r,None];X=x[t:d,l:r]
        support=(W*a).sum((1,2,3))/np.maximum(full[:,:,:,3].sum((1,2)),1e-6)
        # .4 at 16x16 normalized to native area; same for both banks.
        lam=.4*(side/12)**2
        best=np.full(len(bank),-np.inf)
        for k,base_image in enumerate(backgrounds):
            L=base_image[t:d,l:r]
            Y=X-(1-a)*L
            g=np.clip(((W*c*Y).sum((1,2,3))+lam)/((W*c*c).sum((1,2,3))+lam),.65,1.35)
            resid=((Y-g[:,None,None,None]*c)**2*W).sum((1,2,3))+lam*(g-1)**2
            delta=float(np.sum(W*(X-L)**2))-resid
            best=np.maximum(best,(base-e0[k]+delta)/mass)
        best[support<.45]=-np.inf
        scores={}
        for sid in sorted(set(ids.tolist())):
            q=best[ids==sid]
            if np.isfinite(q).any():
                # Report max pose, not a calibrated probability.
                scores[str(sid)]=float(q.max())
        out.append(scores)
    return dict(scores=out,background=meta,weight=mass)

def dp(rows, species, penalty=.00008):
    """Constant-velocity, one-actor path. No candidate index/species_hint prior.

    Rows must be ordered and have nonempty alternatives. A missing observation
    is not fabricated; this diagnostic returns None for unsupported rows.
    Coordinates are screen pixels, not world XZ. Second-order motion cost.
    """
    if len(rows)<3:return None
    positions=[]; values=[]; indices=[]
    for row in rows:
        idx=[j for j,s in enumerate(row['scores']) if str(species) in s]
        if not idx:return None
        # keep all finite candidates, no score-only truncation
        boxes=np.asarray([row['boxes'][j] for j in idx])
        positions.append(np.c_[boxes[:,:2]+boxes[:,2:]/2,np.log(np.maximum(1,boxes[:,2:]).prod(1))])
        values.append(np.array([row['scores'][j][str(species)] for j in idx]))
        indices.append(idx)
    p,q=positions[:2]
    dt=rows[1]['seconds']-rows[0]['seconds']
    if dt<=0:return None
    # Penalty on scale change only for first edge; camera may move rapidly.
    v=values[0][:,None]+values[1][None,:]-penalty*abs(p[:,None,2]-q[None,:,2])
    back=[]
    for t in range(2,len(rows)):
        p,q,r=positions[t-2:t+1]
        dt1=rows[t-1]['seconds']-rows[t-2]['seconds'];dt2=rows[t]['seconds']-rows[t-1]['seconds']
        predicted=q[None,:,:2]+(q[None,:,:2]-p[:,None,:2])*dt2/dt1
        err=np.linalg.norm(predicted[:,:,None,:]-r[None,None,:,:2],axis=-1)/32
        cost=penalty*(err**2+abs(q[None,:,None,2]-r[None,None,:,2]))
        z=v[:,:,None]-cost+values[t][None,None,:]
        back.append(np.argmax(z,axis=0));v=z.max(axis=0)
    u,j=np.unravel_index(np.argmax(v),v.shape);chain=[j,u]
    for b in reversed(back):chain.append(int(b[chain[-1],chain[-2]]))
    chain=chain[::-1]
    return dict(species=species,score=float(v.max()),indices=[indices[t][k] for t,k in enumerate(chain)])

def camera_shifts(im,arrow):
    # Same global-flow region and forward/backward check as rta_adapter.motion.
    out=[np.zeros(2)]; quality=[]
    for a,b in zip(im[:-1],im[1:]):
        g0=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY);g1=cv2.cvtColor(b,cv2.COLOR_BGR2GRAY)
        m=np.full(g0.shape,255,np.uint8);m[70:135,75:155]=0;m[:35,210:]=0
        mask,_=arrow(a);m[mask]=0
        pts=cv2.goodFeaturesToTrack(g0,160,.012,5,mask=m)
        if pts is None or len(pts)<8:
            out.append(out[-1]);quality.append(0);continue
        q,ok,_=cv2.calcOpticalFlowPyrLK(g0,g1,pts,None,winSize=(21,21),maxLevel=3)
        if q is None:
            out.append(out[-1]);quality.append(0);continue
        bk,ok2,_=cv2.calcOpticalFlowPyrLK(g1,g0,q,None,winSize=(21,21),maxLevel=3)
        if bk is None:
            out.append(out[-1]);quality.append(0);continue
        good=(ok.ravel()!=0)&(ok2.ravel()!=0)&(np.linalg.norm((pts-bk).reshape(-1,2),axis=1)<1.5)
        d=(q-pts).reshape(-1,2)[good]
        if len(d)>=8:
            out.append(out[-1]+np.median(d,axis=0));quality.append(len(d))
        else:
            out.append(out[-1]);quality.append(0)
    return np.asarray(out),quality

def size_prune(rows,env):
    # Existing physical_policy floor; only for alternative full-body paths.
    # All unpruned scores remain in the result, including unknown/partial.
    out=[]
    for row in rows:
        scores=[]
        for box,s in zip(row['boxes'],row['scores']):
            x,y,w,h=box;sc={}
            for sid,z in s.items():
                m=env['models'].get(sid)
                cutoff=max(0,.85*float(np.interp(y+h/2,env['rows'],m['projected_min_h']))-1.5) if m and min(x,y,256-x-w,192-y-h)>=2 else 0
                if h>=cutoff:sc[sid]=z
            scores.append(sc)
        out.append(dict(row,scores=scores))
    return out

def rank_paths(rows,teachers):
    return sorted([p for sid in sorted({t[0] for t in teachers}) if (p:=dp(rows,sid)) is not None],key=lambda q:-q['score'])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--atlas',type=Path,required=True);ap.add_argument('--render',action='store_true')
    ap.add_argument('--rom',type=Path,default=P/'game.nds');ap.add_argument('--out',type=Path,default=P/'hires_track_result.json')
    ap.add_argument('--local-screen',action='store_true',help='add a common screen-following actor/UI null model')
    ap.add_argument('--video',type=Path,help='original or valid prefix MKV; extract the two audit windows')
    ap.add_argument('--raw-dir',type=Path,default=P,help='directory with prefix-55.raw and prefix-247.6.raw if --video omitted')
    a=ap.parse_args()
    if a.render:render_atlas(a.rom,a.atlas,96)
    teachers=bank(a.atlas)
    arrow=ArrowMask(load_arrow_assets(a.rom,P/'original/mnt/data/dq9_dynamic_teacher/renderer'))
    env=json.loads((P/'original/mnt/data/dq9_size_debug/size_envelopes.json').read_text(encoding='utf-8'))
    results={}
    for start,source,ix in [(55,'pixel_audit.jsonl',[12,14,16]),(247.6,'pixel_review_context.jsonl',[6,7,8])]:
        if a.video is not None:
            raw=subprocess.check_output(['ffmpeg','-v','error','-ss',str(start),'-i',str(a.video),'-t','4','-vf','fps=5,scale=512:192:flags=area','-pix_fmt','bgr24','-f','rawvideo','-threads','2','-'])
            im=np.frombuffer(raw,np.uint8).reshape(-1,192,512,3)[:,:,256:]
        else:
            im=np.fromfile(a.raw_dir/f'prefix-{start}.raw',np.uint8).reshape(-1,192,512,3)[:,:,256:]
        shift,quality=camera_shifts(im,arrow)
        rows=[json.loads(l) for l in (P/source).read_text(encoding='utf-8').splitlines()]
        rows=[q for q in rows if q['t']==start and q['i'] in ix]
        # Only saved auto proposals and route metadata; labels not used.
        output={}
        for detail in ('low','high'):
            obs=[]
            for row in rows:
                boxes=[q['box'] for q in row['pixel_candidates']]
                mask,_=arrow(im[row['i']])
                v=score_frame(im,row['i'],boxes,teachers,detail,mask,a.local_screen)
                if v is not None:obs.append(dict(seconds=row['seconds'],boxes=boxes,i=row['i'],**v))
                print(start,detail,row['i'],'ok' if v else 'no-background',flush=True)
            # All teacher species compete; no forced route / hint.
            shifted=[]
            for row in obs:
                boxes=np.asarray(row['boxes']).copy();boxes[:,:2]-=shift[row['i']]
                shifted.append(dict(row,boxes=boxes.tolist()))
            # If motion support fails in the window, do not claim compensation.
            motion_paths=rank_paths(shifted,teachers) if quality and min(quality)>=8 else []
            output[detail]=dict(frames=obs,paths=rank_paths(obs,teachers),size_paths=rank_paths(size_prune(obs,env),teachers),motion_paths=motion_paths,flow_features=quality)
        results[str(start)]=output
    a.out.write_text(json.dumps(dict(gradient_updates=0,teacher_count=len(teachers),local_screen=a.local_screen,pixel_new_observations=[],results=results),ensure_ascii=False,allow_nan=False),encoding='utf-8')

if __name__=='__main__':main()
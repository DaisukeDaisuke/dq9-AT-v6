"""Frozen original proposals; additional image-only statistics computed on winning masks."""
import argparse, json, pathlib, time, concurrent.futures
import numpy as np, cv2
from . import baseline as b
cv2.setNumThreads(1)
BANK=None
ROOT=None

def prep(m):
    inside=m.astype(bool)
    er=cv2.erode(m,np.ones((3,3),np.uint8)).astype(bool)
    edge=inside&~er
    # nearest outside pixel per contour pixel (Euclidean, deterministic)
    iy,ix=np.where(edge);oy,ox=np.where(~inside)
    nn=((iy[:,None]-oy)**2+(ix[:,None]-ox)**2).argmin(axis=1)
    ey,ex=oy[nn],ox[nn]
    dy,dx=ey-iy,ex-ix
    # pair one pixel inward and outward along normal where valid
    py=np.clip(iy-dy,0,m.shape[0]-1);px=np.clip(ix-dx,0,m.shape[1]-1)
    valid=inside[py,px];py=np.where(valid,py,iy);px=np.where(valid,px,ix)
    fy=np.clip(ey+dy,0,m.shape[0]-1);fx=np.clip(ex+dx,0,m.shape[1]-1)
    ring=(cv2.dilate(m,np.ones((5,5),np.uint8))>0)&~inside
    cy,cx=np.argwhere(inside).mean(axis=0)
    sector=(np.floor((np.arctan2(iy-cy,ix-cx)+np.pi)/(2*np.pi)*8).astype(int))%8
    return inside,ring,iy,ix,ey,ex,py,px,fy,fx,sector

def initialize(root,teacher):
    global BANK,ROOT
    ROOT=root; BANK=[(s,a,m,w,prep(m)) for s,a,m,w in b.templates(teacher,True)]

def added(im,r):
    _,_,m,_,p=BANK[r['template']]
    inside,ring,iy,ix,ey,ex,py,px,fy,fx,sector=p
    x,y,w,h=r['bbox'];a=im[y-3:y+h+3,x-3:x+w+3].astype(np.float32)
    bg=a[ring];med=np.median(bg,axis=0);mad=np.median(np.linalg.norm(bg-med,axis=1))
    d=np.linalg.norm(a-med,axis=2);fg=d>max(12.,2.5*mad)
    # Signed RGB pair, compared with nearby background variation, not a teacher RGB.
    dv=a[py,px]-a[ey,ex];mag=np.linalg.norm(dv,axis=1)
    ext=np.linalg.norm(a[ey,ex]-a[fy,fx],axis=1)
    local=mag/(8+ext)
    dirs=dv/np.maximum(mag[:,None],1)
    weights=np.minimum(mag/16,1)
    good=(mag>=12)&(local>=1.4)
    fractions=np.array([good[sector==i].mean() for i in range(8) if np.any(sector==i)])
    # compare signed vectors on neighboring contour samples, not absolute hue
    near=((iy[:,None]-iy)**2+(ix[:,None]-ix)**2)<=5
    near&=~np.eye(len(iy),dtype=bool)
    coherence=(dirs@dirs.T)*weights[:,None]*weights
    return dict(pair=float(np.median(local)),pair_q25=float(np.quantile(local,.25)),
                pair_coherence=float(coherence[near].mean()) if near.any() else 0.,
                contour=float(fractions.mean()),contour_min=float(fractions.min()),
                contour_sectors=float((fractions>=.5).mean()),
                fill=float(fg[inside].mean()),spill=float(fg[ring].mean()),
                spill_ratio=float(fg[ring].sum()/max(1,inside.sum())))

def scan(row):
    seq,frame=row['seq'],row['frame'];im=cv2.imread(f'{ROOT}/monster-{seq}/screenshots/{frame-seq}.ppm')[192:]
    t=time.perf_counter();f=b.features(im);out=[]
    # Exact original scan + template index, original sort/grouping unchanged.
    for idx,(species,angle,m,w,p) in enumerate(BANK):
        h,k=m.shape;score=cv2.matchTemplate(f,w,cv2.TM_CCORR)
        for _ in range(3):
            _,s,_,(x,y)=cv2.minMaxLoc(score)
            if s<.2:break
            score[max(0,y-h//2):y+h//2+1,max(0,x-k//2):x+k//2+1]=-1
            iou,contrast,coverage=b.refinement(im,m,x,y)
            out.append(dict(species=species,angle=angle,bbox=[x+3,y+3,k-6,h-6],edge=s,iou=iou,contrast=contrast,coverage=coverage,score=.55*s+.45*iou,template=idx))
    out.sort(key=lambda d:-d['score']);groups=[]
    for r in out:
        q=next((q for q in groups if b.iou_box(r['bbox'],q['best']['bbox'])>.45),None)
        if q is None:groups.append({'best':r,'alternatives':{r['species']:r}})
        else:q['alternatives'].setdefault(r['species'],r)
    for q in groups:
        r=q['best'];others=[v['score'] for k,v in q['alternatives'].items() if k!=r['species']];r['margin']=r['score']-max(others,default=0.)
        r['accept']=bool(r['edge']>=.65 and r['iou']>=.65 and r['contrast']>=3 and r['margin']>=.08)
        r.update(added(im,r))
    return dict(seq=seq,frame=frame,seconds=time.perf_counter()-t,groups=[q['best'] for q in groups])

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root');ap.add_argument('teacher');ap.add_argument('output');ap.add_argument('manifests',nargs='+');ap.add_argument('--workers',type=int,default=4);a=ap.parse_args()
    frames=[dict(seq=r['seq'],frame=r['frame']) for p in a.manifests for r in json.loads(pathlib.Path(p).read_text(encoding='utf-8'))]
    rows=[]
    with concurrent.futures.ProcessPoolExecutor(a.workers,initializer=initialize,initargs=(a.root,a.teacher)) as ex:
        for r in ex.map(scan,frames):
            rows.append(r);print(r['frame'],len(r['groups']),round(r['seconds'],2),flush=True)
            pathlib.Path(a.output).write_text(json.dumps(dict(rows=rows)),encoding='utf-8')
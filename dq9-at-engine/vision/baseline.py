"""Screen-only CPU silhouette baseline, no camera or world-coordinate input."""
import cv2,numpy as np,json,pathlib,sys,time
cv2.setNumThreads(1)

def templates(folder,animated=False):
    for p in sorted(pathlib.Path(folder).glob('*-*-35*.png')):
        fields=p.stem.split('-');sp,angle,_=map(int,fields[:3])
        if animated:
            if len(fields)==3 or not (fields[3].startswith('stand') or fields[3].startswith('run')):continue
        elif len(fields)>3:continue
        if angle%2:continue
        original=cv2.imread(str(p),0)
        for size in (12,18,25,34,44,56):
            h,w=original.shape;scale=size/max(w,h);w,h=max(3,round(w*scale)),max(3,round(h*scale))
            mask=(cv2.resize(original,(w,h),interpolation=cv2.INTER_AREA)>100).astype(np.uint8)
            mask=np.pad(mask,3)
            a=cv2.GaussianBlur(mask.astype(np.float32),(3,3),.65)
            gx=cv2.Sobel(a,cv2.CV_32F,1,0);gy=cv2.Sobel(a,cv2.CV_32F,0,1)
            ww=np.stack([np.abs(gx),np.abs((gx+gy)*.707),np.abs(gy),np.abs((gx-gy)*.707)],axis=-1)
            ww=ww.sum(axis=-1);ww/=max(1e-6,ww.sum());yield sp,angle,mask,ww.astype(np.float32)

def features(im):
    a=cv2.GaussianBlur(im.astype(np.float32),(3,3),.5)
    gx=cv2.Sobel(a,cv2.CV_32F,1,0,scale=.125);gy=cv2.Sobel(a,cv2.CV_32F,0,1,scale=.125)
    m=np.sqrt((gx*gx+gy*gy).sum(2));den=4+cv2.blur(m,(11,11))
    g=np.stack([np.sqrt((v*v).sum(2)) for v in (gx,(gx+gy)*.707,gy,(gx-gy)*.707)],axis=-1)
    return np.clip(g.max(axis=-1)/den,0,2).astype(np.float32)/2

def refinement(im,mask,x,y):
    h,w=mask.shape;p=im[y:y+h,x:x+w].astype(np.float32);inside=mask.astype(bool)
    outer=(cv2.dilate(mask,np.ones((5,5),np.uint8))>0)&~inside
    if inside.sum()<8 or outer.sum()<8:return 0,0,0
    bg=p[outer];med=np.median(bg,axis=0);mad=np.median(np.linalg.norm(bg-med,axis=1));d=np.linalg.norm(p-med,axis=2)
    fg=d>max(12.,2.5*mad);roi=inside|outer
    iou=np.count_nonzero(fg&inside)/max(1,np.count_nonzero((fg|inside)&roi))
    return iou,float(np.median(d[inside])/(8+mad)),float(np.mean(fg[inside]))

def overlap(a,b):
    x,y,w,h=a;u,v,k,l=b;z=max(0,min(x+w,u+k)-max(x,u))*max(0,min(y+h,v+l)-max(y,v));return z/max(1,min(w*h,k*l))

def detect(im,bank,animated=False):
    f=features(im);out=[]
    for idx,(species,angle,m,w) in enumerate(bank):
        h,k=m.shape;score=cv2.matchTemplate(f,w,cv2.TM_CCORR)
        for _ in range(3):
            _,s,_,(x,y)=cv2.minMaxLoc(score)
            if s<.2:break
            score[max(0,y-h//2):y+h//2+1,max(0,x-k//2):x+k//2+1]=-1
            iou,contrast,coverage=refinement(im,m,x,y)
            out.append(dict(species=species,angle=angle,bbox=[x+3,y+3,k-6,h-6],edge=s,iou=iou,contrast=contrast,coverage=coverage,score=.55*s+.45*iou,template=idx))
    out.sort(key=lambda d:-d['score']);groups=[]
    for r in out:
        q=next((q for q in groups if (iou_box(r['bbox'],q['best']['bbox'])>.45 if animated else overlap(r['bbox'],q['best']['bbox'])>.55)),None)
        if q is None:groups.append({'best':r,'alternatives':{r['species']:r}})
        else:q['alternatives'].setdefault(r['species'],r)
    for q in groups:
        r=q['best'];others=[v['score'] for k,v in q['alternatives'].items() if k!=r['species']];r['margin']=r['score']-max(others,default=0.)
        r['accept']=bool(r['edge']>=.65 and r['iou']>=.65 and r['contrast']>=3 and r['margin']>=.08)
        r['alternatives']=[dict(v) for k,v in q['alternatives'].items() if k!=r['species']]
    return [q['best'] for q in groups]

def iou_box(a,b):
    x,y,w,h=a;u,v,k,l=b;z=max(0,min(x+w,u+k)-max(x,u))*max(0,min(y+h,v+l)-max(y,v));return z/max(1,w*h+k*l-z)

if __name__=='__main__':
    root,teacher,manifest,out=sys.argv[1:5];animated='--animated' in sys.argv;bank=list(templates(teacher,animated));rows=[]
    for r in json.loads(pathlib.Path(manifest).read_text(encoding='utf-8')):
        seq,frame=r['seq'],r['frame'];im=cv2.imread(f'{root}/monster-{seq}/screenshots/{frame-seq}.ppm')[192:]
        t=time.perf_counter();groups=detect(im,bank,animated);rows.append(dict(seq=seq,frame=frame,seconds=time.perf_counter()-t,groups=groups));print(seq,frame,len(groups),sum(q['accept'] for q in groups),[(q['species'],q['bbox'],round(q['score'],2)) for q in groups[:3]],flush=True)
        pathlib.Path(out).write_text(json.dumps(dict(templates=len(bank),rows=rows),ensure_ascii=False),encoding='utf-8')
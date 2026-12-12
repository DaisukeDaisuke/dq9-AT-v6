"""Training uses visual labels + ROM clips. No RAM/Lua, no old candidates."""
import json,pathlib,functools,os,numpy as np,cv2
ROOT=pathlib.Path(os.environ.get('DQ9_CAPTURE_ROOT','/tmp/dq9long'));LABEL=pathlib.Path(os.environ.get('DQ9_LABELS',str(pathlib.Path(__file__).with_name('labels'))));ATLAS=pathlib.Path(os.environ.get('DQ9_ATLAS','/tmp/dq9clipatlas'));EXTRA=pathlib.Path(os.environ.get('DQ9_EXTRA_ROOT','/tmp/dq9newclips'))
N=3;STRIDE=10;SCALES=(16,32,64);P=8;CROP=24
def labels():
    grid=json.loads((LABEL/'visual_grid.json').read_text(encoding='utf-8'));detail=json.loads((LABEL/'visual_tracks.json').read_text(encoding='utf-8'))
    ds={(r['seq'],r['frame']):r for r in detail};gs={(r['seq'],r['frame']):r for r in grid};rows={}
    for key in sorted(gs.keys()|ds.keys()):
        r=ds.get(key,gs.get(key));rows[key]=dict(r,objects=[list(o[1:]) if isinstance(o[0],str) else o for o in r['objects']]);rows[key]['tracks']=[o for o in r['objects'] if isinstance(o[0],str)]
    return grid,detail,rows

@functools.lru_cache(maxsize=300)
def image(seq,frame):
    p=ROOT/f'monster-{seq}'/'screenshots'/f'{max(2,frame-seq)}.ppm';
    if not p.exists():p=EXTRA/f'monster-{seq}'/'screenshots'/f'{max(2,frame-seq)}.ppm'
    im=cv2.imread(str(p));
    if im is None:raise FileNotFoundError(p)
    return im[192:,:,::-1].copy()

def clip(seq,frame):return np.stack([image(seq,frame-STRIDE*i) for i in range(N-1,-1,-1)])
def region(ims,cx,cy,k,size):
    # sample by exact window, zero padding, average pooling equivalent for grid anchors
    x=int(round(cx-k/2));y=int(round(cy-k/2));a=np.zeros((len(ims),k,k,3),np.uint8);x0=max(0,x);y0=max(0,y);x1=min(256,x+k);y1=min(192,y+k)
    if x1>x0 and y1>y0:a[:,y0-y:y1-y,x0-x:x1-x]=ims[:,y0:y1,x0:x1]
    return np.stack([cv2.resize(p,(size,size),interpolation=cv2.INTER_AREA) for p in a])
def flat(ims):return ims.transpose(0,3,1,2).reshape(-1).astype(np.float32)/255
def area_inter(a,b):
    x,y,w,h=a;X,Y,W,H=b;return max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y))
def iou(a,b):
    i=area_inter(a,b);return i/max(1e-8,a[2]*a[3]+b[2]*b[3]-i)
def clean(r,cx,cy,k):
    a=[cx-k/2,cy-k/2,k,k];return all(area_inter(a,b)==0 for b in [o[1:] for o in r['objects']]+r['ignore'])
def training_backgrounds(rows,rng,count=1600):
    rr=[r for r in rows.values() if r['seq']==78000];out=[]
    for _ in range(count):
        for attempt in range(20):
            r=rr[int(rng.integers(len(rr)))];k=int(rng.choice([24,32,48,64]));cx=int(rng.integers(k//2,256-k//2));cy=int(rng.integers(k//2,192-k//2));
            if clean(r,cx,cy,k):out.append(region(clip(r['seq'],r['frame']),cx,cy,k,32));break
    return np.stack(out)

def paste(rgba,bg,rng,det=True):
    # common animation coordinate system; translation is independent of pose
    size=32 if det else CROP;canvas=np.stack([cv2.resize(x,(size,size),interpolation=cv2.INTER_AREA) for x in bg]);h,w=rgba.shape[1:3]
    scale=(rng.uniform(.43,.92) if det else rng.uniform(.74,.94))*size/max(h,w);sw=max(3,round(w*scale));sh=max(3,round(h*scale));
    center=np.array([size/2,size/2])+rng.uniform(-.13 if det else -.025,.13 if det else .025,2)*size
    velocity=rng.uniform(-.23,.23,2)*size if det and rng.random()<.75 else np.zeros(2);gain=rng.uniform(.60,1.2)*rng.uniform(.92,1.08,(1,1,3));fog=rng.uniform(0,.38);fc=rng.uniform(95,210,(1,1,3));boxes=[]
    for j,im in enumerate(rgba):
        sp=cv2.resize(im,(sw,sh),interpolation=cv2.INTER_AREA);col=np.clip(sp[:,:,2::-1]*gain*(1-fog)+fc*fog,0,255);a=sp[:,:,3:].astype(np.float32)/255
        cx,cy=center-(2-j)*velocity;x=int(round(cx-sw/2));y=int(round(cy-sh/2));x0=max(x,0);y0=max(y,0);x1=min(x+sw,size);y1=min(y+sh,size)
        if x1>x0 and y1>y0:
            aa=a[y0-y:y1-y,x0-x:x1-x];cc=col[y0-y:y1-y,x0-x:x1-x];p=canvas[j,y0:y1,x0:x1];p[:]=np.rint(p*(1-aa)+cc*aa).astype(np.uint8)
            yy,xx=np.where(aa[:,:,0]>.4)
            if len(xx):boxes.append([x0+xx.min(),y0+yy.min(),xx.max()-xx.min()+1,yy.max()-yy.min()+1]);continue
        boxes.append(None)
    return canvas,boxes

def roi(im,b,size=CROP):
    x,y,w,h=b;k=max(w,h)*1.12;cx=x+w/2;cy=y+h/2
    return region(im[None],cx,cy,max(4,round(k)),size)[0]

def real_detection(rows,rng):
    X=[];Y=[];weight=[];motion=[]
    for (seq,f),r in rows.items():
        if seq!=78000:continue
        ims=clip(seq,f)
        for _ in range(240):
            k=int(rng.choice(SCALES));cx=int(rng.integers(0,256));cy=int(rng.integers(0,192));
            if clean(r,cx,cy,k):X.append(flat(region(ims,cx,cy,k,P)));Y.append([0,0,0,0,0,0,0]);weight.append(1.5);motion.append(False)
        for o in r['objects']:
            x,y,w,h=o[1:];mx=x+w/2;my=y+h/2;ks=[k for k in SCALES if .35<max(w,h)/k<1.1]
            if not ks:ks=[min(SCALES,key=lambda k:abs(k-max(w,h))) ]
            prev=None
            for tr in r['tracks']:
                if tr[2:]==o[1:]:
                    p=rows.get((seq,f-STRIDE),{});prev=next((v[2:] for v in p.get('tracks',[]) if v[0]==tr[0]),None)
            for _ in range(72):
                k=int(rng.choice(ks));cx=mx+rng.uniform(-.19,.19)*k;cy=my+rng.uniform(-.19,.19)*k
                if area_inter([cx-k/2,cy-k/2,k,k],[x,y,w,h])<.65*w*h:continue
                p=region(ims,cx,cy,k,P);t=[1,(mx-cx)/k,(my-cy)/k,w/k,h/k,0,0]
                if prev:t[5:]=[(prev[0]+prev[2]/2-mx)/k,(prev[1]+prev[3]/2-my)/k]
                if rng.random()<.5:p=p[:,:,::-1].copy();t[1]*=-1;t[5]*=-1
                if rng.random()<.75:p=np.clip(p.astype(np.float32)*rng.uniform(.8,1.15)+rng.uniform(-8,8),0,255).astype(np.uint8)
                X.append(flat(p));Y.append(t);weight.append(4.0);motion.append(prev is not None)
    return X,Y,weight,motion

def synthetic_data(rows,atlas,rng):
    meta=json.loads((atlas/'meta.json').read_text(encoding='utf-8'));bg=training_backgrounds(rows,rng);dx,dy,dw,dm=real_detection(rows,rng);sx=[];sy=[];preview=[];dreal=len(dx)
    for sid,entry in meta['classes'].items():
        for key in entry['clips']:
            a=np.load(atlas/(key+'.npz'))['rgba']
            # objectness examples: positive and paired background, independent of class
            b=bg[rng.integers(len(bg))];im,boxes=paste(a,b,rng,True)
            if boxes[-1] is not None:
                x,y,w,h=boxes[-1];cx=x+w/2;cy=y+h/2;last=boxes[-2];vx=vy=0
                if last:vx=(last[0]+last[2]/2-cx)/32;vy=(last[1]+last[3]/2-cy)/32
                dx.append(flat(np.stack([cv2.resize(p,(P,P),interpolation=cv2.INTER_AREA) for p in im])));dy.append([1,cx/32-.5,cy/32-.5,w/32,h/32,vx,vy]);dw.append(1.);dm.append(last is not None)
                dx.append(flat(np.stack([cv2.resize(p,(P,P),interpolation=cv2.INTER_AREA) for p in b])));dy.append([0,0,0,0,0,0,0]);dw.append(1.);dm.append(False)
            for j in range(2):
                b=bg[rng.integers(len(bg))];p,boxes=paste(a,b,rng,False)
                if j==1 and rng.random()<.25:p=np.repeat(p[-1:],3,axis=0)
                sx.append(flat(np.stack([cv2.resize(q,(12,12),interpolation=cv2.INTER_AREA) for q in p])));sy.append(int(sid))
                if j==0 and len(preview)<100 and (int(sid)<15 or int(sid)%13==0):preview.append((int(sid),p.copy()))
    return (np.array(dx,np.float32),np.array(dy,np.float32),np.array(dw,np.float32),np.array(dm),dreal),(np.array(sx,np.float32),np.array(sy)),preview
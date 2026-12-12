"""Image-only temporal evidence on frozen proposals, no evaluation labels.

Uses existing cropped ROM masks, hence pose sequences are normalized by
their bounding box, not a native physical animation/rendering simulation.
"""
import argparse, json, pathlib, concurrent.futures, time
import cv2, numpy as np
from . import baseline as b
cv2.setNumThreads(1)
OFF=(-8,-4,0,4,8)
BANK=[]; META=[]; GROUP={}; ROOT=None

def init(root,teacher):
    global ROOT,BANK,META,GROUP
    ROOT=pathlib.Path(root); BANK=list(b.templates(teacher,True)); META=[]; GROUP={}
    for p in sorted(pathlib.Path(teacher).glob('*-*-35*.png')):
        f=p.stem.split('-')
        if len(f)!=4 or not f[3].startswith(('stand','run')) or int(f[1])%2:continue
        motion='stand' if f[3].startswith('stand') else 'run'; phase=int(f[3][len(motion):])
        for size in (12,18,25,34,44,56):
            key=(int(f[0]),int(f[1]),size);idx=len(META);META.append((key,motion,phase));GROUP.setdefault(key,[]).append(idx)
    if not BANK or len(BANK)!=len(META):raise ValueError('ROM mask bank/metadata mismatch')
    # Common image-space canvas per species/view/size; no world anchor.
    for key,ids in list(GROUP.items()):
        ids=sorted(ids,key=lambda i:META[i][1:]);H=max(BANK[i][2].shape[0] for i in ids)+4;W=max(BANK[i][2].shape[1] for i in ids)+4
        H+=1-H%2;W+=1-W%2
        masks=[];weights=[]
        for i in ids:
            _,_,m,w=BANK[i];h,k=m.shape;y=(H-h)//2;x=(W-k)//2
            a=np.zeros((H,W),np.uint8);a[y:y+h,x:x+k]=m;masks.append(a)
            a=np.zeros((H,W),np.float32);a[y:y+h,x:x+k]=w;weights.append(a)
        masks=np.array(masks);ring=(cv2.dilate(masks.max(0),np.ones((5,5),np.uint8))>0)&~masks.max(0).astype(bool)
        GROUP[key]=(ids,masks.astype(np.float32),np.array(weights),ring)

def read(seq,f):
    p=ROOT/f'{f}.ppm' if seq is None else ROOT/f'monster-{seq}'/'screenshots'/f'{f-seq}.ppm';a=cv2.imread(str(p));assert a is not None,p
    return a[192:]

def flow(a,c):
    a=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY);c=cv2.cvtColor(c,cv2.COLOR_BGR2GRAY)
    return cv2.calcOpticalFlowFarneback(a,c,None,.5,3,15,3,5,1.2,0)

def medflow(f,mask):
    a=f[mask];return np.median(a,axis=0) if len(a) else np.zeros(2)

def sample(a,center,shape):
    h,w=shape;return cv2.getRectSubPix(a,(w,h),(float(center[0]),float(center[1])))

def emissions(im,edge,center,masks,weights,ring):
    h,w=ring.shape;u,v=center
    if u-(w-1)/2<0 or v-(h-1)/2<0 or u+(w-1)/2>=256 or v+(h-1)/2>=192:return None,None
    p=sample(im,center,(h,w)).astype(np.float32);e=sample(edge,center,(h,w));bg=p[ring]
    if len(bg)<8:return None,None
    med=np.median(bg,0);mad=np.median(np.linalg.norm(bg-med,axis=1));fg=np.linalg.norm(p-med,axis=2)>max(12,2.5*mad)
    # IoU over mask union + surrounding ring, identical criterion for all phases.
    eligible=(masks.max(0)>0)|ring;fg=fg&eligible
    inter=np.einsum('ijk,jk->i',masks,fg.astype(np.float32));union=masks.sum((1,2))+fg.sum()-inter
    scores=.55*np.einsum('ijk,jk->i',weights,e)+.45*inter/np.maximum(union,1)
    return scores,fg

def ordered(e,ids,reverse=False):
    # Separate stand/run, same view and size; stay or next cyclic sampled phase.
    # Unknown playback rate; this tests order only, not native tick timing.
    best=-np.inf
    for motion in ('stand','run'):
        js=[j for j,i in enumerate(ids) if META[i][1]==motion]
        if not js:continue
        a=e[:,js];v=a[0]
        for row in a[1:]:v=row+np.maximum(v,np.roll(v,-1 if reverse else 1)-.01)
        best=max(best,float(v.max()/len(a)))
    return best

def scan(row):
    seq,f=row['seq'],row['frame'];images=[read(seq,f+d) for d in OFF];im=images[2];edges=[b.features(a) for a in images]
    flows=[flow(im,a) if d else np.zeros((192,256,2),np.float32) for a,d in zip(images,OFF)]
    distinct=sum(not np.array_equal(a,c) for a,c in zip(images,images[1:]));out=[]
    for r in row['groups']:
        x,y,w,h=r['bbox'];idx=r['template'];m=BANK[idx][2];key=META[idx][0];ids,masks,weights,ring=GROUP[key]
        center=np.array([x+(w-1)/2,y+(h-1)/2]);inside=np.zeros((192,256),np.uint8);inside[y-3:y+h+3,x-3:x+w+3]=m
        dil=cv2.dilate(inside,np.ones((21,21),np.uint8));near=cv2.dilate(inside,np.ones((7,7),np.uint8));outer=(dil>0)&(near==0);inner=inside>0
        rel=[];es=[];eb=[];fgs=[];valid=0
        for a,e,fl in zip(images,edges,flows):
            own=medflow(fl,inner);bg=medflow(fl,outer);rel.append(np.linalg.norm(own-bg))
            s,fg=emissions(a,e,center+own,masks,weights,ring);sb,_=emissions(a,e,center+bg,masks,weights,ring)
            if s is not None and sb is not None:es.append(s);eb.append(sb);fgs.append(fg);valid+=1
        if valid>=3:
            es=np.array(es);eb=np.array(eb);fixed=float(es.mean(0).max());free=float(es.max(1).mean());order=ordered(es,ids);rev=ordered(es,ids,True)
            changes=[np.count_nonzero(a^c)/max(1,np.count_nonzero(a|c)) for a,c in zip(fgs,fgs[1:])]
            pred=es.argmax(1);maskchanges=[np.count_nonzero(masks[i]!=masks[j])/max(1,np.count_nonzero((masks[i]+masks[j])>0)) for i,j in zip(pred,pred[1:])]
            perm=np.r_[np.arange(0,len(es),2),np.arange(1,len(es),2)]
            shuffled=ordered(es[perm],ids)
            sp=pred[perm];sf=[fgs[i] for i in perm]
            sch=[np.count_nonzero(a^c)/max(1,np.count_nonzero(a|c)) for a,c in zip(sf,sf[1:])]
            smc=[np.count_nonzero(masks[i]!=masks[j])/max(1,np.count_nonzero((masks[i]+masks[j])>0)) for i,j in zip(sp,sp[1:])]
            temporal=dict(persist=float(es[:,ids.index(idx)].mean()),free=free,fixed=fixed,ordered=order,reverse=rev,shuffled=shuffled,order_gain=order-fixed,order_direction=order-rev,free_gap=free-order,
               bg_advantage=float((es.max(1)-eb.max(1)).mean()),shape_change=float(np.mean(changes)),shape_agreement=float(-np.mean(np.abs(np.array(changes)-maskchanges))),shuffled_shape_change=float(np.mean(sch)),shuffled_shape_agreement=float(-np.mean(np.abs(np.array(sch)-smc))))
        else:temporal=dict.fromkeys(('persist','free','fixed','ordered','reverse','shuffled','order_gain','order_direction','free_gap','bg_advantage','shape_change','shape_agreement','shuffled_shape_change','shuffled_shape_agreement'),0.)
        out.append(dict(r,**temporal,relative_motion=float(np.median([rel[i] for i in (0,1,3,4)]))/max(w,h),valid_frames=valid,distinct_transitions=distinct))
    return dict(seq=seq,frame=f,groups=out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('teachers');p.add_argument('features');p.add_argument('output');p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    rows=json.loads(pathlib.Path(a.features).read_text(encoding='utf-8'))['rows'];t=time.perf_counter();out=[]
    with concurrent.futures.ProcessPoolExecutor(a.workers,initializer=init,initargs=(a.root,a.teachers)) as ex:
        for r in ex.map(scan,rows):out.append(r);print(r['frame'],len(r['groups']),round(time.perf_counter()-t,2),flush=True)
    pathlib.Path(a.output).write_text(json.dumps({'offsets':OFF,'seconds':time.perf_counter()-t,'rows':out}),encoding='utf-8')
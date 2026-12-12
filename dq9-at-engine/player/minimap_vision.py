"""Native DS screenshot adapter. No emulator or movie dependency."""
import collections, math
import cv2
import numpy as np

def rgb5(a):
    a=a.astype(np.uint16)>>3
    return a[:,:,0]|(a[:,:,1]<<5)|(a[:,:,2]<<10)

def signatures(a):
    # Sparse exact-pixel patch fingerprint, translation invariant across crops.
    h,w=a.shape;h-=12;w-=12
    if h<=0 or w<=0:return np.zeros((0,0),np.uint64)
    return (a[:h,:w].astype(np.uint64)|(a[2:2+h,9:9+w].astype(np.uint64)<<15)|
            (a[9:9+h,2:2+w].astype(np.uint64)<<30)|(a[12:12+h,12:12+w].astype(np.uint64)<<45))

class MapAdapter:
    def __init__(self,assets):
        self.assets=assets;self.keys=list(assets.images);self.images=[rgb5(assets.images[k]) for k in self.keys]
        hashes=[];locs=[]
        for i,a in enumerate(self.images):
            h=signatures(a);y,x=np.indices(h.shape);k=h.ravel();valid=(k&32767)!=((k>>45)&32767)
            hashes.append(k[valid]);locs.append(((np.uint32(i)<<20)|(y.ravel()[valid].astype(np.uint32)<<10)|x.ravel()[valid].astype(np.uint32)))
        h=np.concatenate(hashes);l=np.concatenate(locs);s=np.argsort(h);self.hashes=h[s];self.locs=l[s];self.last=None

    def score(self,a,i,dx,dy):
        r=self.images[i];h,w=r.shape
        x0=max(0,dx);y0=max(17,dy);x1=min(256,dx+w);y1=min(174,dy+h)
        if x1-x0<30 or y1-y0<30:return 0.,0
        u=a[y0:y1,x0:x1];v=r[y0-dy:y1-dy,x0-dx:x1-dx]
        return float(np.mean(u==v)),u.size

    def identify(self,top):
        a=rgb5(top)
        if self.last is not None:
            i,dx,dy=self.last
            near=max(((self.score(a,i,dx+x,dy+y)[0],i,dx+x,dy+y) for x in range(-2,3) for y in range(-3,4)),key=lambda v:v[0])
            if near[0]>.80:
                self.last=near[1:];return near
        votes=collections.Counter();h=signatures(a)
        for y in range(20,151,13):
            for x in range(8,231,17):
                k=h[y,x];lo,hi=np.searchsorted(self.hashes,k,side='left'),np.searchsorted(self.hashes,k,side='right')
                if hi-lo>100 or hi==lo:continue
                for v in self.locs[lo:hi]:
                    i=int(v>>20);u=int(v&1023);w=int((v>>10)&1023);votes[i,x-u,y-w]+=1
        if not votes:return None
        ranked=[(self.score(a,i,dx,dy)[0],i,dx,dy) for (i,dx,dy),_ in votes.most_common(16)]
        best=max(ranked)
        if best[0]<.75:return None
        self.last=best[1:];return best

    def observe(self,top):
        r=self.identify(top)
        if r is None:return None
        score,i,dx,dy=r;image=self.keys[i];configs=self.assets.by_image.get(image,[])
        # Preserve shared image ambiguity; only collapse identical coordinate transforms.
        cs=[c for c in configs if c['mode']!=4];transforms={(tuple(c['origin']),c['scale']) for c in cs}
        if len(transforms)!=1:return None
        cfg=cs[0];ox,oz=cfg['origin'];points=markers(top)
        return dict(image=image,map_candidates=[c['key'] for c in cs],map_names=[self.assets.names.get(c['key']) for c in cs],score=score,shift=[dx,dy],scale=cfg['scale'],mini=[[x-dx-ox,y-dy-oz,c] for x,y,c in points])

def markers(a):
    k=np.array([[0,0,1,1,0,0],[0,1,0,0,1,0],[1,0,0,0,0,1],[1,0,0,0,0,1],[0,1,0,0,1,0],[0,0,1,1,0,0]],np.float32)
    b=(a.max(2)==0).astype(np.float32);s=cv2.matchTemplate(b,k,cv2.TM_CCORR);ys,xs=np.where(s>11.99);out=[]
    for x,y in zip(xs,ys):
        if not 16<=y<=170:continue
        p=a[y+2:y+4,x+2:x+4]
        if np.all(p==p[0,0]) and p[0,0,0]==p[0,0,1]==p[0,0,2] and 10<p[0,0,0]<240:out.append((int(x+3),int(y+3),int(p[0,0,0])))
    return out

def arrow(bottom,palette):
    color=palette[0];m=np.all((bottom>>3)==color,axis=2).astype(np.uint8)
    # Join small raster gaps, then PCA on original blue outline.
    dil=cv2.dilate(m,np.ones((3,3),np.uint8));n,l,stats,_=cv2.connectedComponentsWithStats(dil,8)
    candidates=[]
    for j,s in enumerate(stats[1:],1):
        if s[4]<55:continue
        y,x=np.where((l==j)&(m!=0));p=np.column_stack((x,y)).astype(float)
        if len(p)<22:continue
        mu=p.mean(0);q=p-mu;_,_,v=np.linalg.svd(q,full_matrices=False);axis=v[0];t=q@axis;nrm=q@v[1];length=np.ptp(t)
        if length<13 or length>150 or np.std(t)<2*np.std(nrm):continue
        # Ring at one end, wider triangular head at the other.
        left=nrm[t<t.min()+min(length*.30,12)];right=nrm[t>t.max()-min(length*.30,12)]
        if not len(left) or not len(right):continue
        wl,wr=np.ptp(left),np.ptp(right)
        if max(wl,wr)>22:continue
        if wl>wr:axis=-axis
        candidates.append((len(p),math.atan2(axis[0],axis[1]),float(length),float(abs(wl-wr))))
    if not candidates:return None
    _,a,l,c=max(candidates);return dict(angle=a,length=l,sign_evidence=c)
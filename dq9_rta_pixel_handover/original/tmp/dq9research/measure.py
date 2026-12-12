import numpy as np, cv2, json, struct, glob, collections
from PIL import Image

def obg(path):
    b=open(path,'rb').read();w,h,mode=b[:3]; n=struct.unpack_from('<I',b,4)[0]; assert mode==0
    pal=np.frombuffer(b[8:40],'<u2'); p=np.stack([(pal>>(5*i))&31 for i in range(3)],axis=-1); p=((p<<3)|(p>>2)).astype('uint8')
    a=np.frombuffer(b[40:40+n*32],np.uint8).reshape(n,8,4); tiles=np.stack([a&15,a>>4],axis=-1).reshape(n,8,8)
    maps=np.frombuffer(b[40+n*32:],'<u2').reshape(h,w); out=np.zeros((h*8,w*8,3),np.uint8)
    for y in range(h):
        for x in range(w):
            v=int(maps[y,x]); t=tiles[v&1023]; t=t[:,::-1] if v&1024 else t; t=t[::-1] if v&2048 else t; out[y*8:y*8+8,x*8:x*8+8]=p[t]
    return out

def marker(a):
    # detect 6x6 diamond outline, no coordinate prior
    k=np.array([[0,0,1,1,0,0],[0,1,0,0,1,0],[1,0,0,0,0,1],[1,0,0,0,0,1],[0,1,0,0,1,0],[0,0,1,1,0,0]],np.float32)
    black=(a.max(2)==0).astype(np.float32); score=cv2.matchTemplate(black,k,cv2.TM_CCORR)
    ys,xs=np.where(score>11.99); result=[]
    for x,y in zip(xs,ys):
        if y>170 or y<16:continue
        p=a[y+2:y+4,x+2:x+4]
        if np.all(p==p[0,0]) and p[0,0,0]==p[0,0,1]==p[0,0,2] and 10<p[0,0,0]<240:
            result.append((int(x+3),int(y+3),int(p[0,0,0])))
    return result

def register(a,ref):
    votes=collections.Counter()
    for y in [20,45,70,95,120,145]:
        for x in [24,64,104,144,184,224]:
            if x+16>256:continue
            t=a[y:y+16,x:x+16]
            if t.std()<12:continue
            res=cv2.matchTemplate(ref,t,cv2.TM_SQDIFF_NORMED);v,_,(u,w),_=cv2.minMaxLoc(res)
            if v<.003:votes[(x-u,y-w)]+=1
    return votes.most_common(1)[0] if votes else (None,0)

if __name__=='__main__':
    for n,mapname in [(185000,'C01'),(78000,'F01'),(98800,'F01')]:
        ref=obg(f'minimap/{mapname}M0001.obg'); Image.fromarray(ref).save(f'{mapname}.png')
        rows=[json.loads(l)['actors'] for l in open(f'story-{n}/truth.jsonl')]; results=[]
        for i,r in enumerate(rows,1):
            a=np.asarray(Image.open(f'story-{n}/{i}.ppm'))[:192]; m=marker(a); shift,v=register(a,ref); pos=np.array(r['playerRaw'],np.uint32).view(np.int32)/4096
            results.append((r['frame'],m,shift,v,pos.tolist()))
        with open(f'story-{n}/observations.json','w') as f:json.dump(results,f)
        print(n,[(x[0],x[1],x[2],x[3],np.round(x[4],3)) for x in results[::20]],'last',results[-1]);print('registered',sum(x[3]>=3 for x in results),'markers',sum(bool(x[1]) for x in results))
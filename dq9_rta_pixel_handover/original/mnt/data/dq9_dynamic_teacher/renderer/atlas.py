"""ROM clips, no live actor state. CPU preview decoder inherited from earlier PoC."""
import pathlib,sys,json,time
from render import *
from numba import njit

@njit(cache=True)
def draw(p,d,t,uv,mi,tex,shapes,params,shift,size):
    im=np.zeros((size,size,4),np.uint8);dep=np.full((size,size),-1e30)
    for k in range(len(t)):
        a,b,c=t[k];m=mi[k];ax,ay=p[a];bx,by=p[b];cx,cy=p[c];ux=bx-ax;uy=by-ay;vx=cx-ax;vy=cy-ay;det=ux*vy-uy*vx
        if abs(det)<1e-8:continue
        w,h=shapes[m];par=params[m]
        for y in range(max(0,int(np.floor(min(ay,by,cy)))),min(size,int(np.ceil(max(ay,by,cy)))+1)):
            for x in range(max(0,int(np.floor(min(ax,bx,cx)))),min(size,int(np.ceil(max(ax,bx,cx)))+1)):
                dx=x+.5-ax;dy=y+.5-ay;j=(dx*vy-dy*vx)/det;l=(ux*dy-uy*dx)/det;i=1-j-l
                if min(i,j,l)<-1e-5:continue
                z=i*d[a]+j*d[b]+l*d[c]
                if z<=dep[y,x]:continue
                u=int(np.floor(i*uv[a,0]+j*uv[b,0]+l*uv[c,0]+shift[m,0]));v=int(np.floor(i*uv[a,1]+j*uv[b,1]+l*uv[c,1]+shift[m,1]))
                if par&(1<<16):
                    u%=2*w if par&(1<<18) else w
                    if par&(1<<18):u=min(u,2*w-1-u)
                else:u=max(0,min(w-1,u))
                if par&(1<<17):
                    v%=2*h if par&(1<<19) else h
                    if par&(1<<19):v=min(v,2*h-1-v)
                else:v=max(0,min(h-1,v))
                if tex[m,v,u,3]<128:continue
                dep[y,x]=z;im[y,x]=tex[m,v,u]
    return im

def prepare(mats):
    h=max(x['rgba'].shape[0] for x in mats);w=max(x['rgba'].shape[1] for x in mats);tex=np.zeros((len(mats),h,w,4),np.uint8);shapes=[]
    for i,m in enumerate(mats):
        hh,ww=m['rgba'].shape[:2];tex[i,:hh,:ww]=m['rgba'];shapes.append((ww,hh))
    return tex,np.array(shapes),np.array([m['par'] for m in mats],np.int64),np.array([m['shift'] for m in mats])

def raster_clip(poses,mats,yaw,pitch,size=48):
    c,s=np.cos(yaw),np.sin(yaw);cp,sp=np.cos(pitch),np.sin(pitch);projected=[]
    for v,t,bb,uv,mi,*_ in poses:
        x=v[:,0]*c-v[:,2]*s;z=v[:,0]*s+v[:,2]*c;y=-(v[:,1]*cp-z*sp);d=v[:,1]*sp+z*cp;projected.append((np.stack([x,y],1),d,t,uv,mi))
    allp=np.concatenate([r[0] for r in projected]);lo=allp.min(0);hi=allp.max(0);sc=(size-4)/max(hi-lo);pad=(size-(hi-lo)*sc)/2
    ims=np.stack([draw((p-lo)*sc+pad,d,t,uv,mi,*mats,size) for p,d,t,uv,mi in projected]); x,y,w,h=cv2.boundingRect(ims[:,:,:,3].max(0));return ims[:,y:y+h,x:x+w]

def main(rom,out,ids=None):
    start=time.perf_counter();out.mkdir(exist_ok=True);b=pathlib.Path(rom).read_bytes();fs=nitro(b)
    def get(p):a,z=fs[p];return b[a:z]
    selected={v[0]&4095 for op,v in script(get('data/prm/encfld.bin')) if op==103 and ((v[0]&32767)>>12)>0}
    if ids is not None:selected.intersection_update(ids)
    nat=get('data/prm/mons_data2.nat');n=u32(nat,0)&4095;pool=4+n*20;cat={}
    for i in range(n):
        p=4+i*20;name,stem,sid=struct.unpack_from('<iih',nat,p)
        if sid in selected and stem>=0:cat[sid]=(nat[pool+stem:nat.index(0,pool+stem)].decode('ascii'),nat[pool+name:nat.index(0,pool+name)].decode('cp932'))
    members={k:base64.b64decode(v) for k,v in json.loads(subprocess.check_output(['node',str(pathlib.Path(__file__).with_name('gp2_bridge.cjs'))],input=get('data/pack_lv5/enemy.gp2')))}
    meta={};errors={}
    for sid,(stem,name) in sorted(cat.items()):
        clips=[];issues=[]
        try:
            k=stem+'_f';inner=dict(narc(lz(dict(narc(members[k+'.mon']))[k+'.cchr'])));bmd=inner[k+'.nsbmd'];mat=prepare(materials(bmd))
            for motion in ('stand','run','appear'):
                try:
                    a=inner[motion+'.nsbca'];sec=u32(a,16);base=sec+u32(a,dic(a,sec+8)[0][1]);n=u16(a,base+4)
                    for phase in (0,max(0,(n//2)//2*2)):
                        frames=[((phase+j*2)%max(2,(n//2)*2)) for j in range(3)]
                        poses=[model(bmd,animation(a,f)) for f in frames]
                        for yaw in range(8):
                            im=raster_clip(poses,mat,yaw*np.pi/4,np.deg2rad(35))
                            if im.size and np.count_nonzero(im[:,:,:,3])>10:
                                key=f'{sid}-{motion}-{phase}-{yaw}';np.savez_compressed(out/(key+'.npz'),rgba=im);clips.append(key)
                except Exception as e:issues.append([motion,type(e).__name__,str(e)])
            if clips:meta[str(sid)]=dict(name=name,stem=stem,clips=clips,issues=issues)
            else:errors[str(sid)]=issues
        except Exception as e:errors[str(sid)]=[type(e).__name__,str(e)]
        if len(meta)%20==0 or (len(errors) and len(errors)%20==0):print('atlas',sid,len(meta),len(errors),round(time.perf_counter()-start,2),flush=True)
        (out/'meta.json').write_text(json.dumps(dict(classes=meta,errors=errors,requested=sorted(selected)),ensure_ascii=False),encoding='utf-8')
    print('DONE',len(meta),len(errors),sum(len(x['clips']) for x in meta.values()),time.perf_counter()-start,flush=True)

if __name__=='__main__':main(sys.argv[1],pathlib.Path(sys.argv[2]),{int(x) for x in sys.argv[3].split(',')} if len(sys.argv)>3 else None)
"""v4 .bats profiles + approximate two-light GX vertex renderer.
Not bit-exact native GPU: orthographic, no specular, edge or billboard fixes.
"""
from render import *
from numba import njit
from atlas import prepare
import time

def rgb(c):return np.array([(int(c)>>i)&31 for i in (0,5,10)],np.float32)/31
def profiles(rom):
    out=[];files=0;errors=[]
    for name,(a,z) in nitro(rom).items():
        if not name.startswith('data/map/ats_') or not name.endswith('.ambl'):continue
        for key,b in narc(rom[a:z]):
            if not key.endswith('.bats'):continue
            files+=1
            try:ops=list(script(lz(b) if b[0]==16 else b))
            except Exception as e:errors.append([key,str(e)]);continue
            fog={a[0]:dict(enabled=bool(a[1]),color=a[2]&32767,mode=a[3],shift=a[4],offset=a[5],density=[(x>>(8*i))&255 for x in a[6:14] for i in range(4)],alpha=a[14]) for op,a in ops if op==105 and len(a)==15}
            for op,a in ops:
                if op==106 and len(a)==18 and a[0]<4 and (a[1] or a[6]):
                    out.append(dict(map=key,time=a[0],mode=2,lights=[dict(enabled=bool(a[6]),direction=a[7:10],color=a[10]&32767),dict(enabled=bool(a[1]),direction=a[2:5],color=a[5]&32767)],ambient=a[13]&32767,diffuse=a[16]&32767,edge=a[17]&32767,fog=fog.get(a[0])))
                elif op==104 and len(a)==12 and a[0]<4:
                    out.append(dict(map=key,time=a[0],mode=1,lights=[],ambient=0,diffuse=a[10]&32767,edge=a[11]&32767,fog=fog.get(a[0])))
    return out,dict(scripts=files,errors=errors,profiles=len(out),advanced=sum(p['mode']==2 for p in out),basic=sum(p['mode']==1 for p in out))

def colors(pose,mats,profile,yaw):
    v,t,bb,uv,mi,norm,col,nf=pose;result=col.copy();c,s=np.cos(yaw),np.sin(yaw);norm=norm@np.array([[c,0,s],[0,1,0],[-s,0,c]])
    for mid,mat in enumerate(mats):
        ids=np.unique(t[mi==mid]);ids=ids[nf[ids]]
        if not len(ids):continue
        if profile['mode']==1:result[ids]=rgb(profile['diffuse']);continue
        if not mat['poly']&3:result[ids]=rgb(mat['diffuse']);continue
        diffuse=rgb(mat['diffuse'])*rgb(profile['diffuse']);ambient=rgb(profile['ambient']);emission=rgb(mat['emission']);total=np.broadcast_to(emission,(len(ids),3)).copy()
        for li,l in enumerate(profile['lights']):
            if not l['enabled'] or not mat['poly']&(1<<li):continue
            d=np.asarray(l['direction'],float);d/=max(np.linalg.norm(d),1e-10);lc=rgb(l['color']);total+=diffuse*lc*np.maximum(0,-norm[ids]@d)[:,None]+ambient*lc
        result[ids]=np.clip(total,0,1)
    return np.rint(result*31)/31

@njit(cache=True)
def draw(p,d,t,uv,mi,tex,shapes,params,shift,vc,size):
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
                dep[y,x]=z
                for ch in range(3):im[y,x,ch]=int(min(255,max(0,tex[m,v,u,ch]*(i*vc[a,2-ch]+j*vc[b,2-ch]+l*vc[c,2-ch]))))
                im[y,x,3]=tex[m,v,u,3]
    return im

def render_clip(poses,mat,prepared,yaw,pitch,profile,depth_idx,size=48):
    c,s=np.cos(yaw),np.sin(yaw);cp,sp=np.cos(pitch),np.sin(pitch);projected=[]
    for pose in poses:
        v,t,bb,uv,mi,*_=pose;x=v[:,0]*c-v[:,2]*s;z=v[:,0]*s+v[:,2]*c;y=-(v[:,1]*cp-z*sp);d=v[:,1]*sp+z*cp;projected.append((np.stack([x,y],1),d,t,uv,mi,colors(pose,mat,profile,yaw)))
    allp=np.concatenate([r[0] for r in projected]);lo=allp.min(0);hi=allp.max(0);sc=(size-4)/max(hi-lo);pad=(size-(hi-lo)*sc)/2
    ims=np.stack([draw((p-lo)*sc+pad,d,t,uv,mi,*prepared,vc,size) for p,d,t,uv,mi,vc in projected]);x,y,w,h=cv2.boundingRect(ims[:,:,:,3].max(0));ims=ims[:,y:y+h,x:x+w];f=profile['fog']
    if f and f['enabled'] and f['mode']==0:
        # sample actual fog LUT, not an inferred camera/world depth
        g=min(128,f['density'][depth_idx])/128.;ims[:,:,:,:3]=np.rint(ims[:,:,:,:3]*(1-g)+255*rgb(f['color'])[::-1]*g).astype(np.uint8)
    return ims

def main(rom,out,ids=None):
    start=time.perf_counter();out.mkdir(exist_ok=True);b=pathlib.Path(rom).read_bytes();fs=nitro(b)
    def get(p):a,z=fs[p];return b[a:z]
    ps,info=profiles(b);(out/'profiles.json').write_text(json.dumps(dict(info=info,profiles=ps),indent=2),encoding='utf-8');print(info,flush=True)
    rng=np.random.default_rng(2335);selected={v[0]&4095 for op,v in script(get('data/prm/encfld.bin')) if op==103 and ((v[0]&32767)>>12)>0};nat=get('data/prm/mons_data2.nat');n=u32(nat,0)&4095;pool=4+n*20;cat={}
    if ids is not None:selected.intersection_update(ids)
    for i in range(n):
        p=4+i*20;name,stem,sid=struct.unpack_from('<iih',nat,p)
        if sid in selected and stem>=0:cat[sid]=(nat[pool+stem:nat.index(0,pool+stem)].decode('ascii'),nat[pool+name:nat.index(0,pool+name)].decode('cp932'))
    members={k:base64.b64decode(v) for k,v in json.loads(subprocess.check_output(['node',str(pathlib.Path(__file__).with_name('gp2_bridge.cjs'))],input=get('data/pack_lv5/enemy.gp2')))}
    eligible=[i for i,p in enumerate(ps) if p['mode']==2 and p['map'].startswith(('F','H','D','E','Z'))];wollo=[i for i in eligible if ps[i]['map']=='F01M0000.bats'];testprof=[i for i in eligible if ps[i]['map'].startswith('F02')];trainprof=[i for i in eligible if i not in testprof];meta={};errors={};count=0
    for sid,(stem,name) in sorted(cat.items()):
        clips=[];issues=[]
        try:
            k=stem+'_f';inner=dict(narc(lz(dict(narc(members[k+'.mon']))[k+'.cchr'])));bmd=inner[k+'.nsbmd'];mat=materials(bmd);prepared=prepare(mat)
            for motion in ('stand','run','appear'):
                try:
                    a=inner[motion+'.nsbca'];sec=u32(a,16);base=sec+u32(a,dic(a,sec+8)[0][1]);n=u16(a,base+4)
                    for phase in (0,max(0,(n//2)//2*2)):
                        frames=[((phase+j*2)%max(2,(n//2)*2)) for j in range(3)];poses=[model(bmd,animation(a,f)) for f in frames]
                        for yaw in range(8):
                            key=f'{sid}-{motion}-{phase}-{yaw}';pids=[int(rng.choice(wollo if yaw%2==0 else trainprof)),int(rng.choice(trainprof))];deps=[int(rng.integers(0,24)),int(rng.integers(0,28))];ims=[render_clip(poses,mat,prepared,yaw*np.pi/4,np.deg2rad(35),ps[p],d) for p,d in zip(pids,deps)]
                            if ims[0].size and np.count_nonzero(ims[0][:,:,:,3])>10:np.savez_compressed(out/(key+'.npz'),rgba=np.stack(ims),profiles=pids,depth=deps);clips.append(key);count+=1
                    if motion=='stand':
                        phase=max(0,(n//4)//2*2);frames=[((phase+j*2)%max(2,(n//2)*2)) for j in range(3)];poses=[model(bmd,animation(a,f)) for f in frames]
                        for j,yaw in enumerate((np.pi/8,9*np.pi/8)):
                            p=int(rng.choice(testprof));im=render_clip(poses,mat,prepared,yaw,np.deg2rad(42),ps[p],int(rng.integers(0,25)));np.savez_compressed(out/f'test-{sid}-{j}.npz',rgba=im)
                except Exception as e:issues.append([motion,type(e).__name__,str(e)])
            if clips:meta[str(sid)]=dict(name=name,stem=stem,clips=clips,issues=issues)
            else:errors[str(sid)]=issues
        except Exception as e:errors[str(sid)]=[type(e).__name__,str(e)]
        if len(meta)%20==0:print('lighting',sid,len(meta),count,round(time.perf_counter()-start,1),flush=True)
        (out/'meta.json').write_text(json.dumps(dict(classes=meta,errors=errors,requested=sorted(selected),train_profiles=trainprof,test_profiles=testprof,seconds=time.perf_counter()-start),ensure_ascii=False),encoding='utf-8')
    print('done',len(meta),count,errors,time.perf_counter()-start,flush=True)
if __name__=='__main__':main(sys.argv[1],pathlib.Path(sys.argv[2]),{int(x) for x in sys.argv[3].split(',')} if len(sys.argv)>3 else None)
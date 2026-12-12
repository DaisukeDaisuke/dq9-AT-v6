"""ROM-derived scene / encounter routing. Pixels only at runtime, zero gradients.

The output is a set of possible spawn tables, not an invented exact table.
Map names, BMMP/OBG minimap geometry and the ROM group selector are independent
of the annotated RTA ranges. The range file is used by audit only.
"""
import argparse, base64, collections, csv, functools, json, pathlib, re, struct, subprocess
import cv2
import numpy as np
from router_map_ocr import MapOCR, read_rom, panel, trim, field_scene

def table_hex(ids):
    return [f"0x{x:X}" for x in sorted(ids)]

def decode_obg(b):
    w,h,flags,n=struct.unpack_from("<BBHI",b)
    if not w or not h or not n or len(b)!=40+n*32+w*h*2:
        raise ValueError("unsupported OBG layout")
    p=np.frombuffer(b[8:40],"<u2")
    p=np.stack([(p>>s)&31 for s in (0,5,10)],1)
    p=((p<<3)|(p>>2)).astype(np.uint8)
    t=np.frombuffer(b[40:40+n*32],np.uint8)
    t=np.stack([t&15,t>>4],-1).reshape(n,8,8)
    ids=np.frombuffer(b[40+n*32:],"<u2").reshape(h,w)
    if (ids&1023).max()>=n or (ids&0xf000).any():
        raise ValueError("unsupported OBG tile attributes")
    a=np.zeros((h*8,w*8),np.uint8)
    for y,x in np.ndindex(h,w):
        j=int(ids[y,x]); u=t[j&1023]
        if j&1024:u=u[:,::-1]
        if j&2048:u=u[::-1]
        a[y*8:y*8+8,x*8:x*8+8]=u
    rgb=p[a].copy()
    rgb[a==0]=[226,172,82] # parchment; matching uses gradients
    return rgb

def edge(a):
    g=cv2.GaussianBlur(a.astype(np.float32),(3,3),.6)
    x=cv2.Sobel(g,cv2.CV_32F,1,0,ksize=3)
    y=cv2.Sobel(g,cv2.CV_32F,0,1,ksize=3)
    return np.sqrt(x*x+y*y)

class EncounterIndex:
    def __init__(self,raw,fs,script,map_csv,approved):
        self.maps=collections.defaultdict(list); self.by_zone={}
        with open(map_csv,encoding="utf-8-sig",newline="") as f:
            for r in csv.DictReader(f):
                if r["entry_kind"]!="map_definition" or int(r["zone_id"])<=0 or not r["display_name_jp"]:continue
                zid=int(r["zone_id"]); self.maps[r["display_name_jp"]].append(zid);self.by_zone[zid]=r
        self.groups=collections.defaultdict(dict); self.approved=approved
        zone=tid=None
        for op,a in script(raw[slice(*fs["data/prm/encfld.bin"])]):
            if op==105:
                zone=int(a[0]);tid=None
                if zone in self.groups or any(a[1:]):
                    raise ValueError("story-dependent encounter sections require explicit handling")
            elif op==104:
                tid=int(a[0]);self.groups[zone][tid]={"id":tid,"settings":None,"weights":{},"traps":[]}
            elif op==102:
                v=int(a[0]);g=self.groups[zone][tid]
                g.update(settings=v,time_flag=v&7,terrain_mask=(v>>13)&255)
            elif op==103:
                v=int(a[0]);sid=v&4095;weight=(v&32767)>>12;g=self.groups[zone][tid]
                if sid in (38,39,40) or weight==0:g["traps"].append(sid)
                else:g["weights"][sid]=g["weights"].get(sid,0)+weight
        self.rom_ids={t for v in self.groups.values() for t in v}
        self.mismatches=sorted({t for v in self.groups.values() for t,g in v.items()
                                 if t in approved and set(g["weights"])!=approved[t]})

    @staticmethod
    def select(groups,time_zero=None,terrain_mask=None):
        """v4 func_02073ec4: filter time, then terrain; fallback to all time-eligible.
        time_zero is GetTimeOfDay()==0, not an invented wall-clock timestamp.
        An unknown terrain mask leaves all time-eligible groups in the set.
        """
        if time_zero is None and terrain_mask is not None:
            # The terrain fallback is evaluated separately in each time phase.
            ids={g["id"] for phase in (True,False)
                 for g in EncounterIndex.select(groups,phase,terrain_mask)}
            return [g for g in groups if g["id"] in ids]
        ts=[g for g in groups if not ((g["time_flag"]==0 and time_zero is True)
                                    or (g["time_flag"]==1 and time_zero is False))]
        if terrain_mask is None:return ts
        hit=[g for g in ts if g["terrain_mask"]==0 or g["terrain_mask"]&terrain_mask]
        return hit or ts

    def route(self,name,zones=None,time_zero=None,terrain_mask=None):
        zones=sorted(set(self.maps.get(name,[]) if zones is None else zones))
        gs={}; empty=[]; unknown=[]; mismatch=[]
        for z in zones:
            selected=self.select(list(self.groups.get(z,{}).values()),time_zero,terrain_mask)
            if not selected:empty.append(z)
            for g in selected:
                t=g["id"]
                if t not in self.approved:unknown.append(t)
                elif set(g["weights"])!=self.approved[t]:mismatch.append(t)
                else:gs[t]=g
        allgroups=sorted(set(gs)|set(unknown)|set(mismatch))
        sections={self.by_zone[z]["maplist_section_jp"].split(" ")[0] for z in zones}
        settlement=bool(zones) and sections<=set("MCRX") and not allgroups
        if not zones:state="unknown"
        elif unknown or mismatch:state="unapproved-or-conflict"
        elif not gs:state="settlement" if settlement else "no-normal-field-table"
        elif empty:state="mixed-zone"
        elif len(gs)==1:state="single-table"
        else:state="multiple-tables"
        return dict(name=name,zone_ids=zones,table_ids=sorted(gs),table_hex=table_hex(gs),
                    rom_table_ids=allgroups,unapproved_table_ids=sorted(set(unknown)),
                    mismatches=sorted(set(mismatch)),empty_zone_ids=empty,
                    species_ids=sorted({s for g in gs.values() for s in g["weights"]}),
                    table_details=[gs[t] for t in sorted(gs)],state=state,
                    settlement=settlement,approved=not unknown and not mismatch,
                    ready=bool(gs) and not unknown and not mismatch)

class Minimap:
    def __init__(self,raw,fs,script,renderer):
        self.members=dict(json.loads(subprocess.check_output(
            ["node",str(pathlib.Path(renderer)/"gp2_bridge.cjs")],
            input=raw[slice(*fs["data/pack_lv5/minimap.gp2"])])))
        self.assets=collections.defaultdict(set); self.by_zone=collections.defaultdict(set);self.origins={}
        for name,blob in self.members.items():
            if not name.lower().endswith(".bmmp"):continue
            pp=list(script(base64.b64decode(blob)))
            imgs=[a[1]+".obg" for op,a in pp if op==102 and len(a)>1 and a[1]+".obg" in self.members]
            if len(set(imgs))!=1:continue
            offsets=[a for op,a in pp if op==100 and len(a)==2]
            scales=[a[0] for op,a in pp if op==105 and len(a)==1]
            if len(offsets)==1 and len(scales)==1:
                self.origins[imgs[0]]=(tuple(offsets[0]),float(scales[0]))
            for op,a in pp:
                if op==107:
                    z=int(a[0]);self.assets[imgs[0]].add(z);self.by_zone[z].add(imgs[0])
        self.errors={}

    @functools.lru_cache(maxsize=32)
    def template(self,key):
        rgb=decode_obg(base64.b64decode(self.members[key]))
        return edge(cv2.copyMakeBorder(rgb[:,:,0],180,180,256,256,cv2.BORDER_CONSTANT,value=226))

    def match(self,upper,zones):
        # No need to distinguish same-table aliases, or a name with one zone.
        keys=sorted({a for z in zones for a in self.by_zone.get(z,())})
        if not keys:return dict(zones=zones,reason="no-obg")
        q=edge(upper[17:174,:,2]);scores=[]
        if float(np.mean(q))<4:return dict(zones=zones,reason="weak-map-geometry")
        for k in keys:
            try:
                v=self.template(k);m=cv2.matchTemplate(v,q,cv2.TM_CCORR)
                # OpenCV's FFT-normalized variant can exceed one on nearly
                # blank candidate patches. Compute the normalization explicitly.
                h,w=q.shape;integ=cv2.integral(v*v,sdepth=cv2.CV_64F)
                energy=integ[h:,w:]-integ[:-h,w:]-integ[h:,:-w]+integ[:-h,:-w]
                qe=float(np.sum(q.astype(np.float64)**2))
                m=np.divide(m,np.sqrt(np.maximum(energy,0)*qe),out=np.zeros_like(m),where=energy>qe*.10)
                m=np.clip(m,0,1)
                _,score,_,loc=cv2.minMaxLoc(m)
                scores.append((float(score),k,loc))
            except (ValueError,cv2.error) as e:self.errors[k]=str(e)
        if not scores:return dict(zones=zones,reason="unsupported-obg")
        scores.sort(reverse=True);best,key,loc=scores[0]
        margin=best-scores[1][0] if len(scores)>1 else 1.
        candidates=sorted(set(zones)&self.assets[key])
        # A missing/unsupported candidate texture must never be eliminated
        # just because the other texture matched.
        covered={z for _,k,_ in scores for z in self.assets[k]}
        missing=sorted(set(zones)-covered)
        if best<.77 or margin<.12:
            return dict(zones=zones,reason="ambiguous-obg",score=best,margin=margin)
        return dict(zones=sorted(set(candidates)|set(missing)),matched_zones=candidates,
                    unmatched_zones=missing,asset=key,score=best,margin=margin,offset=list(loc),
                    reason="matched-obg")

class FieldGeometry:
    """Field player marker -> ROM minimap -> COL2 triangle footprint.
    COL2 layout is checked before use; fail open to candidate sets, not guesses.
    No assumption that the player's current ground is every nearby spawn point.
    """
    def __init__(self,raw,fs,script,index,minimap):
        from rom_assets import narc,lz
        self.minimap=minimap;self.meshes={};self.errors={}
        self.battle={int(a[0]):(int(a[18]),a[5]) for op,a in script(raw[slice(*fs["data/map/maplist9.bin"])])
                     if op==103 and len(a)>18 and int(a[0])>=30000}
        for z,r in index.by_zone.items():
            code=r["map_code"]
            if not re.fullmatch(r"F\d\d",code):continue
            path=f"data/map/{code}.amdj"
            if path not in fs:continue
            try:
                key=code+"A0000.col2";blob=dict(narc(raw[slice(*fs[path])]))[key]
                b=lz(blob) if blob[0]==16 else blob
                version=struct.unpack_from("<I",b)[0]
                start,end=struct.unpack_from("<II",b,36);nattr,off=struct.unpack_from("<II",b,52)
                count=struct.unpack_from("<I",b,20)[0]
                if version!=3 or start!=60 or (end-start)!=28*count or off+8*nattr!=len(b):
                    raise ValueError("unexpected COL2 structure")
                a=np.frombuffer(b[start:end],dtype=np.dtype([("v","<i2",(3,3)),("n","<i2",(3,)),("flags","<u4")]))
                ix=a["flags"]>>25
                if ix.max()>=nattr:raise ValueError("COL2 attribute index")
                p=np.frombuffer(b[off:],"<u2")[::4].astype(np.int32)
                bz=30000+(p&31)*100+((p>>5)&31)*10+((p>>10)&31)
                v=a["v"].astype(np.float32)/256
                self.meshes[z]=(v[:,:, [0,2]],bz[ix])
            except (KeyError,ValueError,struct.error,IndexError) as e:self.errors[z]=str(e)

    @staticmethod
    def marker(upper):
        a=upper[17:160].astype(np.int16)
        mask=((a.max(2)<95)&((a.max(2)-a.min(2))<65)).astype(np.uint8)
        n,lab,stats,cent=cv2.connectedComponentsWithStats(mask)
        c=[(float(x),float(y+17)) for st,(x,y) in zip(stats[1:],cent[1:])
           if 10<=st[4]<=65 and 3<=st[2]<=10 and 3<=st[3]<=10]
        return c[0] if len(c)==1 else None

    @staticmethod
    def hits(v,x,z):
        a=v[:,0];u=v[:,1]-a;w=v[:,2]-a;q=np.array([x,z])-a
        det=u[:,0]*w[:,1]-u[:,1]*w[:,0];good=np.abs(det)>1e-7
        A=np.divide(q[:,0]*w[:,1]-q[:,1]*w[:,0],det,out=np.full(len(det),-1.),where=good)
        B=np.divide(u[:,0]*q[:,1]-u[:,1]*q[:,0],det,out=np.full(len(det),-1.),where=good)
        return (A>=-.005)&(B>=-.005)&(A+B<=1.005)&good

    def resolve(self,upper,zones,geo):
        if not geo or geo.get("reason")!="matched-obg":return None
        field=[z for z in geo["matched_zones"] if z in zones]
        if not field or any(z not in self.meshes for z in field):return None
        origin=self.minimap.origins.get(geo["asset"])
        if origin is None or origin[1]!=1.:return None
        marker=self.marker(upper)
        if marker is None:return None
        x=marker[0]+geo["offset"][0]-256+8*origin[0][0]
        z=marker[1]+geo["offset"][1]-180-17+8*origin[0][1]
        evidence={}
        for zid in field:
            v,bz=self.meshes[zid]
            hit=np.logical_or.reduce([self.hits(v,x+dx,z+dz) for dx in (-1,0,1) for dz in (-1,0,1)])
            if hit.any():
                ids=sorted(set(map(int,bz[hit])))
                bits=sorted({1<<self.battle[b][0] if b in self.battle and self.battle[b][0]<8 else 0 for b in ids})
                evidence[zid]={"battle_zone_ids":ids,"terrain_masks":bits,
                               "terrain_names":[self.battle[b][1] for b in ids if b in self.battle]}
        return dict(world_xz=[x,z],marker=list(marker),zones=sorted(evidence),
                    terrain_by_zone=evidence,reason="col2-footprint" if evidence else "no-collision-hit")

class VideoOCR(MapOCR):
    @functools.lru_cache(maxsize=4096)
    def rank(self,shape,blob):
        q=np.frombuffer(blob,np.uint8).reshape(shape).astype(np.float32)
        n=float(q.sum());pad=np.pad(q,((4,4),(8,8)));scores={}
        for name,w,h,sp,t in self.templates:
            if abs(t.shape[1]-q.shape[1])>6 or abs(t.shape[0]-q.shape[0])>3:continue
            overlap=float(cv2.matchTemplate(pad,t,cv2.TM_CCORR).max())
            e=max(0.,(n+float(t.sum())-2*overlap)/max(n,float(t.sum()),1))
            scores[name]=min(scores.get(name,2.),e)
        return tuple(sorted(scores.items(),key=lambda x:x[1])[:5])

    def read(self,upper):
        p=panel(upper)
        if p is None:return dict(name=None,reason="no-map-panel")
        q=trim((p.min(2)>130).astype(np.uint8))
        if q is None:return dict(name=None,reason="no-text")
        ranks=self.rank(q.shape,q.tobytes())
        if not ranks:return dict(name=None,reason="no-template")
        name,e=ranks[0]; margin=ranks[1][1]-e if len(ranks)>1 else 1.
        floor=re.match(r"^(.*?)[ 　]+[ＢB]?[０-９0-9]+[ＦF]$",name)
        if e>.25 or (margin<.015 and not floor):return dict(name=None,reason="ambiguous",best=name,error=e,margin=margin)
        if margin<.08:
            # Weak floor digits need independent minimap geometry and repeated
            # OCR. Preserve runner-up names for geometry cross-check.
            siblings=[k for k in self.names if floor and re.match(r"^(.*?)[ 　]+[ＢB]?[０-９0-9]+[ＦF]$",k)
                      and re.match(r"^(.*?)[ 　]+[ＢB]?[０-９0-9]+[ＦF]$",k)[1]==floor[1]]
            return dict(name=name,reason="weak",error=e,margin=margin,
                        alternatives=sorted(set([k for k,v in ranks if v-e<.08]+siblings)))
        return dict(name=name,reason="matched",error=e,margin=margin,alternatives=[name])

class EncounterRouter:
    """Drop immediately on absent panel / cut, reset at route changes.
    No hand labels are consumed. Optional known selector evidence is explicit.
    """
    def __init__(self,ocr,index,minimap,confirm=2,field_geometry=None):
        self.ocr=ocr;self.index=index;self.minimap=minimap;self.confirm=confirm;self.field_geometry=field_geometry
        self.pending=None;self.count=0;self.active=None;self.last_key=None

    def update(self,upper,lower=None,*,time_zero=None,terrain_mask=None):
        obs=self.ocr.read(upper);name=obs["name"];geo=None;ground=None
        if name is not None:
            zones=self.index.maps.get(name,[])
            # Compare actual ROM map geometry for weak OCR and ambiguous
            # names with different encounter behavior.
            if obs["reason"]=="weak":
                az=sorted({z for k in obs["alternatives"] for z in self.index.maps.get(k,[])})
                geo=self.minimap.match(upper,az)
                matched=geo.get("matched_zones",[])
                named={self.index.by_zone[z]["display_name_jp"] for z in matched}
                if geo["reason"]!="matched-obg" or len(named)!=1:name=None
                else:
                    name=next(iter(named));zones=sorted(set(geo["zones"])&set(self.index.maps.get(name,[])))
            elif len(zones)>1 or (self.field_geometry and any(z in self.field_geometry.meshes for z in zones)):
                signatures={tuple(sorted(self.index.groups.get(z,{}))) for z in zones}
                if len(signatures)>1 or (self.field_geometry and any(z in self.field_geometry.meshes for z in zones)):
                    geo=self.minimap.match(upper,zones)
                    if geo["reason"]=="matched-obg":
                        zones=geo["zones"]
                        # Exclude no-asset same-name aliases only when map type
                        # and resource explicitly show they use another map.
            else:geo=None
            if name is not None and self.field_geometry:
                ground=self.field_geometry.resolve(upper,zones,geo)
                if ground and ground["zones"]:
                    # Preserve non-field aliases without evidence. Restrict
                    # field encounter zones using the registered COL2 footprint.
                    zones=sorted(set(ground["zones"])|{z for z in zones if z not in self.field_geometry.meshes})
        if name is None:
            self.pending=None;self.count=0;self.active=None
            result=self.index.route(None)
        else:
            token=(name,tuple(zones))
            if token!=self.pending:self.pending=token;self.count=1;self.active=None
            else:self.count+=1
            if self.count>=self.confirm:self.active=token
            result=self.index.route(name,zones,time_zero,terrain_mask)
            if ground and ground["zones"]:
                ids=set()
                for z,e in ground["terrain_by_zone"].items():
                    for mask in e["terrain_masks"]:
                        for g in self.index.select(list(self.index.groups.get(z,{}).values()),time_zero,mask or None):
                            if g["id"] in self.index.approved:ids.add(g["id"])
                result["player_ground_table_ids"]=sorted(ids)
                result["player_ground_table_hex"]=table_hex(ids)
            if self.active!=token:
                result.update(state="tentative",ready=False,settlement=False)
        scene=bool(field_scene(upper,lower)) if lower is not None else True
        # A readable map is not necessarily active gameplay (menu, dialogue).
        if not scene:result["ready"]=False
        key=(result["name"],tuple(result["zone_ids"]),tuple(result["table_ids"]),result["state"]) if result["ready"] else None
        result.update(ocr=obs,geometry=geo,ground=ground,scene_usable=scene,confirmed=self.active is not None,
                      reset=key!=self.last_key,selector_evidence={"time_zero":time_zero,"terrain_mask":terrain_mask})
        self.last_key=key
        return result

def read_ranges(path):
    """Uncertain labels, hexadecimal table numbers. Never used by inference."""
    lab=None;out=[]
    def seconds(s):
        a=list(map(int,s.split(":")))
        return a[0]*60+a[1] if len(a)==2 else a[0]
    for i,line in enumerate(pathlib.Path(path).read_text(encoding="utf-8-sig").splitlines(),1):
        line=line.strip()
        m=re.match(r"^([0-9A-Fa-f]+)テーブル",line)
        if m:lab=int(m[1],16);continue
        m=re.match(r"^(\d+(?::\d+)?)\s*~\s*(\d+(?::\d+)?)",line)
        if not m:continue
        a,b=m.groups();start=seconds(a);end=seconds(b)
        if ":" not in b and ":" in a:end+=int(a.split(":")[0])*60
        out.append(dict(line=i,start=start,end=end,expected=lab,label_hex=None if lab is None else f"0x{lab:X}",
                        valid=end>=start,source=line))
        lab=None
    return out

def audit(rows,ranges):
    out=[]
    for a in ranges:
        if not a["valid"]:
            out.append(dict(a,status="invalid-reversed-range"));continue
        rr=[x for x in rows if a["start"]<=x["t"]<a["end"]]
        names=collections.Counter(x["name"] for x in rr if x["confirmed"] and x["name"])
        usable=[x for x in rr if x["confirmed"] and x["ready"]]
        hit=sum(a["expected"] in x["table_ids"] for x in usable)
        exact=sum(x["table_ids"]==[a["expected"]] and not x["empty_zone_ids"] for x in usable)
        out.append(dict(a,samples=len(rr),confirmed_names=dict(names),
                        table_ids=sorted({t for x in usable for t in x["table_ids"]}),
                        player_ground_table_ids=sorted({t for x in usable for t in x.get("player_ground_table_ids",[])}),
                        ground_samples=sum(bool(x.get("player_ground_table_ids")) for x in usable),
                        ground_includes_label=sum(a["expected"] in x.get("player_ground_table_ids",[]) for x in usable) if a["expected"] is not None else None,
                        exact_samples=exact if a["expected"] is not None else None,
                        includes_label=hit if a["expected"] is not None else None,
                        usable_samples=len(usable),unknown_samples=sum(not x["confirmed"] for x in rr),
                        settlement_samples=sum(x["settlement"] and x["confirmed"] for x in rr)))
    return out

def build_router(rom,renderer,maps,*,enc_json=None,enc_snapshot=None,confirm=2):
    if (enc_json is None)==(enc_snapshot is None):
        raise ValueError("provide exactly one enc source")
    o=VideoOCR(rom,renderer,maps,enc_json=enc_json,enc_snapshot=enc_snapshot)
    raw,fs,script=read_rom(rom,renderer)
    ix=EncounterIndex(raw,fs,script,maps,o.enc)
    mm=Minimap(raw,fs,script,renderer)
    fg=FieldGeometry(raw,fs,script,ix,mm)
    return EncounterRouter(o,ix,mm,confirm=confirm,field_geometry=fg)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rom",required=True,type=pathlib.Path)
    p.add_argument("--renderer",type=pathlib.Path,default=pathlib.Path(__file__).with_name("renderer"))
    p.add_argument("--maps",required=True,type=pathlib.Path)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument("--enc-json",type=pathlib.Path);g.add_argument("--enc-snapshot",type=pathlib.Path)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument("--video",type=pathlib.Path);g.add_argument("--raw-frames",type=pathlib.Path)
    p.add_argument("--fps",type=float,default=2);p.add_argument("--start",type=float,default=0)
    p.add_argument("--duration",type=float);p.add_argument("--ranges",type=pathlib.Path)
    p.add_argument("--out",type=pathlib.Path,required=True)
    a=p.parse_args()
    if a.fps<=0:raise ValueError("positive fps required")
    cv2.setNumThreads(1)
    route=build_router(a.rom,a.renderer,a.maps,enc_json=a.enc_json,enc_snapshot=a.enc_snapshot)
    o,ix,mm,fg=route.ocr,route.index,route.minimap,route.field_geometry
    a.out.mkdir(parents=True,exist_ok=True)
    args=["ffmpeg","-v","error","-ss",str(a.start),"-i",str(a.video)] if a.video else None
    if args and a.duration is not None:args+=["-t",str(a.duration)]
    if args:args+=["-vf",f"fps={a.fps},scale=512:192:flags=area","-pix_fmt","bgr24","-f","rawvideo","-"]
    proc=subprocess.Popen(args,stdout=subprocess.PIPE) if args else None
    f=proc.stdout if proc else a.raw_frames.open("rb")
    rows=[]
    try:
        with (a.out/"frames.jsonl").open("w",encoding="utf-8") as output:
            i=0
            while True:
                buf=f.read(512*192*3)
                if not buf:break
                if len(buf)!=512*192*3:raise ValueError("partial frame")
                im=np.frombuffer(buf,np.uint8).reshape(192,512,3)
                row=route.update(im[:,:256],im[:,256:]);row["t"]=a.start+i/a.fps;i+=1
                rows.append(row);output.write(json.dumps(row,ensure_ascii=False)+"\n")
        if proc and proc.wait()!=0:raise RuntimeError("ffmpeg failed")
    finally:
        f.close()
        if proc and proc.poll() is None:proc.terminate();proc.wait()
    result=dict(frames=len(rows),state_counts=dict(collections.Counter(x["state"] for x in rows)),
                approved_count=len(o.enc),rom_table_count=len(ix.rom_ids),
                approved_rom_mismatches=ix.mismatches,obg_errors=mm.errors,col2_errors=fg.errors,
                table_ids=sorted({t for x in rows if x["confirmed"] and x["ready"] for t in x["table_ids"]}),
                settlement_names=sorted({x["name"] for x in rows if x["confirmed"] and x["settlement"]}),
                gradient_updates=0)
    (a.out/"summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    if a.ranges:
        (a.out/"audit.json").write_text(json.dumps(audit(rows,read_ranges(a.ranges)),ensure_ascii=False,indent=2),encoding="utf-8")

if __name__=="__main__":main()
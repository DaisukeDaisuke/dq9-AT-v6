import struct as s, collections, pathlib, json, csv, math, hashlib
ROOT=pathlib.Path(__file__).resolve().parent
def u16(b,i):return s.unpack_from('<H',b,i)[0]
def u32(b,i):return s.unpack_from('<I',b,i)[0]
def nitro(b):
    f,fl,a,al=s.unpack_from('<4I',b,0x40);t=b[f:f+fl];out={}
    def walk(i,p):
        o,j,_=s.unpack_from('<IHH',t,(i&4095)*8)
        while t[o]:
            n=t[o];o+=1;name=t[o:o+(n&127)].decode('ascii');o+=n&127
            if n&128:k=u16(t,o);o+=2;walk(k,p+name+'/')
            else:y,z=s.unpack_from('<II',b,a+j*8);j+=1;out[p+name]=(y,z)
    walk(0xf000,'');return out
def narc(b):
    assert b[:4]==b'NARC'; p=16; blocks={}
    while p<len(b):
        size=u32(b,p+4);assert size>=8 and p+size<=len(b);blocks[b[p:p+4]]=b[p+8:p+size];p+=size
    fat=blocks[b'BTAF'];fnt=blocks[b'BTNF'];data=blocks[b'GMIF'];out=[]
    def walk(i,p):
        o,j,_=s.unpack_from('<IHH',fnt,(i&4095)*8)
        while fnt[o] not in (0,255):
            n=fnt[o];o+=1;name=fnt[o:o+(n&127)].decode('ascii');o+=n&127
            if n&128:k=u16(fnt,o);o+=2;walk(k,p+name+'/')
            else:y,z=s.unpack_from('<II',fat,4+j*8);j+=1;out.append((p+name,data[y:z]))
    walk(0xf000,'');return out
def lz(b):
    assert b[0]==0x10,hex(b[0]);n=int.from_bytes(b[1:4],'little');o=4;r=bytearray()
    while len(r)<n:
        flag=b[o];o+=1
        for k in range(8):
            if len(r)>=n:break
            if flag&(128>>k):
                a,c=b[o:o+2];o+=2;length=(a>>4)+3;dist=((a&15)<<8|c)+1
                for j in range(length):r.append(r[-dist])
            else:r.append(b[o]);o+=1
    assert len(r)==n;return bytes(r)
def script(b):
    n,d,dl,_=s.unpack_from('<4I',b);assert 16<=d<=len(b) and d+dl<=len(b);o=16
    for k in range(n):
        op=u16(b,o);count=b[o+2];q=o+((3+(count+3)//4+3)&~3);args=[]
        for i in range(count):
            t=(b[o+3+i//4]>>(2*(i%4)))&3;v=s.unpack_from('<i',b,q+4*i)[0]
            if t==0:
                if v<0:val='' if v==-1 else None
                else:assert v<dl;val=b[d+v:b.index(0,d+v,d+dl)].decode('cp932',errors='backslashreplace')
            elif t==1:val=v
            elif t==2:val=s.unpack_from('<f',b,q+4*i)[0]
            else:raise ValueError((k,t))
            args.append(val)
        yield k,o,op,args
        o=q+count*4
    assert 0<=d-o<=15,(o,d)
def fixed(v):return int(s.unpack('<f',s.pack('<f',v))[0]*4096)
def xyz(vals):
    raw=[fixed(v) for v in vals];return dict(raw=raw,world=[v/4096 for v in raw],chunk=[v//65536 for v in raw],local_raw=[v%65536 for v in raw])
def main():
    rom=(ROOT/'game.nds').read_bytes();fs=nitro(rom)
    def get(p):a,b=fs[p];return rom[a:b]
    maps=[]
    for k,o,op,a in script(get('data/map/maplist9.bin')):
        if op==0x67:maps.append(dict(id=a[0],short=a[4],name=a[2],args=a))
    print('maps',len(maps),'example',maps[:4]); byid={m['id']:m for m in maps}; byshort=collections.defaultdict(list)
    for m in maps:byshort[m['short']].append(m['id'])
    print('short duplicates',[(k,v) for k,v in byshort.items() if len(v)>1][:20]); print('map ranges',collections.Counter(x['id']//10000 for x in maps))
    rows=[];counts=collections.Counter();errors=[];archives=[]
    for p in fs:
        if not p.startswith('data/map/') or not p.endswith(('.ambl','.amdj')):continue
        try:members=narc(get(p))
        except Exception as e:errors.append([p,'archive',repr(e)]);continue
        for name,b in members:
            if not name.endswith(('.bmbl','.bpos')):continue
            try:ins=list(script(lz(b) if b[0]==0x10 else b))
            except Exception as e:errors.append([p,name,repr(e)]);continue
            local=[];src=pathlib.Path(p).stem
            for k,o,op,a in ins:
                counts[op]+=1
                if op not in (0x69,0x72):continue
                j=6+(op==0x72);v=a[j:]; assert len(v) in (8,9,18), (p,name,k,v)
                dest=v[1]; ids=byshort.get(dest,[]) if isinstance(dest,str) else [dest]
                row=dict(archive=p,member=name,instruction=k,offset=o,opcode=op,source_short=src,source_ids=byshort.get(src,[]),dest_ref=dest,dest_ids=ids,dest_shorts=[byid[x]['short'] for x in ids if x in byid],trigger=xyz(a[:3]),trigger_size=a[3:6],trigger_angle=a[6] if op==0x72 else None,warp_type=v[0],flags=v[2:4],spawn=xyz(v[4:7]),facing_raw=fixed(v[7]),optional=v[8] if len(v)>8 else None,party_spawn=[xyz(v[x:x+3]) for x in (9,12,15)] if len(v)==18 else [],args=a)
                rows.append(row);local.append(row)
            archives.append(dict(archive=p,member=name,warp_count=len(local),declared=[a[0] for k,o,op,a in ins if op==0x68]))
    print('scripts',len(archives),'errors',len(errors),errors[:20],'opcodes',counts,'warps',len(rows));print('samples',rows[:3]);print('dest missing',[(r['archive'],r['dest_ref']) for r in rows if not r['dest_ids'] or any(x not in byid for x in r['dest_ids'])][:40]);print('source missing',collections.Counter(r['source_short'] for r in rows if not r['source_ids']));print('capacity mismatch',[(a['archive'],a['member'],a['warp_count'],a['declared']) for a in archives if a['declared'] and sum(a['declared'])!=a['warp_count']][:30])
    out=dict(rom_sha256=hashlib.sha256(rom).hexdigest(),maps=maps,warps=rows,scripts=archives,errors=errors,opcode_counts=dict(counts),special={p:list(script(get(p))) for p in ['data/map/looladata.bin','data/map/riremito.bin','data/map/w_offset.bin']})
    (ROOT/'entrances_raw.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
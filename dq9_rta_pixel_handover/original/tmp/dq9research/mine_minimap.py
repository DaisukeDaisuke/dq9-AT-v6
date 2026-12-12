import json, csv, pathlib, collections, struct, shutil, hashlib
from PIL import Image
from mine_entrances import script, fixed, xyz, nitro
from measure import obg

ROOT=pathlib.Path(__file__).resolve().parent
OUT=pathlib.Path('/mnt/data/dq9_map_database')
def dump(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def csvout(name,rows):
    with (OUT/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def f32(n): return struct.unpack('<f',struct.pack('<f',n))[0]
def quant(raw,scale):
    return int(f32((raw*scale+2048)>>12)/4096)
def lower(q,s):
    lo,hi=-(1<<27),1<<27
    while lo<hi:
        mid=(lo+hi)//2
        if quant(mid,s)<q:lo=mid+1
        else:hi=mid
    return lo
def axis(n,origin,sign,scale):
    result=[]
    for p in range(n):
        q=(p-origin)*sign; lo,hi=lower(q,scale),lower(q+1,scale)
        assert lo<hi and quant(lo,scale)==q and quant(hi-1,scale)==q and quant(lo-1,scale)<q and quant(hi,scale)>q
        result.append([q,lo,hi])
    return result
def main():
    OUT.mkdir(exist_ok=True); (OUT/'images').mkdir(exist_ok=True)
    raw=json.loads((ROOT/'entrances_raw.json').read_text(encoding='utf-8'))
    maps=raw['maps']; byshort=collections.defaultdict(list); byid={m['id']:m for m in maps if m['id']}
    for m in maps:
        if m['id']:byshort[m['short'].upper()].append(m['id'])
    images={}
    for p in sorted((ROOT/'minimap').glob('*.obg')):
        img=obg(p); h,w=img.shape[:2]; Image.fromarray(img).save(OUT/'images'/f'{p.stem}.png'); images[p.stem]={'file':f'images/{p.stem}.png','width':w,'height':h,'obg_sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    configs={}; group_candidates=collections.defaultdict(list); table=[]
    for p in sorted((ROOT/'minimap').glob('*.bmmp')):
        ins=list(script(p.read_bytes())); key=p.stem; one={op:a for _,_,op,a in ins if op in (100,105,109)}
        scale=fixed(one[105][0]); off=[int(a) for a in one[100]]; mode=one.get(109,[None])[0]; sign=-1 if mode==4 else 1
        layers={a[0]:a[1] for _,_,op,a in ins if op==102}; groups=[]; placements=[]
        for _,_,op,a in ins:
            if op in (107,108):
                g={'kind':'direct' if op==107 else 'placed','ids':a if op==107 else a[2:]}
                if op==108:g['fixed_marker_xz_raw']=[fixed(x) for x in a[:2]]
                groups.append(g)
                for id in g['ids']:group_candidates[id].append({'key':key,'kind':g['kind']})
            if op==104:
                layer,imageid,x,z=a; name=layers[imageid]; im=images[name]
                origin=[-8*(off[0]+x),-8*(off[1]+z)]
                # Pixel coords are relative to each original image. For mode 4,
                # vertical world coordinate is -Y; ordinary modes use +Z.
                placements.append({'layer':layer,'image':name,'image_tile_offset':[x,z],'origin_px':origin,'horizontal_axis':'X','vertical_axis':'Y' if mode==4 else 'Z','vertical_sign':sign,'lut_x':axis(im['width'],origin[0],1,scale),'lut_v':axis(im['height'],origin[1],sign,scale)})
                table.append(dict(map_key=key,image=name,width=im['width'],height=im['height'],scale_declared=one[105][0],scale_raw=scale,scale_effective=scale/4096,world_per_pixel=4096/scale,origin_x=origin[0],origin_v=origin[1],vertical_axis='Y' if mode==4 else 'Z',vertical_sign=sign,mode_override=mode if mode is not None else '',direct_map_ids=';'.join(map(str,byshort.get(key.upper(),[])))))
        configs[key]={'source':p.name,'scale_declared':one[105][0],'scale_raw':scale,'origin_tiles':off,'mode_override':mode,'map_ids_exact_name':byshort.get(key.upper(),[]),'groups':groups,'images':placements,'instructions':ins}
    dump('minimaps.json',{'images':images,'configs':configs,'axis_lut_row':['mini','raw_min_inclusive','raw_max_exclusive']});csvout('minimaps.csv',table)
    # Retain every map row, including reserved id=0. Never turn placed marker groups into coordinate transforms.
    for m in maps:
        m['minimap_exact_key']=next((k for k in configs if k.upper()==m['short'].upper()),None)
        m['minimap_group_candidates']=group_candidates.get(m['id'],[])
    for r in raw['warps']:
        r['source_ids']=byshort.get(r['source_short'].upper(),[])
        if isinstance(r['dest_ref'],str):r['dest_ids']=byshort.get(r['dest_ref'].upper(),[])
        r['dest_shorts']=[byid[i]['short'] for i in r['dest_ids'] if i in byid]
    special=[]
    for k,o,op,a in raw['special']['data/map/looladata.bin']:
        if op==103:special.append({'kind':'zoom','source':'looladata.bin','instruction':k,'offset':o,'dest_ids':[a[4]],'spawn':xyz(a[6:9]),'args':a})
    for k,o,op,a in raw['special']['data/map/riremito.bin']:
        if op==102:special.append({'kind':'evac' if a[2] else 'evac_no_fixed_destination','source':'riremito.bin','instruction':k,'offset':o,'source_ids':[a[0]],'dest_ids':[a[2]] if a[2] else [],'spawn':xyz(a[4:7]) if a[2] else None,'args':a})
    rom=(ROOT/'game.nds').read_bytes(); fs=nitro(rom); a,b=fs['data/map/ineventdata3.bin']; ev=list(script(rom[a:b]));raw['special']['data/map/ineventdata3.bin']=ev
    for k,o,op,a in ev:
        if op==102:special.append({'kind':'inevent_record','source':'ineventdata3.bin','instruction':k,'offset':o,'dest_ids':[a[2]],'spawn':xyz(a[6:9]),'args':a,'semantics':'candidate fields; runtime use not validated'})
    dump('entrances.json',{'rom_sha256':raw['rom_sha256'],'maps':maps,'warps':raw['warps'],'special_records':special,'special_raw':raw['special'],'scripts':raw['scripts'],'errors':raw['errors']})
    rows=[]
    for r in raw['warps']:
        p=r['spawn']; rows.append(dict(source=r['source_short'],source_ids=';'.join(map(str,r['source_ids'])),destination=r['dest_ref'],dest_ids=';'.join(map(str,r['dest_ids'])),world_x=p['world'][0],world_y=p['world'][1],world_z=p['world'][2],raw_x=p['raw'][0],raw_y=p['raw'][1],raw_z=p['raw'][2],chunk_x=p['chunk'][0],chunk_y=p['chunk'][1],chunk_z=p['chunk'][2],local_x_raw=p['local_raw'][0],local_y_raw=p['local_raw'][1],local_z_raw=p['local_raw'][2],warp_type=r['warp_type'],archive=r['archive'],member=r['member'],offset=r['offset']))
    csvout('entrances.csv',rows)
    csvout('maps.csv',[dict(id=m['id'],short=m['short'],name=m['name'],exact_minimap=m['minimap_exact_key'] or '',direct_group_candidates=';'.join(g['key'] for g in m['minimap_group_candidates'] if g['kind']=='direct'),placed_group_candidates=';'.join(g['key'] for g in m['minimap_group_candidates'] if g['kind']=='placed')) for m in maps])
    summary={'maps_rows':len(maps),'nonzero_map_ids':len(byid),'warps':len(rows),'resolved_warp_destinations':sum(bool(r['dest_ids']) for r in raw['warps']),'distinct_warp_destination_ids':len({i for r in raw['warps'] for i in r['dest_ids']}),'scripts':len(raw['scripts']),'parse_errors':len(raw['errors']),'minimap_configs':len(configs),'images':len(images),'exact_name_maps':sum(bool(m['minimap_exact_key']) for m in maps),'direct_group_maps':sum(any(g['kind']=='direct' for g in m['minimap_group_candidates']) for m in maps if m['id']),'scales':dict(collections.Counter(str(c['scale_raw']) for c in configs.values())),'mode_overrides':dict(collections.Counter(str(c['mode_override']) for c in configs.values())),'special_records':dict(collections.Counter(r['kind'] for r in special)),'axis_lut_rows':sum(len(p['lut_x'])+len(p['lut_v']) for c in configs.values() for p in c['images'])}
    dump('summary.json',summary); print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
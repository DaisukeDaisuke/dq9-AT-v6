"""DQ9 native upper-screen dictionary OCR and encounter-table routing.

Requires the original reproduction kit's renderer/rom_assets.py and GP2
bridge. Font layout, panel geometry and dictionary method are based on
dq9-AT-V3's pinned dq9-AT source (6d9ad00ee1be5cd669bc3b32621deff2b4a53038).
No runtime game memory or frame number is used.
"""
import base64, csv, json, pathlib, struct, subprocess, sys
from collections import defaultdict
import cv2
import numpy as np


def read_rom(rom, renderer):
    sys.path.insert(0, str(renderer))
    from rom_assets import nitro, script
    raw = pathlib.Path(rom).read_bytes()
    fs = nitro(raw)
    return raw, fs, script


def glyphs(raw, fs, renderer):
    result = {}
    for path in ('data/pack/font.gp2', 'data/pack_lv5/font_lv5.gp2'):
        members = json.loads(subprocess.check_output(
            ['node', str(pathlib.Path(renderer)/'gp2_bridge.cjs')],
            input=raw[slice(*fs[path])]))
        for name, data in sorted(members):
            if not name.lower().endswith(('.mes','.pac','.nftr')): continue
            b = base64.b64decode(data)
            for stream in (b, bytes(x for i,x in enumerate(b[5:]) if i%9 != 8), b[5:]):
                if len(stream)<16: continue
                gb,w,h,_,n,ct,bt = struct.unpack_from('<HBBHHII',stream)
                if not (4<=w<=64 and 4<=h<=64 and gb==(w*h+7)//8 and 0<n<=10000 and
                        16<=ct<bt<=len(stream) and 2*n<=bt-ct<=2*n+8 and bt+n*gb<=len(stream)): continue
                chars = stream[ct:ct+2*n].decode('cp932',errors='replace')
                if len(chars)!=n: continue
                for i,c in enumerate(chars):
                    g=np.unpackbits(np.frombuffer(stream[bt+i*gb:bt+(i+1)*gb],np.uint8),bitorder='little')[:w*h].reshape(h,w)
                    result.setdefault((w,h),{}).setdefault(c,g)
                break
    return result


def panel(upper):
    if upper.shape!=(192,256,3): raise ValueError('native upper BGR image required')
    b,g,r=upper.astype(np.float32).transpose(2,0,1)
    brown=(r>=35)&(r<155)&(r>g*1.05)&(g>b*1.1)
    def run(y):
        right=253
        while right>=249 and not brown[y,right]:right-=1
        if right<249:return None
        left=right
        while left>80 and brown[y,left-1]:left-=1
        return left,right
    a,z=run(2),run(13)
    if a is None or z is None or min(a[1]-a[0],z[1]-z[0])<37 or abs(a[0]-z[0])>3:return None
    left,right=max(a[0],z[0]),min(a[1],z[1]);xs=slice(left+2,right-2)
    gold=(r>150)&(r>g*1.08)&(g>b*1.15)
    if brown[[0,15],xs].mean()<.8 or gold[[1,14],xs].mean()<.65:return None
    crop=upper[2:14,left:right+1]
    if (crop[1:11].min(2)>150).sum()<12:return None
    return crop


def trim(mask):
    yy,xx=np.nonzero(mask)
    return mask[yy.min():yy.max()+1,xx.min():xx.max()+1] if len(xx) else None


def field_scene(upper,lower):
    """V3 scene heuristic, independent of actor memory; unknown is not empty."""
    b,g,r=upper[20:172:4,2:254:4].astype(np.int16).transpose(2,0,1)
    if ((r>100)&(r>g+15)&(g>b+20)).mean()<.72:return False
    a=lower.astype(np.int16);white=(a.min(2)>170)&((a.max(2)-a.min(2))<45)
    lines=wide=0
    for row in white[4:188,1:255]:
        ix=np.flatnonzero(np.diff(np.r_[False,row,False]));runs=ix[1::2]-ix[::2];best=runs.max(initial=0)
        lines+=best>=45;wide+=best>=90
    return wide<2 and lines<6


class MapOCR:
    def __init__(self,rom,renderer,map_csv,enc_json=None,enc_snapshot=None):
        raw,fs,script=read_rom(rom,renderer)
        self.names=defaultdict(set)
        with open(map_csv,encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                if row['entry_kind']!='map_definition':continue
                name=row['display_name_jp'].strip()
                if name:self.names[name].add(int(row['zone_id']))
        self.rom_tables=defaultdict(dict)
        current=tid=None
        for op,a in script(raw[slice(*fs['data/prm/encfld.bin'])]):
            if op==105:current=int(a[0]);tid=None
            elif op==104:tid=int(a[0]);self.rom_tables[current][tid]=set()
            elif op==103:
                packed=int(a[0]);sid=packed&4095
                if ((packed&32767)>>12)>0 and sid not in (38,39,40):self.rom_tables[current][tid].add(sid)
        self.enc=None;self.enc_source=None
        if enc_json is not None:
            with open(enc_json,encoding='utf-8') as f:doc=json.load(f)
            if not isinstance(doc.get('main'),dict):raise ValueError('enc.json main required')
            self.enc={int(k):{int(x['monsterId']) for x in row['data'] if not x['trapMonster'] and float(x['percent'])>0 and int(x['end'])>=int(x['start'])} for k,row in doc['main'].items()}
            self.enc_source='enc.json '+str(doc.get('version','unknown'))
        elif enc_snapshot is not None:
            self.enc={int(k):set(map(int,v.split(','))) for k,v in (item.split(':') for item in pathlib.Path(enc_snapshot).read_text(encoding='utf-8').strip().split(';'))}
            self.enc_source='GitHub enc.json 1.0.1 positive-species snapshot'
        self.templates=[]
        for (w,h),lookup in glyphs(raw,fs,renderer).items():
            if h>12:continue
            for name in self.names:
                for spacing in (0,1):
                    width=len(name)*(w+spacing)-spacing
                    if width>256 or any(c not in lookup and c not in ' 　' for c in name):continue
                    t=np.zeros((h,width),np.uint8)
                    for i,c in enumerate(name):
                        if c in lookup:t[:,i*(w+spacing):i*(w+spacing)+w]=lookup[c]
                    t=trim(t)
                    if t is not None:self.templates.append((name,w,h,spacing,t.astype(np.float32)))
        if not self.templates:raise RuntimeError('No ROM name templates')

    def read(self,upper):
        p=panel(upper)
        if p is None:return {'name':None,'reason':'no-map-panel'}
        q=trim((p.max(2)>220).astype(np.uint8))
        if q is None:return {'name':None,'reason':'no-text'}
        scores={};q=q.astype(np.float32);n=float(q.sum())
        for name,w,h,spacing,t in self.templates:
            if abs(t.shape[1]-q.shape[1])>6 or abs(t.shape[0]-q.shape[0])>3:continue
            # Compare both missing and surplus white pixels, including template
            # pixels outside observed bounds. Do not normalize away short names.
            pad=np.pad(q,((4,4),(8,8)))
            if t.shape[0]>pad.shape[0] or t.shape[1]>pad.shape[1]:continue
            overlap=float(cv2.matchTemplate(pad,t,cv2.TM_CCORR).max())
            error=max(0.,(n+float(t.sum())-2*overlap)/max(n,float(t.sum()),1))
            scores[name]=min(scores.get(name,2.),error)
        ranked=sorted(scores.items(),key=lambda x:x[1])
        if not ranked:return {'name':None,'reason':'no-template'}
        name,error=ranked[0];margin=ranked[1][1]-error if len(ranked)>1 else 1.
        if error>.25 or margin<.08:return {'name':None,'reason':'ambiguous','best':name,'error':error,'margin':margin}
        return {'name':name,'reason':'matched','error':error,'margin':margin,'zone_ids':sorted(self.names[name])}

    def candidates(self,name):
        """Exact display-name join. Same-name zone variants -> union, no guessing.

        With enc.json, intersect approved table IDs and audit species sets.
        Without it, the caller explicitly gets an unapproved ROM-only result.
        """
        tables={};mismatches=[]
        for zone in self.names.get(name,()):
            for tid,ids in self.rom_tables.get(zone,{}).items():
                if self.enc is not None:
                    allowed=self.enc.get(tid)
                    if allowed is None:continue
                    if allowed!=ids:mismatches.append(tid);continue
                tables[tid]=sorted(ids)
        return {'name':name,'table_ids':sorted(tables),'species_ids':sorted(set().union(*map(set,tables.values()))) if tables else [],'mismatches':sorted(set(mismatches)),'approved':self.enc is not None}


class MapRouter:
    """Two consecutive recognized names; immediately suspend on any ambiguity.

    Reset temporal detector state on transitions/gaps, don't reuse stale IDs.
    """
    def __init__(self,ocr,confirm=2):self.ocr=ocr;self.confirm=confirm;self.pending=None;self.count=0;self.active=None
    def update(self,upper,lower=None):
        obs=self.ocr.read(upper) if lower is None or field_scene(upper,lower) else {'name':None,'reason':'not-field'}
        name=obs['name'];old=self.active
        if name is None:self.pending=None;self.count=0;self.active=None
        elif name!=self.pending:self.pending=name;self.count=1;self.active=None
        else:
            self.count+=1
            if self.count>=self.confirm:self.active=name
        result=self.ocr.candidates(self.active) if self.active else {'name':None,'table_ids':[],'species_ids':[],'approved':False,'mismatches':[]}
        # Unknown/non-encounter maps never invoke a model with an empty bank.
        return {**result,'ocr':obs,'reset':old!=self.active,'ready':result['approved'] and bool(result['species_ids']) and not result['mismatches']}
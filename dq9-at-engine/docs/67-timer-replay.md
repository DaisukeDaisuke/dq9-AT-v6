# 67 付録　映像・ROMからの再計算

> 以下は `3c7a081` 時点の旧設定用。現行の外部時計による再計算は[68章](68-external-pickup-timer.md)を参照。`scan` の差し替えや冒頭からの映像集計は不要。

[本文](67-new-game-timer.md)の検査用。`dq9-at-engine/` から実行。実装の変更・新しい既定値の提案ではない。出力は作業用、ROMや動画をGitに置かない。録画は `qJJclQfjXu8` のMP4。

```sh
ROM=../../tool/baserom_dqix_jpn.nds
VIDEO=$(printf '%s' ../../tool/*qJJclQfjXu8*.mp4)
OUT=$(mktemp -d)
python3 -B route_floor.py "$ROM" examples/route-evidence.json --scenario-out "$OUT/clock.json"
python3 -B rom/renderer/bank.py "$ROM" "$OUT/route.npz" --zones 20001 20002 20003 20004 20005 20006 20038 7101 7102 7103 7104 7105 7301 7302 7303 7304 7305 7306 7307 7402
python3 -B live.py "$VIDEO" "$OUT/route.npz" --rom "$ROM" --start 4701 --seconds 39 --scenario "$OUT/clock.json" > "$OUT/live.jsonl"
```

## 屋外のAT

`Online` に入れるのは再取得した矢印、地図、マーカー、敵の検出・追跡。既定ログの `at` は入力しない。`scan` をこのプロセスの当該セッションでだけ 0 に置換するのは、**区間に満了がない**という本文の条件を検査するため。`sweep:0` は `Approach.seeds` が要求する未使用の構造体を一つ作るためだけで、`Sweep.tick` は呼ばず位相に意味を持たせない。矢印の偶奇や生成時計、レーンの支持関係は残す。

```sh
python3 -B - "$ROM" "$VIDEO" "$OUT" <<'PY'
import json, sys
from pathlib import Path
from collections import defaultdict
from validation.check_approach_cut import (Assets, Online, Motion, route, resources,
    load_behaviours, ordinary_profiles, frames, direction, joint, numbers, read_offsets)
from live import relative_box
from field import Unresolved
rom, video, out = map(Path, sys.argv[1:])
records = [json.loads(x) for x in (out/'live.jsonl').read_text().splitlines()]
assert records[0]['pts'] == 4701 and len(records) == 585
cues = [(t,direction(b)) for t,(_,b) in frames(str(video),4701,39)]
assets = Assets(rom)
maps = resources(rom,[20005,20006,7402])
rules = load_behaviours(rom)
extra = dict(motion=Motion(assets),entries=route(rom,assets),profiles=ordinary_profiles(rom,0))

def show(s):
    c = s.clocked
    print('Z B A', sorted(joint(s,13)))
    gaps, live, paths = (defaultdict(set) for _ in range(3))
    for l in c.lanes:
        for f,n in l.rows.items():
            born = tuple(m.born for m in f.actors)
            for (y,*ages),mask in read_offsets(n,born,include_entry=True).items():
                for a in numbers(mask):
                    z = a-y
                    gaps[a].update((z-w,w) for _,bits,w in l.sources if z>=w and bits >> (z-w) & 1)
                    p = l.walk.path
                    paths[a].add((p.phase,p.start_ms,p.profile,p.cue_offset))
                    seen = []
                    for m,d in zip(f.actors,ages):
                        sp, = {k for k,w in c.model.by_id[m.group]['entries'] if w and
                               (c.model.species[m.group,k] >> (a-d)) & 1}
                        seen.append((c.model.nodes[m.birth]['id'],sp,a-d))
                    live[a].add(tuple(sorted(seen)))
    for a in sorted(gaps):
        print(a,'F05 end,g',sorted(gaps[a]),'paths',sorted(paths[a]),'live',sorted(live[a]))

def replay(upper,lo=0,hi=8,omit=False):
    print('run',upper,lo,hi,omit)
    cfg = json.loads((out/'clock.json').read_text())
    cfg['entry_window'] = [180,upper]
    cfg['gaps']['F05>F06'] = list(range(lo,hi+1))
    cfg['clocked']['sweep']['phases'] = [dict(sweep=0)]
    s = Online(maps,cfg,rules,**extra)
    c = s.clocked
    c.scan = lambda sweep,ms: (0,)
    source = iter(cues)
    for r in records:
        t = r['pts']; cut = round(t,3)
        for p,g in source:
            c.cue(p,g)
            if p>=t-1e-6: break
        assert abs(t-p)<1e-6
        last = cut==4734.933
        hit = [] if last and omit else r['objects']
        result = s.observe(r['map'],t,r['player_xz'],hit)
        if s.blocked:
            print(cut,result['status'],'last solved',s.last)
            return
        if last and omit:
            c.solve([])
            print('without last sighting',sorted(numbers(s.bits)))
            print('box before padding',relative_box(r['objects'][0]))
            # 既に同種に束縛済みのtrack 13のみ。右端の矩形だけを動かす感度検査。
            from field import Sight
            o, = r['objects']
            assert o['track']==13
            u,v = o['foot']
            for du in (-2,0,2):
                sp,x0,x1,z0,z1 = relative_box(dict(o,foot=[u+du,v]))
                pad = cfg['clocked']['foot_margin']
                test = Sight(sp,(x0-pad,x1+pad,z0-pad,z1+pad),c.first[13],13)
                masks = 0
                for l in c.lanes:
                    rows,_ = c.model.join(l.rows,[],l.walk.xyz,[test])
                    for n in rows.values(): masks |= n.bits
                    if upper==3000 and du==0:
                        x,_,z = l.walk.xyz
                        print('relative',[(m.pos[0]-x,m.pos[2]-z) for f in l.rows for m in f.actors if 13 in m.tracks])
                print('du',du,sorted(numbers(masks)))
            return
        if cut in (4716.067,4721.8,4725.933,4729.667,4733.2,4733.333,4734.8,4734.933):
            print(cut,s.bits.bit_count(),sorted(numbers(s.bits)) if s.bits.bit_count()<=20 else '')
        if last: show(s)
    print('pending',sorted({len(l.walk.pending) for l in c.lanes}))
    c.solve([])
    print('diagnostic only',sorted(numbers(s.bits)))

for args in [(3000,), (3000,0,8,True), (5179,), (20179,), (20179,4,11), (20179,0,11),
             (20179,0,8,True), (20179,4,11,True)]:
    try: replay(*args)
    except Unresolved as e: print('unresolved',e)
PY
```

## 新規作成からの映像の積算

60 Hz の両画面を一度ずつ走査する。`V` は残した映像秒であって、エミュレータの値でも ROM の時計を直接観測した値でもない。差分は**現フレームまで**の15枚。暗いだけの場面や本当は時計が進む静止画も見積りから落ちる。反対に圧縮ノイズ、演出、ロードの前後も通り得るので本文の損失条件が必要。`B` は広めに囲った戦闘周辺に属する `V` の内数で、戦闘の厳密な合計時間ではない。

```sh
python3 -B - "$VIDEO" <<'PY'
import subprocess, sys, numpy as np
vf = 'crop=1920:720:0:0,scale=256:96:flags=fast_bilinear,format=gray'
cmd = ['ffmpeg','-loglevel','error','-threads','4','-i',sys.argv[1],'-t','4760',
       '-vf',vf,'-f','rawvideo','-']
with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
    prev = np.zeros((96,256),dtype='i2')
    data = []
    for sec in range(4760):
        buf = proc.stdout.read(60*96*256)
        x = np.frombuffer(buf,dtype='u1').reshape(60,96,256).astype('i2')
        d = np.abs(np.diff(x,axis=0,prepend=prev[None]))
        prev = x[-1]
        y = x.reshape(60,96,2,128)
        data.append(np.column_stack((y.std((1,3)).max(1), (d>=12).sum((1,2)), y.mean((1,3)))))
    assert proc.wait()==0
contrast, changed, left, right = np.vstack(data).T
t = np.arange(len(left))/60
print('black, sky', t[(t>=58)&(np.maximum(left,right)<.1)][0], t[(t>=60)&(left>.5)][0])
scope = (t>=67)&((t<840)|(t>=1012))
active = np.convolve(changed>=12,np.ones(15),'full')[:len(t)]>0
battle = np.zeros(len(t),bool)
for a,b in [(185,232),(1570,1705),(1730,1855),(2620,2805),(2950,3130),(3470,3510),(3670,4010)]:
    battle |= (t>=a)&(t<b)
for end in [840,1012,1207,2200,3200,4000,4401,4429,4701,4716,4718,4740]:
    base = (t<end)&scope&(contrast>7)
    v = (base&active).sum()/60
    b = (base&active&battle).sum()/60
    print(end, 'base %.2f V %.2f B %.2f stress %.2f' % (base.sum()/60,v,b,.97*(v-b)+.80*b))
for k in (5,7,10,15):
    print('contrast',k, ((t<4701)&scope&(contrast>k)&active).sum()/60)
keep = scope & active & (contrast>7)
for rate in (1., .98, .97, np.where(battle,.80,.97)):
    elapsed = np.cumsum(keep*rate/60)
    print('inspection only',np.searchsorted(elapsed,[1799,1808,3599,3609])/60)
PY
```

目視は別に `ffmpeg -i "$VIDEO" -t 4760 -vf 'fps=2:start_time=0,scale=320:180:flags=fast_bilinear' -q:v 3 -start_number 0 "$OUT/v%05d.jpg"` の上120行。番号 `2t` は約 `t` 秒、境界フレームの検出には使わない。先頭を1秒間隔、全体を10秒間隔、本文の採取操作の照合区間は0.5秒間隔で見る。`4734.733…4735.2` は別に `monster_match.frames` で下画面を再確認。

## JPN ROM と外部タイマーの突合

`REF` は [DQIX/dq9RespawnTimer](https://github.com/DQIX/dq9RespawnTimer/tree/4936f528523da238b3ac9bf5d244b827cd3fafba) の同コミットの作業ツリー。v4 `dq9-code.py` の `config/jpn` のアドレスに従い、展開した提供ROMでも ARM の直接 BL 先と初期値を検査する。リテラル領域も含む範囲検索で、分岐条件は本文のソースと突き合わせる。

```sh
python3 -B - "$ROM" "$REF/data/pickup-reference.json" <<'PY'
import json, sys
from pathlib import Path
from struct import unpack_from
from rom.rom_assets import blz, u32, nitro, narc, script
from consumers import ordinary_profiles
b = Path(sys.argv[1]).read_bytes(); f = nitro(b)
def get(k): return b[slice(*f['data/'+k])]
print([v[:6] for op,v in script(get('map/maplist9.bin')) if op==103 and v[0]==0x1905])
ev = dict(narc(get('evspt_lv5/ev21500.pac')))['ev21500.bin']
print(list(script(ev))[:5],list(script(get('movie/movielist.bin'))))
ref = json.loads(Path(sys.argv[2]).read_text())['areas']
for s in range(8):
    d = ordinary_profiles(sys.argv[1],s)
    r = {}
    for a in ref:
        if a['areaIndex']>=98: continue
        q = a['profilesBySpringGroup'][str(s)] if a['profileKind']=='spring-group' else a['fixedProfile']
        r[a['areaIndex']] = q['respawnCount'],q['respawnGroupRaw'],q['activePointCount']
    assert d==r and len(d)==87
    print(s,sorted(set(p for p,_,_ in d.values())),[sum(k%p==0 for p,_,_ in d.values()) for k in (30,60,90)])
o,_,base,n = unpack_from('<4I',b,32); arm = blz(b[o:o+n])
a = unpack_from('<8I',b,u32(b,0x50)+32*17)
lo,hi = unpack_from('<II',b,u32(b,0x48)+8*a[6]); ov = blz(b[lo:hi])
assert u32(arm,0x0208f31c-base)==0x42700000
for data,addr,start,size in [(arm,base,0x208f320,0x1f4),(arm,base,0x208f588,0x3d0),
    (ov,a[1],0x218c2a8,0x1504),(ov,a[1],0x218d7b4,0x498),(arm,base,0x208fa7c,0x204)]:
    for pc in range(start,start+size,4):
        w = u32(data,pc-addr)
        to = pc+8+((w&0x7fffff)-(w&0x800000))*4
        if w>>24&15==11 and to in (0x2003c30,0x2010064,0x208f304,0x208f320,0x208f514,
                                  0x208f588,0x218d7b4,0x208f2f8): print(hex(pc),hex(to))
PY
```

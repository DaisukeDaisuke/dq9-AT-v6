"""Generate the portable entry AT catalog from the JPN ROM and v4 ARM relocs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from map_load import CATALOG, MapLoads


# Return addresses, not BL addresses. ARM overlays share address ranges.
ROLES = {
    0x02031eb4:'scaled_roll', 0x0207cfec:'container',
    0x020409d0:'npc_timer', 0x0203ccf0:'npc_sprite', 0x0208fbd8:'marker',
    0x02041224:'npc_move_timer', 0x02041334:'npc_move_timer',
    0x02041634:'npc_move', 0x020416e8:'npc_move',
    0x02079ed8:'monster_move', 0x02074b50:'node_selection',
    0x02075134:'group', 0x02075150:'group', 0x020751a0:'species',
    0x0208f7a4:'pickup', 0x0208f7e4:'pickup', 0x0208f814:'pickup',
    0x0202de30:'camera',
}


def callers(arm9):
    result = {'rand':[], 'scaled_roll':[]}
    targets = {'0x02003c30':'rand','0x02031ea8':'scaled_roll'}
    for file in sorted(arm9.rglob('relocs.txt')):
        module = file.parent.name if file.parent != arm9 else 'arm9'
        with file.open() as f:
            for line in f:
                m = re.match(r'from:(0x\w+) kind:arm_call to:(0x\w+) module:main\b',line)
                if not m or m[2] not in targets:
                    continue
                lr = int(m[1],16)+4
                result[targets[m[2]]].append(dict(module=module,lr=f'0x{lr:08x}',
                                                 role=ROLES.get(lr,'other')))
    if [len(result[k]) for k in ('rand','scaled_roll')] != [79,12]:
        raise ValueError('expected JPN ARM9 config and overlays')
    return result


def build(rom, arm9):
    db = MapLoads(rom)
    lr = callers(arm9)
    counts = Counter()
    for row in db.maps.values():
        if 'unresolved' in row:
            draws = None
            counts[row['unresolved']] += 1
        else:
            draws = db.load(row['key']).draws
            counts['fixed' if len(draws)==1 else 'conditional'] += 1
        row['load_draws'] = draws
        row['fixed_draws'] = draws[0] if draws and len(draws)==1 else None
    for dest,row in db.zoom.items():
        row['landing_draws'] = db.zoom_load(dest).draws
        row['uncollected_landing_draws'] = db.zoom_load(dest,uncollected=True).draws
    first = json.loads((CATALOG.parents[1]/'examples/shrine-loads.json').read_text())
    return dict(schema=1, rom_sha1=db.sha1, rng='0x02003c30',
                scope='Normal successful load components only; conditional sets are outer bounds. '
                      'Exclude prior field, actions, overlapping movement, pickup sweeps and events.',
                counts=dict(counts), callers=lr, zoom=db.zoom,
                first_shrine=dict(conditions=first, **db.route(first)), maps=db.maps)


def encode(data):
    # One line per map for local diffs and direct lookups with rg.
    fields = {k:v for k,v in data.items() if k != 'maps'}
    header = json.dumps(fields,ensure_ascii=False,indent=2)[:-2]
    rows = [f'    "{k}": '+json.dumps(v,ensure_ascii=False,separators=(',',':'))
            for k,v in data['maps'].items()]
    return header+',\n  "maps": {\n'+',\n'.join(rows)+'\n  }\n}\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rom',type=Path)
    parser.add_argument('arm9',type=Path,help='v4 config/jpn/arm9 directory')
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    data = build(args.rom,args.arm9)
    text = encode(data)
    if json.loads(text) != json.loads(json.dumps(data)):
        raise ValueError('catalog roundtrip failed')
    if args.check:
        if CATALOG.read_text(encoding='utf-8') != text:
            raise SystemExit('stale map catalog')
    else:
        CATALOG.parent.mkdir(exist_ok=True)
        CATALOG.write_text(text,encoding='utf-8')
    print(len(data['maps']),data['counts'],len(data['zoom']),'zoom destinations')

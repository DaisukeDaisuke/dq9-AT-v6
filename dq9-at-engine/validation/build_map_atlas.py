"""Generate the portable entry AT catalog from the JPN ROM and v4 ARM relocs."""
import argparse
from collections import Counter
from itertools import product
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
    0x02079a84:'monster_reaction', 0x02079b04:'monster_reaction',
    0x02075134:'group', 0x02075150:'group', 0x020751a0:'species',
    0x0208f7a4:'pickup', 0x0208f7e4:'pickup', 0x0208f814:'pickup',
    0x0202de30:'camera',
}


def callers(arm9):
    result = {'rand':[], 'scaled_roll':[]}
    targets = {'0x02003c30':'rand','0x02031ea8':'scaled_roll'}
    for file in sorted(arm9.rglob('relocs.txt')):
        module = file.parent.name if file.parent != arm9 else 'arm9'
        functions = None
        with file.open() as f:
            for line in f:
                m = re.match(r'from:(0x\w+) kind:arm_call to:(0x\w+) module:main\b',line)
                if not m or m[2] not in targets:
                    continue
                if functions is None:
                    symbols = file.with_name('symbols.txt').read_text()
                    functions = [(int(base,16),int(size,16),name) for name,size,base in re.findall(
                        r'^(\S+) kind:function\(arm,size=(0x\w+)\) addr:(0x\w+)',symbols,re.M)]
                pc = int(m[1],16)
                owner, = [name for base,size,name in functions if base<=pc<base+size]
                lr = pc+4
                role = ROLES.get(lr,'other') if module=='arm9' else 'other'
                result[targets[m[2]]].append(dict(module=module,lr=f'0x{lr:08x}',role=role,
                                                 bl=m[1],function=owner))
    if [len(result[k]) for k in ('rand','scaled_roll')] != [79,12]:
        raise ValueError('expected JPN ARM9 config and overlays')
    return result


def load_sites(lr):
    """LR chain starts at rand's return address. Wrapper calls count only once."""
    sites = {c['role']:c['lr'] for c in lr['rand'] if c['module']=='arm9'}
    container, = [c['lr'] for c in lr['scaled_roll'] if c['role']=='container']
    return dict(container=sites['scaled_roll']+'/'+container,npc_timer=sites['npc_timer'],
                npc_sprite=sites['npc_sprite'],marker=sites['marker'])


# Alternative control-flow paths share the same draw counter, not extra draws.
PATH_ALIASES = {'container_ttt':'container', 'npc_sprite_type4':'npc_sprite'}


def direct_paths(functions, targets, limits):
    """Enumerate every BL between each adjacent pair, not just one witness."""
    choices = []
    for src,dst in zip(functions,functions[1:]):
        lrs = sorted(lr for lr,target in targets.items() if target==dst and src<=lr-4<limits[src])
        if not lrs:
            raise ValueError(f'missing ARM call {src:#x} -> {dst:#x}')
        choices.append(lrs)
    return product(*choices)


def load_paths(arm9, sites):
    """Resolve the four JPN initialization call chains, outermost LR first."""
    targets = {}
    limits = {}
    for folder in (arm9,arm9/'overlays/ov017'):
        relocs = (folder/'relocs.txt').read_text()
        for pc,target in re.findall(r'^from:(0x\w+) kind:arm_call to:(0x\w+) module:(?:main|overlay\(17\))',relocs,re.M):
            targets[int(pc,16)+4] = int(target,16)
        symbols = (folder/'symbols.txt').read_text()
        for size,base in re.findall(r'kind:function\(arm,size=(0x\w+)\) addr:(0x\w+)',symbols):
            limits[int(base,16)] = int(base,16)+int(size,16)
    # Function entries (JPN), not the USA addresses embedded in symbol names.
    npc = [0x021a3a1c,0x021a3690,0x0203d560]
    routes = dict(container=[0x0207cb6c,0x0207cfc4,0x02031ea8],marker=[0x0208fa7c],
                  npc_timer=npc+[0x020409bc],npc_sprite=npc+[0x0203cccc])
    paths = {}
    for role,chain in sites.items():
        suffix = tuple(int(address,16) for address in reversed(chain.split('/')))
        functions = [0x0219ee70,*routes[role],0x02003c30]
        for lrs in direct_paths(functions,targets,limits):
            if lrs[-len(suffix):]!=suffix:
                raise ValueError(f'{role}: unexpected rand LR chain {lrs}')
            name = role
            if role=='npc_sprite' and lrs[-2]==0x0203d8c8:
                name = 'npc_sprite_type4'
            elif role=='container' and lrs[-3]==0x0207cd68:
                name = 'container_ttt'
            if name in paths:
                raise ValueError(f'{role}: unclassified alternative path {lrs}')
            paths[name] = [f'0x{lr:08x}' for lr in lrs]
    if set(paths)!=sites.keys() | PATH_ALIASES.keys():
        raise ValueError('missing JPN load path')
    return paths


def load_lr_bounds(load, sites):
    # Keep zero rows: absent costs must be distinguishable from unaudited sites.
    timers, sprites = zip(*load.npc_sprite_pairs)
    return {sites['container']:[load.containers]*2,
            sites['npc_timer']:[min(timers),max(timers)],
            sites['npc_sprite']:[min(sprites),max(sprites)],
            sites['marker']:list(load.markers)}


def walk_costs(lr):
    """JPN call multiplicities, not counts measured from a particular replay."""
    sites = Counter(c['role'] for group in lr.values() for c in group if c['module']=='arm9')
    for role,count in dict(marker=1,monster_move=1,monster_reaction=2,node_selection=1,
                           group=2,species=1,scaled_roll=1).items():
        if sites[role]!=count:
            raise ValueError(f'unexpected JPN call sites: {role}')
    return dict(scope='Ordinary solo walk, one active field. No events or other callers. '
                      'Task gates apply at the point of the test, not from the first dark frame.',
                per_executed_roll=dict(marker=1,monster_move=1,node_selection=1,group=1,species=1),
                queue_head_3=dict(generation_draws=0,pickup_sweep_draws=0),
                single_field_generation_call_bounds=[0,3],
                wait_gate=dict(source_mode=1,allowed_states_at_cut=[1,2,4],all_source_actors=True,
                               max_wait_age_plus_remaining_effective_ms=4000,
                               age_for_states_2_and_4_ms=0,normal_target_draws=0))


def build(rom, arm9):
    db = MapLoads(rom)
    lr = callers(arm9)
    sites = load_sites(lr)
    counts = Counter()
    for row in db.maps.values():
        if 'unresolved' in row:
            draws = None
            counts[row['unresolved']] += 1
        else:
            load = db.load(row['key'])
            draws = load.draws
            row['load_lr_bounds'] = load_lr_bounds(load,sites)
            counts['fixed' if len(draws)==1 else 'conditional'] += 1
        row['load_draws'] = draws
        row['fixed_draws'] = draws[0] if draws and len(draws)==1 else None
        if draws:
            row['load_bounds'] = [draws[0],draws[-1]]
            if 'markers' in row:
                untouched = db.load(row['key'],uncollected=True).draws
                row['uncollected_load_bounds'] = [untouched[0],untouched[-1]]
    for dest,row in db.zoom.items():
        row['landing_draws'] = db.zoom_load(dest).draws
        row['uncollected_landing_draws'] = db.zoom_load(dest,uncollected=True).draws
    first = json.loads((CATALOG.parents[1]/'examples/shrine-loads.json').read_text())
    return dict(schema=1, rom_sha1=db.sha1, rng='0x02003c30',
                scope='Normal successful load components only; conditional sets are outer bounds. '
                      'Exclude prior field, actions, overlapping movement, pickup sweeps and events.',
                counts=dict(counts), callers=lr, load_lr_chains=sites,
                load_task_lr_paths=load_paths(arm9,sites), load_task_lr_aliases=PATH_ALIASES,
                walk_costs=walk_costs(lr),
                walk_edges=db.walk_edges, zoom=db.zoom,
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

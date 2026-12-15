"""Static AT costs of JPN zone initialization. No movie or emulator inputs.

MapLoads compiles a ROM. Atlas evaluates its portable JSON equivalent.
Unknown conditions produce outer domains, not chosen NPC placements.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
from itertools import product
import json
from pathlib import Path

from rom.rom_assets import fixed, lz, narc, nitro, script


CATALOG = Path(__file__).with_name('data')/'map-entry-at.json'


def containers(files, key):
    """One draw for each registered container with a nonempty rank."""
    if key+'.bin' not in files:
        return 0
    counts = {}
    for table in ('randTBox.bin','randTTT.bin'):
        rows = list(script(files[table]))
        capacity, = [v[0] for op,v in rows if op==106]
        ranks = [(v[0]>>26)&31 for op,v in rows if op==105]
        if len(ranks)>capacity:
            raise ValueError('distribution capacity')
        counts[table] = Counter(ranks)
    total = 0
    for op,v in script(files[key+'.bin']):
        if op==103:
            kind = v[1]>>4 & 7
            if kind in (1,2,3,4):
                table = 'randTBox.bin' if kind==4 else 'randTTT.bin'
                total += counts[table][v[0]&65535]>0
    return total


def progress(t):
    return 1000*t[0] + 10*t[1] + t[2]


def placement_rules(rows, zone):
    """Keep only predicates that change presence. No graphics or coordinates.

    A matching conditional placement in another zone unlinks the old ID.
    A base declaration for another zone skips it. See 0206c010/c0f8/c2c0.
    """
    rules = defaultdict(list)
    params = [None]*128
    for op, raw in rows:
        # Script::ExecuteSingleInstruction overwrites only the supplied
        # parameters. A few short opcode 5 rows still read slots 7 and 8.
        params[:len(raw)] = raw
        condition = {}
        if op == 3:
            if raw[0] != zone:
                continue
            i = 0
        elif op == 4:
            condition['story'] = raw[:3]
            i = 4
        elif op in (5, 21, 14):
            if op in (5, 21):
                k = 0 if op == 5 else 2
                t = list(map(int,raw[k:k+6]))  # Script::Parameter::ToInt
                condition['span'] = [progress(t[:3]),progress(t[3:])]
            i = {5:7, 14:3, 21:9}[op]
            if op != 5:
                condition['quest'] = raw[:2]
        elif op == 17:
            if len(raw) < 9:
                continue  # 0206d4e0:39 returns before any mutation
            n = (len(raw)-7)//2
            i = 2*n+1
            tests = {str(raw[j]):bool(raw[j+1]) for j in range(0,2*n,2)}
            if any(int(f)>>16 not in (1,2) for f in tests):
                continue
            condition['flags'] = tests
        elif op in (6,7,8,9,10,11,12,13,15,16,18,19,20,22):
            continue  # modifiers, not registration
        else:
            raise ValueError(f'unknown placement opcode {op}')
        if i and int(params[i-1]) in (0,1):
            condition['night'] = bool(int(params[i-1]))
        npc = int(params[i+1])
        present = int(params[i]) == zone and len(raw) > i+2
        if not condition:
            rules.pop(npc,None)
        if not present and npc not in rules:
            continue
        if present and rules.get(npc) == [{'present':True}]:
            continue
        rules[npc].append(dict(present=present,**condition))
    return rules


def validate_conditions(story, night, flags, inactive_quests):
    if story is not None and (len(story)!=3 or any(type(x) is not int or not 0<=x<=255 for x in story)):
        raise ValueError('expected chapter, step, substep')
    if (night is not None and type(night) is not bool) or type(inactive_quests) is not bool:
        raise ValueError('expected boolean day/night and quest assumptions')
    if any(not isinstance(k,str) or not k.isdecimal() or type(v) is not bool for k,v in flags.items()):
        raise ValueError('expected decimal flag keys and boolean values')


def membership(rules, story, night, flags, inactive_quests):
    """Project the placement list to (necessary, possible) membership."""
    validate_conditions(story,night,flags,inactive_quests)
    score = progress(story) if story is not None else None
    return _membership(rules,story,score,night,flags,inactive_quests)


def _membership(rules, story, score, night, flags, inactive_quests):
    required, possible = set(), set()
    for npc, changes in rules.items():
        for c in changes:
            if night is not None and c.get('night',night) != night:
                continue
            uncertain = night is None and 'night' in c
            if score is None:
                uncertain |= 'story' in c or 'span' in c
            elif 'story' in c and tuple(c['story']) != tuple(story):
                continue
            elif 'span' in c and not c['span'][0] <= score <= c['span'][1]:
                continue
            if 'quest' in c:
                if inactive_quests and c['quest'][1] != -1:
                    continue
                uncertain |= not inactive_quests
            tests = c.get('flags',{})
            if any(k in flags and flags[k] != v for k,v in tests.items()):
                continue
            uncertain |= not tests.keys() <= flags.keys()
            if c['present']:
                possible.add(npc)
                if not uncertain:
                    required.add(npc)
            else:
                required.discard(npc)
                if not uncertain:
                    possible.discard(npc)
    return required, possible


def npc_draws(sprites, required, possible, guest_slots=()):
    """One timer per definition plus sprite phase except for 3D types 2/5."""
    totals = {(0,0)}
    for npc in possible:
        if npc in guest_slots:
            # Inn guest not present, ordinary, or custom model (type 4).
            totals |= {(n+1,s+d) for n,s in totals for d in (0,1)}
        else:
            added = {(n+1,s+sprites[npc]) for n,s in totals}
            totals = added if npc in required else totals | added
    return tuple(sorted(totals))


def placement_pairs(npcs, story, night, flags, inactive_quests):
    """Union totals, not individual NPCs, across shared load conditions."""
    validate_conditions(story,night,flags,inactive_quests)
    rules = {i:v['rules'] for i,v in npcs.items()}
    sprites = {i:v['sprite'] for i,v in npcs.items()}
    guests = {i for i,v in npcs.items() if v.get('guest')}
    changes = [c for seq in rules.values() for c in seq]
    if story is None:
        # Exact triples and packed range predicates are different: two
        # distinct triples can have the same score. () matches no exact row.
        cuts = {0}
        stories = set()
        for c in changes:
            if 'span' in c:
                lo,hi = c['span']
                cuts.update((lo,hi+1))
            if 'story' in c:
                stories.add((tuple(c['story']),progress(c['story'])))
        stories.update(((),score) for score in cuts)
    else:
        stories = [(story,progress(story))]
    nights = (False,True) if night is None and any('night' in c for c in changes) else (night,)
    missing = sorted({k for c in changes for k in c.get('flags',{})} - flags.keys())
    pairs = set()
    for bits in product((False,True),repeat=len(missing)):
        state = {**flags, **dict(zip(missing,bits))}
        for (triple,score),dark in product(stories,nights):
            ids = _membership(rules,triple,score,dark,state,inactive_quests)
            pairs.update(npc_draws(sprites,*ids,guests))
    return tuple(sorted(pairs))


@dataclass(frozen=True)
class Load:
    key: str
    containers: int
    npc_sprite_pairs: tuple
    markers: tuple

    @property
    def draws(self):
        return sorted({self.containers+n+s+m for n,s in self.npc_sprite_pairs
                       for m in range(self.markers[0], self.markers[1]+1)})


def walk_edges(db, get, behaviours):
    """Ordinary solo exits on the approach. Never infer a total from load costs."""
    from rta_birth_relation import read_groups
    result = {}
    for src,dst in [('F05','F06'),('F06','D04')]:
        exits = []
        for name,blob in narc(get('map/'+src+'.ambl')):
            if not name.endswith('.bmbl'):
                continue
            for op,v in script(lz(blob) if blob[0]==16 else blob):
                if op==114 and v[8]==dst:
                    exits.append(v)
        exit_row, = exits
        if exit_row[6:8] != [0,0]:
            raise ValueError('expected unrotated automatic exit')
        # func_0201ce80 + IsPointInBoundingBox: inclusive Q12 corners.
        center = list(map(fixed,exit_row[:3]))
        half = [fixed(x)//2 for x in exit_row[3:6]]
        groups = read_groups(get('prm/encfld.bin'),db.zones[src])
        species = sorted({s for g in groups for s,w in g['entries'] if w})
        # 02078998: only high=3 or low=2 actually calls rand. Reject
        # unsupported movement modes instead of assigning them zero.
        if not species or any(behaviours[s].mode!=1 or behaviours[s].high not in (0,1,2)
                              or behaviours[s].low not in (0,1) for s in species):
            raise ValueError('unexpected field reaction or movement mode')
        result[src+'>'+dst] = dict(
            exit_box_q12=[[x-h,x+h] for x,h in zip(center,half)],
            source_species=species, source_reaction_draws=0,
            source_mode=1,
            destination_nonmarker_draws=db.load(dst,mode='no_markers').draws,
            destination_uncollected_draws=db.load(dst,uncollected=True).draws,
            total_draws=None)
    return result


class Atlas:
    """Evaluate a compiled JPN map entry by short name or decimal ID."""
    def __init__(self, catalog=CATALOG):
        data = json.loads(Path(catalog).read_text(encoding='utf-8'))
        if data['schema'] != 1:
            raise ValueError('unsupported map catalog')
        self.sha1 = data['rom_sha1']
        self.maps = data['maps']
        self.zones = {m['key']:int(z) for z,m in self.maps.items()}
        self.zoom = data['zoom']
        self.walk_edges = data.get('walk_edges',{})
        self.walk_costs = data.get('walk_costs',{})
        self.first_shrine = data.get('first_shrine')

    def check_rom(self, data):
        if hashlib.sha1(data).hexdigest() != self.sha1:
            raise ValueError('map atlas does not match ROM')

    def load(self, key, story=None, night=None, *, flags=None, inactive_quests=False,
             uncollected=False, spring=None, mode='normal'):
        zone = self.zones.get(key,key)
        row = self.maps[str(zone)]
        if 'unresolved' in row:
            raise ValueError(f"{key}: {row['unresolved']}")
        if type(uncollected) is not bool or mode not in ('normal','no_markers','npc_only'):
            raise ValueError('invalid load conditions')
        if spring is not None and (type(spring) is not int or spring not in range(8)):
            raise ValueError('invalid spring group')
        npcs = row.get('npc',{})
        pairs = placement_pairs(npcs,story,night,{} if flags is None else flags,inactive_quests)
        markers = (0,0)
        if mode == 'normal' and 'markers' in row:
            bounds = row['markers'] if spring is None else [row['markers'][spring]]
            markers = (min(v[0] for v in bounds) if uncollected else 0,max(v[1] for v in bounds))
        boxes = 0 if mode == 'npc_only' else row['containers']
        return Load(row['key'],boxes,pairs,markers)

    def zoom_load(self, destination, **conditions):
        """Landing initialization only. The source field can still update."""
        return self.load(self.zoom[str(destination)]['zone'],**conditions)

    def route(self, steps):
        if not steps:
            raise ValueError('empty load route')
        totals = {0}
        loads = []
        for step in steps:
            load = self.load(**step)
            totals = {n+d for n in totals for d in load.draws}
            loads.append(dict(**asdict(load), draws=load.draws))
        return dict(loads=loads, load_draws=sorted(totals))


class MapLoads(Atlas):
    def __init__(self, rom):
        b = Path(rom).read_bytes()
        self.sha1 = hashlib.sha1(b).hexdigest()
        fs = nitro(b)
        def get(path):
            return b[slice(*fs['data/'+path])]
        zones = [v for op,v in script(get('map/maplist9.bin')) if op==103 and v[0]]
        self.zones = {v[4]:v[0] for v in zones}
        self.maps = {}
        treasure = dict(narc(get('scenario/treasure.nsarc')))
        items = dict(narc(get('scenario/flditem.pac')))
        bias = {v[0]:v[1:] for op,v in script(items['fldbias.bin']) if op==103}
        archives = {}
        for path,addr in fs.items():
            if path.startswith('data/scenario/') and path.endswith('.npc'):
                prefix = Path(path).stem
                files = dict(narc(b[slice(*addr)]))
                definitions = {}
                for op,a in script(files[prefix+'npc.bin']):
                    if op != 3 or a[1] not in (0,1,2,5) or a[0] in definitions:
                        raise ValueError('unsupported NPC definition')
                    definitions[a[0]] = a[1] not in (2,5)
                archives[prefix] = definitions,list(script(files[prefix+'place.bin']))
        for v in sorted(zones,key=lambda v:v[0]):
            zone,key = v[0],v[4]
            row = self.maps[str(zone)] = dict(key=key,name=v[2],kind=v[3])
            if v[3] in (4,6):
                row['unresolved'] = 'battle_scene' if v[3]==4 else 'generated_grotto'
                continue
            row['containers'] = containers(treasure,key)
            prefix = 'F' if key.startswith('F') else key[:3]
            if prefix in archives:
                definitions,rows = archives[prefix]
                npc = {}
                for i,rules in sorted(placement_rules(rows,zone).items()):
                    guest = 50101<=zone<=50523 and 1<=i<=63
                    if guest or i in definitions:
                        npc[str(i)] = dict(sprite=definitions.get(i,False),rules=rules)
                        if guest:
                            npc[str(i)]['guest'] = True
                if npc:
                    row['npc'] = npc
            if key == 'R01M07':
                # 0208f168 scans eight bits each for special areas 98/99.
                row['markers'] = [[0,16]]*8
            elif key+'flditem.bin' in items:
                areas = [a for op,a in script(items[key+'flditem.bin']) if op==102]
                if any(v[0]>=98 or v[2]!=1 for v in areas):
                    raise ValueError('unhandled field item area')
                # 0208f168: one 02003c30 (LR 0208fbd8) per active marker bit.
                # Sum in the same spring group, not independent per-area maxima.
                per_area = {}
                for v in areas:
                    profiles = [v[5:8] if v[4]==8 else bias[v[4]][3*g:3*g+3] for g in range(8)]
                    per_area[str(v[0])] = [list(p[1:3]) for p in profiles]
                if len(per_area)!=len(areas):
                    raise ValueError('duplicate field item area')
                bounds = [[sum(p[g][i] for p in per_area.values()) for i in (0,1)] for g in range(8)]
                if any(hi for lo,hi in bounds):
                    row['markers'] = bounds
                    row['marker_area_uncollected_bounds'] = {
                        k:v[:1] if all(b==v[0] for b in v) else v for k,v in per_area.items()}
        if len(self.zones)!=len(zones) or len(self.maps)!=len(zones):
            raise ValueError('duplicate map identifier')
        from reaction import read_behaviours
        self.walk_edges = walk_edges(self,get,read_behaviours(get('prm/fld_mons_data.bin')))
        self.zoom = {str(v[0]):dict(name=v[2],zone=v[4],key=self.maps[str(v[4])]['key'],
                                     xyz_q12=[int(x*4096) for x in v[6:9]])
                     for op,v in script(get('map/looladata.bin')) if op==103}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('rom',help='JPN ROM or - for the bundled JSON')
    p.add_argument('steps',type=Path,help='JSON list of ordinary loads or NPC rebuilds')
    args = p.parse_args()
    db = Atlas() if args.rom == '-' else MapLoads(args.rom)
    print(json.dumps(db.route(json.loads(args.steps.read_text())),indent=2))

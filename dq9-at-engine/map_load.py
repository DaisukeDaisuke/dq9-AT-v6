"""ROM-only AT draws of successful ordinary JPN zone initialization.

These are components, not time-based estimates of all draws between maps.
Unknown flag/quest tests give an outer domain, never a chosen placement.
"""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from rom.rom_assets import narc, nitro, script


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
    if len(t) != 3 or any(type(x) is not int or not 0 <= x <= 255 for x in t):
        raise ValueError('expected chapter, step, substep')
    return 1000*t[0] + 10*t[1] + t[2]


def placements(rows, zone, story, night, flags, inactive_quests):
    """Project the placement list to membership, not position or priority.

    A conditional placement in another zone unlinks the old ID. A base
    declaration for another zone merely skips it. See 0206c010/c0f8/c2c0.
    """
    now = progress(story)
    if type(night) is not bool or type(inactive_quests) is not bool:
        raise ValueError('expected explicit day/night and quest assumptions')
    if any(not isinstance(k,str) or not k.isdecimal() or type(v) is not bool
           for k,v in flags.items()):
        raise ValueError('expected decimal flag keys and boolean values')
    required, possible = set(), set()
    for op, a in rows:
        uncertain = False
        if op == 3:
            if a[0] != zone:
                continue
            i = 0
        elif op == 4:
            if tuple(a[:3]) != tuple(story):
                continue
            i = 4
        elif op in (5, 21, 14):
            if op in (5, 21):
                k = 0 if op == 5 else 2
                if not progress(a[k:k+3]) <= now <= progress(a[k+3:k+6]):
                    continue
            i = {5:7, 14:3, 21:9}[op]
            if op != 5:
                # 0206cbcc / 0206cf58: no started/completed/unlocked quests.
                # Otherwise widen instead of assuming a quest outcome.
                if inactive_quests and a[1] != -1:
                    continue
                uncertain = not inactive_quests
        elif op == 17:
            # Packed flag, expected truth value pairs, then time/zone/id/pose.
            n = (len(a)-7)//2
            if n < 1:
                raise ValueError('short NPC flag command')
            i = 2*n+1
            tests = [(str(a[j]), bool(a[j+1])) for j in range(0,2*n,2)]
            if any(k in flags and flags[k] != v for k,v in tests):
                continue
            uncertain = any(k not in flags for k,_ in tests)
        elif op in (6,7,8,9,10,11,12,13,15,16,18,19,20,22):
            continue  # modifiers, not registration
        else:
            raise ValueError(f'unknown placement opcode {op}')
        if i and a[i-1] in (0,1) and a[i-1] != night:
            continue
        npc = a[i+1]
        if a[i] == zone and len(a) > i+2:
            possible.add(npc)
            if not uncertain:
                required.add(npc)
        else:
            required.discard(npc)
            if not uncertain:
                possible.discard(npc)
    return required, possible


def npc_draws(data, required, possible):
    """One timer per declaration, plus sprite phase except for 3D types 2/5."""
    costs = Counter()
    for op, a in data:
        if op != 3 or a[1] not in (0,1,2,3,5):
            raise ValueError('unsupported NPC definition')
        if a[0] in possible:
            costs[a[0], a[1] not in (2,5)] += 1
    totals = {(0,0)}
    for npc in possible:
        sprites = costs[npc,True]
        count = sprites + costs[npc,False]
        added = {(n+count,s+sprites) for n,s in totals}
        totals = added if npc in required else totals | added
    return tuple(sorted(totals))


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


class MapLoads:
    def __init__(self, rom):
        b = Path(rom).read_bytes()
        fs = nitro(b)
        def get(path):
            return b[slice(*fs['data/'+path])]
        self.zones = {v[4]:v[0] for op,v in script(get('map/maplist9.bin')) if op==103 and v[0]}
        self.treasure = dict(narc(get('scenario/treasure.nsarc')))
        self.items = dict(narc(get('scenario/flditem.pac')))
        self.npcs = {Path(k).stem:b[slice(*addr)] for k,addr in fs.items()
                     if k.startswith('data/scenario/') and k.endswith('.npc')}

    def markers(self, key, uncollected, spring):
        """Unknown occupancy: count active bits, not timer visits (0208f168)."""
        filename = key+'flditem.bin'
        if filename not in self.items:
            return (0,0)
        bias = {v[0]:v[1:] for op,v in script(self.items['fldbias.bin']) if op == 103}
        ends = []
        for group in range(8) if spring is None else [spring]:
            if type(group) is not int or group not in range(8):
                raise ValueError('invalid spring group')
            lo = hi = 0
            for op,v in script(self.items[filename]):
                if op != 102:
                    continue
                if v[0] >= 98 or v[2] != 1:
                    raise ValueError('special pickup area not supported')
                _,minimum,capacity = v[5:8] if v[4]==8 else bias[v[4]][3*group:3*group+3]
                lo += minimum if uncollected else 0
                hi += capacity
            ends.append((lo,hi))
        return min(v[0] for v in ends),max(v[1] for v in ends)

    def load(self, key, story, night, *, flags=None, inactive_quests=False,
             uncollected=False, spring=None, mode='normal'):
        zone = self.zones[key]
        prefix = 'F' if key.startswith('F') else key[:3]
        if prefix not in self.npcs or 0xc3b5 <= zone <= 0xc55b or key == 'R01M07':
            raise ValueError(f'unsupported ordinary zone: {key}')
        if type(uncollected) is not bool or mode not in ('normal','no_markers','npc_only'):
            raise ValueError('invalid load conditions')
        files = dict(narc(self.npcs[prefix]))
        ids = placements(script(files[prefix+'place.bin']), zone, story, night,
                         {} if flags is None else flags, inactive_quests)
        pairs = npc_draws(script(files[prefix+'npc.bin']), *ids)
        markers = self.markers(key,uncollected,spring) if mode == 'normal' else (0,0)
        boxes = 0 if mode == 'npc_only' else containers(self.treasure,key)
        return Load(key,boxes,pairs,markers)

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


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('rom',type=Path)
    p.add_argument('steps',type=Path,help='JSON list of ordinary loads or NPC rebuilds')
    args = p.parse_args()
    print(json.dumps(MapLoads(args.rom).route(json.loads(args.steps.read_text())),indent=2))

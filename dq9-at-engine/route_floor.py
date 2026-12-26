"""Carry a necessary AT lower bound over reviewed, disjoint field episodes.

Unknown draws may occur anywhere BETWEEN pairs. This is an outer relaxation,
not a reconstruction of the field, and never assumes order of first sightings.
"""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

from map_load import Atlas, containers
from pickup_timer import attach_timer
from rta_birth_relation import birth_guards, read_groups
from shrine import Tape


def unordered(start, masks, reverse=False):
    """Earliest finish or latest start over all permutations, disjoint pairs."""
    # A bit denotes the species draw; its preceding group consumes another bit.
    dp = {0:start}
    for subset in range(1,1<<len(masks)):
        options = []
        for j,mask in enumerate(masks):
            if not subset & (1<<j):
                continue
            edge = dp[subset^(1<<j)]
            if reverse:
                possible = mask & ((1<<(edge+1))-1)
                if possible:
                    options.append(possible.bit_length()-3)
            else:
                possible = mask >> (edge+2)
                if possible:
                    options.append(edge+1+(possible & -possible).bit_length())
        if not options:
            raise ValueError('incomplete tape or inconsistent observations')
        dp[subset] = (max if reverse else min)(options)
    return dp[len(dp)-1]


def common_gain(steps,lo,hi):
    """Cover initial AT by constant-finish intervals, not independent replays."""
    blocks = []
    while lo<=hi:
        finish = lo
        for offset,masks in steps:
            finish = unordered(finish+offset,masks)
        right = finish
        for offset,masks in reversed(steps):
            right = unordered(right,masks,True)-offset
        if right<lo:
            raise AssertionError('inverse lost the earliest witness')
        right = min(right,hi)
        blocks.append((lo,right,finish))
        lo = right+1
    return min(end-last for _,last,end in blocks),blocks


def episode_load(episode, atlas):
    """Lower bound for one documented normal load, not every empty field."""
    if 'load' not in episode and not episode.get('load_on_entry',False):
        return 0
    return min(atlas.load(episode['zone']).draws)


def analyze(rom,data,loads=False,*,atlas=None,tape_cap=0):
    from rom.rom_assets import nitro, narc, script
    lo,hi = data['initial']
    if not 0<=lo<=hi<=3000 or not data['origin']:
        raise ValueError('expected a common origin and initial AT within 0..3000')
    b = rom.read_bytes()
    fs = nitro(b)
    enc = b[slice(*fs['data/prm/encfld.bin'])]
    names = {v[0]:v[4] for op,v in script(b[slice(*fs['data/map/maplist9.bin'])]) if op==103}
    if atlas is not None:
        if loads:
            raise ValueError('atlas already includes containers')
        atlas.check_rom(b)
    treasure = dict(narc(b[slice(*fs['data/scenario/treasure.nsarc'])])) if loads else {}
    # Padding only to read beyond an initial AT of 3000, not a later upper bound.
    tape = Tape(data['seed'],max(hi+1024, tape_cap))

    @lru_cache(None)
    def mask(zone,species):
        if not species:
            return tape.mask() & ~2
        groups = read_groups(enc,zone)
        guards = {pair for attr in range(256) for tod in (0,1)
                  for pair in birth_guards(groups,attr,tod,{species})}
        if not guards:
            raise ValueError(f'species {species} unavailable in {zone}')
        result = 0
        for _,a,b,c,d in guards:
            result |= (tape.mask(a,b)<<1) & tape.mask(c,d)
        return result

    rows,steps = [],[]
    floor = lo
    simple = 0
    last = data['start']
    for episode in data['episodes']:
        zone = episode['zone']
        key = names[zone]
        if not episode['reason']:
            raise ValueError('missing field reset evidence')
        load = 'load' in episode or episode.get('load_on_entry',False)
        if atlas is not None:
            offset = episode_load(episode,atlas)
        else:
            offset = containers(treasure,key) if loads and load else 0
        before = floor
        counts = Counter()
        seen = episode.get('seen',[[episode.get('load')]])
        if not seen or ('load' in episode and 'seen' in episode):
            raise ValueError('expected observations or a separate map load')
        for pts,*ids in seen:
            if not last<pts<data['end'] or (0 in ids and len(seen)>1):
                raise ValueError('overlap or unresolved cross-frame identity')
            last = pts
            # Credit at most the simultaneous maximum per species in this
            # empty-start episode. Recompute from its start, never from a
            # previous minimum that chose an arbitrary birth order.
            counts |= Counter(ids)
            masks = tuple(mask(zone,s) for s in counts.elements())
            floor = unordered(before+offset,masks)
            rows.append(dict(pts=pts,map=key,required=list(counts.elements()),
                             episode_load=offset,lower=floor,reason=episode['reason']))
        steps.append((offset,masks))
        simple += offset+2*len(masks)
    gain,blocks = common_gain(steps,lo,hi)
    return dict(origin=data['origin'],seed=data['seed'],initial=[lo,hi],until=data['end'],
                successful_loads=loads or atlas is not None,rows=rows,draw_count_only=simple,lower=floor,
                **({'load_source':'atlas','rom_sha1':atlas.sha1} if atlas is not None else {}),
                minimum_gain=gain,intervals=blocks,certified=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('rom',type=Path)
    p.add_argument('ledger',type=Path)
    loading = p.add_mutually_exclusive_group()
    loading.add_argument('--loads',action='store_true',help='assume successful ordinary container loads')
    loading.add_argument('--atlas-loads',action='store_true',
                         help='assume successful ordinary loads for explicitly tagged ledger entries')
    p.add_argument('--scenario-out',type=Path,help='write conditional clocked approach scenario')
    p.add_argument('--legacy',action='store_true',help='write the chapter 55 observation-cut baseline instead')
    p.add_argument('--pickup-timer',type=Path,help='embed external pickup time bounds in the clocked scenario')
    p.add_argument('--entry-width',type=int,help='diagnostic F05 window size from the unchanged floor')
    args = p.parse_args()
    if args.pickup_timer or args.entry_width is not None:
        if not args.scenario_out or args.legacy:
            p.error('--pickup-timer and --entry-width require a clocked --scenario-out')
        if args.entry_width is not None and args.entry_width<1:
            p.error('--entry-width must be positive')
    data = json.loads(args.ledger.read_text(encoding='utf-8'))
    report = analyze(args.rom,data,args.loads,atlas=Atlas() if args.atlas_loads else None)
    if args.scenario_out:
        template = 'live-hypothesis.json' if args.legacy else 'clocked.json'
        cfg = json.loads(Path(__file__).with_name('examples').joinpath(template).read_text())
        cfg['seed'] = data['seed']
        if args.pickup_timer:
            attach_timer(cfg,args.pickup_timer)
        upper = 3000 if args.entry_width is None else report['lower']+args.entry_width-1
        if report['lower']>upper:
            raise ValueError('conditional approach window exhausted')
        cfg['entry_window'] = [report['lower'],upper]
        cfg['evidence'] = dict(origin=report['origin'],lower=report['lower'],episodes=[])
        if args.atlas_loads:
            cfg['evidence'].update(load_source='atlas',rom_sha1=report['rom_sha1'])
        cfg['scope'] = f'conditional F05 entry <={upper}; NOT implied by first F01 upper bound'
        args.scenario_out.write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':
    main()

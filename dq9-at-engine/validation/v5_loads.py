"""Audit ROM functions against v9 load stages, never produce a live scenario.

Story and day/night from the probe are labels for conditional unit tests only.
No AT or observed count is passed to MapLoads. Report unrelated callers too.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from map_load import MapLoads
from validation.v5_zones import records


STAGE = (0x0219ee70, 0x021a4140)
NPC = (0x0203d560, 0x021a3924)
BOX = (0x0207cb6c, 0x0219f80c)
MARKER = (0x0208fa7c, 0x0219fbf8)
GENERATION = (0x02074568, 0x021a2b40)
COMPONENTS = (0x0207cfec, 0x020409d0, 0x0203ccf0, 0x0208fbd8)


def events(root, name):
    for path in sorted(root.glob(f'[0-9]*/{name}.jsonl')):
        yield from records(path)


def tape(root):
    draws, index = [], {}
    for r in events(root, 'rng'):
        if r['address'] != 0x020eee90:
            continue
        if not r['lcg'] or r['patched'] or r['cpu'] != 0:
            raise ValueError('discontinuous AT stream')
        if not draws:
            index[r['old']] = 0
        if index.get(r['old']) != len(draws) or r['written'] in index:
            raise ValueError('AT state chain mismatch')
        draws.append(r['caller'] if r['lr'] == 0x02031eb4 else r['lr'])
        index[r['written']] = len(draws)
    return draws, index


def windows(root):
    start = None
    for c in events(root, 'calls'):
        site = c['target'], c['lr']
        if site == STAGE and c['stage'] == 0:
            if start is not None:
                raise ValueError('nested zone load')
            start, calls = c, []
        if start is None:
            continue
        if site in (BOX, NPC, MARKER):
            calls.append(site)
            if site == NPC:
                npc = c
        if site == STAGE and c['stage'] == 9:
            if calls not in ([BOX,NPC], [BOX,NPC,MARKER]) or start['zone'] != c['zone']:
                raise ValueError(f'unexpected load at {start["frame"]}')
            yield start,c,npc,MARKER in calls
            start = None
    if start is not None:
        raise ValueError('partial zone load')


def audit(root, rom, *, inactive_quests=False, hide_progress=False):
    db = MapLoads(rom)
    keys = {v:k for k,v in db.zones.items()}
    draws,index = tape(root)
    for start,end,npc,markers in windows(root):
        key = keys[start['zone']]
        story, night = (None,None) if hide_progress else (npc['story'],npc['tod']==0)
        load = db.load(key,story,night,mode='normal' if markers else 'no_markers',
                       inactive_quests=inactive_quests)
        before,after = index[start['at']],index[end['at']]
        counts = Counter(draws[before:after])
        box,n,s,m = (counts.pop(k,0) for k in COMPONENTS)
        fits = (box == load.containers and (n,s) in load.npc_sprite_pairs and
                load.markers[0] <= m <= load.markers[1])
        yield dict(frame=start['frame'], end=end['frame'],key=key,story=npc['story'],night=npc['tod']==0,
                   markers_called=markers, before=before, after=after, observed=[box,n,s,m], fits=fits,
                   npc_pairs=load.npc_sprite_pairs, load_draws=load.draws,
                   other={hex(k):v for k,v in counts.items()})


def hall(root):
    metal = {}
    clock = []
    for c in events(root, 'calls'):
        if (c['target'],c['lr']) == GENERATION and c['zone'] == 7402:
            clock.append((c['frame'],c['dt']))
            if len(clock)==91:
                break
    for r in events(root, 'samples'):
        a = r['actors']
        if a['zone'] != 7402:
            continue
        for m in a['monsters']:
            if m['species'] == 3 and m['spawnTable'] == 30:
                metal.setdefault(m['instance'], a['frame'])
    return dict(first_generation_call=clock[0][0] if clock else None,
                first_91_true_ms=Counter(dt for _,dt in clock), metal_instances=metal)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('rom', type=Path)
    p.add_argument('root', type=Path, help='output directory of v5_zones --replay')
    p.add_argument('--inactive-quests',action='store_true',help='additional conditional comparison')
    p.add_argument('--hide-progress',action='store_true',help='withhold story and day/night from load prediction')
    args = p.parse_args()
    rows = list(audit(args.root,args.rom,inactive_quests=args.inactive_quests,hide_progress=args.hide_progress))
    if not rows:
        raise ValueError('no zone loads')
    summary = dict(inactive_quests=args.inactive_quests, hide_progress=args.hide_progress,
                   windows=len(rows), keys=len({r['key'] for r in rows}),
                   components=[sum(r['observed'][i] for r in rows) for i in range(4)],
                   fit=sum(r['fits'] for r in rows), single=sum(len(r['load_draws'])==1 for r in rows),
                   other=sum(bool(r['other']) for r in rows), **hall(args.root))
    print(json.dumps(dict(summary=summary, loads=rows),ensure_ascii=False))
    if summary['fit'] != len(rows):
        raise SystemExit('unexplained load components')

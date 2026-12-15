"""Audit *all* surviving explanations of F06 sightings, never just the two witnesses.

Re-read arrows from video. Detector records supply only map, markers and objects.
Later support is for diagnosis; it is NOT available at the earlier video times.
"""
import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

from consumers import ordinary_profiles
from field_slide import read_offsets
from live import Online
from map_load import Atlas
from monster_match import frames
from player.approach import direction, route
from player.movement import Motion
from reaction import load_behaviours
from rom.rom_assets import Assets
from run import resources
from shrine import numbers


def history(model,lane,cuts):
    # Back along each supported edge; include the cut index because the
    # original Field keys don't contain player XZ. A merged mask is not a
    # license to attach every birth to every final A.
    seen = set()
    for state,node in lane.rows.items():
        for a in numbers(node.bits):
            stack = [(node,a,len(cuts)-1,state)]
            while stack:
                n,cursor,i,f = stack.pop()
                if (n,cursor,i,f,a) in seen:
                    continue
                seen.add((n,cursor,i,f,a))
                if f is not None and i>=0:
                    t,hits,players = cuts[i]
                    x,_,z = players[lane.walk.path]
                    for hit in hits:
                        actor, = (m for m in f.actors if hit['track'] in m.tracks)
                        yield dict(A=a,pts=t,track=hit['track'],foot=hit['foot'],
                                   id=model.nodes[actor.birth]['id'],born=actor.born,
                                   path=asdict(lane.walk.path),state=actor.state,
                                   relative=[actor.pos[0]-x,actor.pos[2]-z])
                if n.boundary is not None:
                    i -= 1
                for e in n.edges:
                    if e.mask & (1<<cursor):
                        stack.append((e.parent,cursor-e.width,i,n.boundary))


def replay(rom,video,config,records):
    assets = Assets(rom)
    atlas = Atlas()
    atlas.check_rom(rom.read_bytes())
    session = Online(resources(rom,[20005,20006,7402]),config,load_behaviours(rom),
                     motion=Motion(assets),entries=route(rom,assets),atlas=atlas,
                     profiles=ordinary_profiles(rom,config['clocked']['sweep']['spring']))
    c = session.clocked
    source = frames(str(video),records[0]['pts'],records[-1]['pts']-records[0]['pts']+1)
    cuts = []
    kinds = defaultdict(float)
    stats = {}
    seen = set()
    try:
        for r in records:
            t,name = r['pts'],r['map']
            if name=='D04':
                break
            for pts,(_,bottom) in source:
                c.cue(pts,direction(bottom))
                if pts>=t-1e-6:
                    if abs(pts-t)>1e-6:
                        raise ValueError('misaligned capture')
                    break
            else:
                raise ValueError('short capture')
            start = perf_counter()
            result = session.observe(name,t,r['player_xz'],r['objects'])
            elapsed = perf_counter()-start
            if session.blocked:
                raise ValueError((t,result))
            if not result:
                kinds['other'] += elapsed
                continue
            tracks = set(result['tracks'])
            kind = 'first' if name not in stats else 'new' if tracks-seen else 'continuing'
            kinds[kind] += elapsed
            stats[name] = c.model.stats
            seen |= tracks
            if name=='F06':
                hits = [o for o in r['objects'] if o['track'] in tracks]
                cuts.append((t,hits,{l.walk.path:l.walk.xyz for l in c.lanes}))
    finally:
        source.close()
    if not cuts or session.zone!='F06':
        raise ValueError('missing F06 measurements')
    profiles = set()
    for lane in c.lanes:
        for node in lane.rows.values():
            for (y,),bits in read_offsets(node,(),include_entry=True).items():
                for p,source,gap in lane.sources:
                    for a in numbers(bits & (source<<(gap+y))):
                        profiles.add((a,a-y-gap,p.profile,lane.walk.path.profile))
    return dict(current=list(numbers(session.bits)),pts=session.last,stats=stats,seconds=kinds,
                profiles=sorted(profiles),
                records=[item for l in c.lanes for item in history(c.model,l,cuts)])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('rom','video','scenario','records'):
        p.add_argument(key,type=Path)
    p.add_argument('--walk-proof',type=Path)
    args = p.parse_args()
    config = json.loads(args.scenario.read_text())
    if args.walk_proof:
        config['clocked']['walk_proof'] = json.loads(args.walk_proof.read_text())
        config.pop('gaps',None)
    with args.records.open() as stream:
        result = replay(args.rom,args.video,config,list(map(json.loads,stream)))
    print(json.dumps(result))

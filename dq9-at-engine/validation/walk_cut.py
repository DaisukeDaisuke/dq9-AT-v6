"""Chapter 75: compare two F05 cut conventions without changing the live solver.

The exit crossing is a sensitivity test. Retain the same detector evidence and
measure how many modeled draws fall AFTER first contact, not a corrected run.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path

from consumers import ordinary_profiles
from field import Sight
from field_slide import merge, read_offsets
from live import Online, relative_box
from map_load import CATALOG
from monster_match import frames
from player.approach import direction, route
from player.movement import Motion
from reaction import load_behaviours
from rom.rom_assets import Assets
from run import resources
from shrine import numbers


def inside(xyz, box):
    return all(lo<=x<=hi for x,(lo,hi) in zip(xyz,box))


def inspect_tail(c, lane, box, crossed, costs, contact_states):
    """Verify the same one-draw suffix on every edge, before matching sightings."""
    path = lane.walk.path
    ticks = lane.walk.pending
    if not ticks or (path not in crossed and not any(inside(t.xyz,box) for t in ticks)):
        return
    rows = lane.rows
    for tick in ticks:
        after = path in crossed
        following = defaultdict(list)
        for f,node in rows.items():
            for child,edge in c.model.transitions(f,node,tick,{}):
                if after and edge.width!=1:
                    raise ValueError('nonuniform post-contact consumption')
                following[child].append(edge)
        rows = {f:merge(edges) for f,edges in following.items()}
        if after:
            costs[path] += 1
        elif inside(tick.xyz,box):
            crossed[path] = tick.pts
            for f in rows:
                states = tuple(a.state for a in f.actors)
                age = max((f.ms-a.since for a in f.actors if a.state==1),default=0)
                contact_states[path].add((states,age))


def supported(c, parents, hit):
    """Join E to Z on compatible paths. Negative Z-E is diagnostic, not a refund."""
    result = set()
    for lane in c.lanes:
        w = lane.walk.path
        ends = parents[w.home_rule,w.yaw_offset,w.cue_offset]
        rows = lane.rows if hit is None else c.model.join(lane.rows,[],lane.walk.xyz,[hit])[0]
        for node in rows.values():
            for (y,),bits in read_offsets(node,(),include_entry=True).items():
                for a in numbers(bits):
                    z = a-y
                    for d,mask in ends.items():
                        for e in numbers(mask):
                            result.add((a,z-e,d))
    return result


def compare(triples, draws):
    def candidates(offset):
        return sorted({a for a,g,d in triples if g+offset(d) in draws})
    return dict(arrow=candidates(lambda d:0),contact=candidates(lambda d:d),
                envelope=sorted({a for a,g,d in triples if any(g+i in draws for i in range(d+1))}))


def audit(rom, video, scenario, records):
    config = json.loads(scenario.read_text())
    if config['entry_window']!=[180,20179] or config['clocked'].get('gap_scan_ms'):
        raise ValueError('expected chapter 74 window with no explicit gap ticks')
    config['gaps']['F05>F06'] = [0]  # export the unshifted F05 end masks
    catalog = json.loads(CATALOG.read_text())
    edge = catalog['walk_edges']['F05>F06']
    gate = catalog['walk_costs']['wait_gate']
    box = edge['exit_box_q12']
    assets = Assets(rom)
    s = Online(resources(rom,[20005,20006,7402]),config,load_behaviours(rom),
               motion=Motion(assets),entries=route(rom,assets),
               profiles=ordinary_profiles(rom,config['clocked']['sweep']['spring']))
    c = s.clocked
    if not c.window:
        raise ValueError('requires the quiet clock example')
    crossed, costs, parents = {}, Counter(), {}
    contact_states = defaultdict(set)
    solve, seeds = c.solve, c.seeds
    report = {}

    def observe_cut(hits):
        if s.zone=='F05':
            for lane in c.lanes:
                inspect_tail(c,lane,box,crossed,costs,contact_states)
        solve(hits)

    def broad(name):
        for seed in seeds(name):
            if name=='F05':
                yield seed
                continue
            paths = {lane.walk.path for lane in c.lanes}
            if not paths<=crossed.keys():
                raise ValueError('a surviving path never entered the exit box')
            states = {tuple(a.state for a in f.actors) for lane in c.lanes for f in lane.rows}
            at_exit = set().union(*(contact_states[p] for p in paths))
            if not at_exit or any(not set(row)<=set(gate['allowed_states_at_cut'])
                                  for row in states | {key for key,_ in at_exit}):
                raise ValueError('source wait gate not applicable')
            oldest = max(age for _,age in at_exit)
            report.update(paths=len(paths),end_count=s.bits.bit_count(),actor_states=sorted(states),
                          contact_states_and_wait_ms=sorted(at_exit),
                          contact_safe_ms=gate['max_wait_age_plus_remaining_effective_ms']-oldest,
                          contact_pts=sorted({round(crossed[p],3) for p in paths}),
                          suffix_draws=sorted({costs[p] for p in paths}))
            for residual in seed.offsets:
                key = seed.rule,seed.bias,residual
                if key in parents:
                    raise ValueError('ambiguous clock or calibration')
                ends = parents[key] = defaultdict(int)
                for path,bits,g in seed.sources:
                    assert g==0
                    ends[costs[path]] |= bits
            yield replace(seed,bits=(1<<20501)-(1<<180),sources=())

    c.solve,c.seeds = observe_cut,broad
    source = frames(str(video),4701,39)
    try:
        for line in records.read_text().splitlines():
            r = json.loads(line)
            t = r['pts']
            for pts,(_,bottom) in source:
                c.cue(pts,direction(bottom))
                if pts>=t-1e-6:
                    break
            if abs(pts-t)>1e-6:
                raise ValueError('unaligned video')
            last = round(t,3)==4734.933
            result = s.observe(r['map'],t,r['player_xz'],[] if last else r['objects'])
            if s.blocked:
                raise ValueError(result['status'])
            if last:
                break
        else:
            raise ValueError('missing terminal observation')
    finally:
        source.close()
    c.solve([])
    obj, = r['objects']
    u,v = obj['foot']
    pad = c.cfg['foot_margin']
    for du in (0,-1,None):
        hit = None
        if du is not None:
            sp,x0,x1,z0,z1 = relative_box(dict(obj,foot=[u+du,v]))
            hit = Sight(sp,(x0-pad,x1+pad,z0-pad,z1+pad),c.first[obj['track']],obj['track'])
        triples = supported(c,parents,hit)
        draws = set(edge['destination_uncollected_draws'])
        report[f'du={du}'] = compare(triples,draws)
        if du==0:
            report['nearby_A_g_suffix'] = sorted((a,g,d) for a,g,d in triples if -10<=g<=18)
    return report


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('rom','video','scenario','records'):
        p.add_argument(key,type=Path)
    print(json.dumps(audit(**vars(p.parse_args())),ensure_ascii=False))

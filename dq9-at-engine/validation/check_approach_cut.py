"""Chapter 63: compare AT supports on the SAME video cut. Offline only.

Use qJJclQfjXu8 detector records, re-decode arrows; never feed back an AT.
The early sighting is a manual association hypothesis, not a production label.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from consumers import ordinary_profiles
from field import Unresolved
from field_slide import _postorder, read_offsets
from live import Online
from monster_match import frames
from player.approach import direction, route
from player.movement import Motion
from reaction import load_behaviours
from rom.rom_assets import Assets
from run import resources, union
from shrine import numbers


def joint(session, track):
    """Distinct (map entry, species read, current) triples for the bound track."""
    result = set()
    for lane in session.clocked.lanes:
        for field, node in lane.rows.items():
            born, = (a.born for a in field.actors if track in a.tracks)
            for (y, d), bits in read_offsets(node, (born,), include_entry=True).items():
                result.update((a-y, a-d, a) for a in numbers(bits))
    assert {a for _, _, a in result} == set(numbers(session.bits))
    return result


def summarize(triples):
    per_b = defaultdict(set)
    per_z = defaultdict(set)
    for z, b, a in triples:
        per_b[b].add(a)
        per_z[z].add(a)
    return dict(triples=len(triples), A_by_Z={k:len(v) for k,v in sorted(per_z.items())},
                A_by_B={k:len(v) for k,v in sorted(per_b.items())})


def prefix_reads(session):
    """Audit the first five F06 births on ALL surviving paths, not extrema."""
    model = session.clocked.model
    cache = {}
    prefixes = defaultdict(set)
    tracked = defaultdict(set)
    offsets = set()
    for lane in session.clocked.lanes:
        for field,root in lane.rows.items():
            px,_,pz = lane.walk.xyz
            for a in field.actors:
                if model.nodes[a.birth]['id']==2:
                    offsets.add((a.pos[0]-px,a.pos[2]-pz))
            for node in _postorder(root,cache,lambda n:(e.parent for e in n.edges)):
                if not node.edges:
                    cache[node] = {(0,()):node.bits}
                    continue
                rows = defaultdict(int)
                for e in node.edges:
                    for (y,seq),bits in cache[e.parent].items():
                        valid = (bits << e.width) & e.mask
                        if not valid:
                            continue
                        a = e.birth
                        if a and len(seq)<5:
                            seq += ((model.nodes[a.birth]['id'],a.group,y+a.b),)
                        rows[y+e.width,seq] |= valid
                assert union(rows.values())==node.bits
                cache[node] = rows
            for (y,seq),bits in cache[root].items():
                for z in numbers(bits >> y):
                    prefixes[z].add(seq)
                    for a in field.actors:
                        for track in a.tracks:
                            tracked[z,track].add(model.nodes[a.birth]['id'])
    if offsets:
        print('ID2 relative XZ range (Q12)',[(min(v),max(v)) for v in zip(*offsets)])
    print('prefixes',round(session.last,3),'entry count',len(prefixes),
          'distinct prefixes',len(set.union(*prefixes.values())))
    for z in (428,735,1107,2101,2909):
        if z in prefixes:
            print(z,'(node,group,B-Z)',sorted(prefixes[z]),'live track to birth IDs',
                  {t:sorted(ids) for (entry,t),ids in tracked.items() if entry==z})


def ambiguity(session):
    """Partition surviving explanations; no extra observation or oracle input.

    Count possible A even given a lane, exact terminal field and the original
    read numbers of ALL live actors. Label the partitions, never select one.
    """
    by_state = Counter()
    by_species = Counter()
    by_reads = Counter()
    model = session.clocked.model
    widths = defaultdict(set)
    example = None
    for lane in session.clocked.lanes:
        for state, node in lane.rows.items():
            by_state[node.bits.bit_count()] += 1
            births = tuple(a.born for a in state.actors)
            groups = defaultdict(set)
            for (y,*ages),mask in read_offsets(node,births,include_entry=True).items():
                for a in numbers(mask):
                    groups[a-y,tuple(a-d for d in ages)].add(a)
            assert set().union(*groups.values()) == set(numbers(node.bits))
            species_groups = defaultdict(set)
            for (z,reads), values in groups.items():
                species = []
                for actor, read in zip(state.actors,reads,strict=True):
                    sp, = {s for s,w in model.by_id[actor.group]['entries']
                           if w and model.species[actor.group,s] & (1<<read)}
                    assert not actor.seen or actor.seen==sp
                    species.append(sp)
                species_groups[tuple(species)].update(values)
                width = len(values)
                by_reads[width] += 1
                for a in values:
                    widths[a].add(width)
                if width>1 and (example is None or width>example['size']):
                    example = dict(size=width, Z=z, reads=reads, species=species, A=sorted(values),
                                   next_index=getattr(lane.sweep,'index',None),path=lane.walk.path)
            by_species.update(len(v) for v in species_groups.values())
    assert set(widths)==set(numbers(session.bits))
    print('states by |A|',dict(sorted(by_state.items())))
    print('state + all live species by |A|',dict(sorted(by_species.items())))
    print('state + entry + all live reads by |A|',dict(sorted(by_reads.items())))
    print('ATs in at least one singleton',sum(1 in v for v in widths.values()),
          'ATs in at least one ambiguous group',sum(max(v)>1 for v in widths.values()))
    print('example',example)


def suffix(session, prior):
    """Reverse only the last empty join. Group allowed parent AT by edge sum."""
    stack = [(n,0,n.bits) for l in session.clocked.lanes for n in l.rows.values()]
    seen = defaultdict(int)
    parents = defaultdict(int)
    while stack:
        node, d, mask = stack.pop()
        mask &= ~seen[node,d]
        if not mask:
            continue
        seen[node,d] |= mask
        if node.boundary is not None:
            parents[d] |= mask
        else:
            if not node.edges:
                raise AssertionError('missing cut')
            for edge in node.edges:
                stack.append((edge.parent,d+edge.width,(mask & edge.mask) >> edge.width))
    supported = union(parents.values())
    end = union(p << d for d,p in parents.items())
    assert not (supported & ~prior) and end == session.bits
    independent = union(supported << d for d in parents)
    digest = sha256(hex(end).encode()).hexdigest()
    print('end A',end.bit_count(),'sha256(hex(A))',digest)
    print('supported parents',supported.bit_count(),'by width',
          {d:p.bit_count() for d,p in sorted(parents.items())},
          'independent',independent.bit_count(),'extra',(independent & ~end).bit_count())
    if independent != end:
        a = next(numbers(independent & ~end))
        d = next(d for d in sorted(parents) if (supported << d) & (1 << a))
        print('spurious sum',a-d,'+',d,'=',a,'allowed widths for this parent',
              sorted(w for w,p in parents.items() if p & (1 << (a-d))))


def replay(rom, video, config, records, mode, details=False):
    assets = Assets(rom)
    session = Online(resources(rom,[20005,20006,7402]),config,load_behaviours(rom),
                     motion=Motion(assets),entries=route(rom,assets),
                     profiles=ordinary_profiles(rom,config['clocked']['sweep']['spring']))
    c = session.clocked
    start = records[0]['pts']
    if start != 4701 or records[-1]['pts'] < 4740:
        raise ValueError('expected chapter 63 recording from 4701 through 4740')
    source = frames(str(video),start,40)
    cuts = {}
    try:
        for r in records:
            now = r['pts']
            if now >= 4740:
                break
            for pts, (_, bottom) in source:
                c.cue(pts,direction(bottom))
                if pts >= now-1e-6:
                    if abs(pts-now)>1e-6:
                        raise ValueError('unaligned video')
                    break
            else:
                raise ValueError('short source')
            objects = r['objects']
            if mode=='early' and any(o['track']==12 for o in objects):
                # The purple fragment in box sample 82 belongs to track 12 IF
                # the association across the tree is correct. No foot supplied.
                c.first.setdefault(12,4701+(8+20*82)/60)
            last = abs(now-(4735-1/15)) < 1e-6
            empty = (mode=='omit-last' and last) or (mode=='omit-13' and any(
                o['track']==13 and o['samples']>=2 for o in objects))
            if empty:
                if len(objects)!=1 or objects[0]['track']!=13:
                    raise ValueError('expected only track 13 at this cut')
                objects = []
            report = session.observe(r['map'],now,r['player_xz'],objects)
            if session.blocked:
                raise Unresolved(report['status'])
            if empty:
                # Same physical updates and markers, no positive sighting.
                c.solve([])
            if report or empty:
                cuts[round(now,3)] = session.bits
            if details and report and round(now,3) in (4721.8,4725.933,4729.667,4734.933):
                prefix_reads(session)
            if last:
                print(mode,'last',session.bits.bit_count(),'paths',len(c.lanes),
                      'states',sum(len(l.rows) for l in c.lanes),flush=True)
                if mode!='omit-13':
                    print(summarize(joint(session,13)),flush=True)
                if details:
                    ambiguity(session)
        if 4734.933 not in cuts or session.zone!='F06':
            raise ValueError('missing last outdoor cut')
        # A diagnostic extension only. The player is still outdoors; do not
        # call this the exit, and do not add the same ticks again in the gap.
        print('pending',sorted({(len(l.walk.pending),round(l.walk.pending[-1].pts,3)) for l in c.lanes}),
              'after markers',session.bits.bit_count(),'lanes',len(c.lanes))
        prior = session.bits
        c.solve([])
        suffix(session,prior)
        if details:
            ambiguity(session)
    except Unresolved as e:
        print(mode,'unresolved',now,str(e),flush=True)
    finally:
        source.close()
    return cuts


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('rom','video','scenario','records'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--mode',choices=['baseline','early','omit-last','omit-13'],default='baseline')
    parser.add_argument('--upper',type=int,help='sensitivity only; not a certified F05 upper bound')
    parser.add_argument('--details',action='store_true',help='terminal field/read partitions')
    args = parser.parse_args()
    cfg = json.loads(args.scenario.read_text())
    if args.upper is not None:
        cfg['entry_window'][1] = args.upper
    with args.records.open() as f:
        records = list(map(json.loads,f))
    cuts = replay(args.rom,args.video,cfg,records,args.mode,args.details)
    # Compare to stored supports only AFTER inference has finished.
    for r in records:
        t = round(r['pts'],3)
        if not r['at'] or t not in cuts:
            continue
        ref = union(int(row['current_hex'],16) for row in r['at']['reads'])
        alt = cuts[t]
        if args.mode=='baseline' and args.upper is None and ref!=alt:
            raise AssertionError(f'replay mismatch at {t}')
        if t in (4728.733,4729.667,4733.0,4733.333,4734.8,4734.933):
            print(t,'reference',ref.bit_count(),'test',alt.bit_count(),
                  'lost',(ref & ~alt).bit_count(),'added',(alt & ~ref).bit_count())
    print('solved cuts',len(cuts))

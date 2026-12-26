"""Causal capture -> template positions -> conditional AT support. No oracle input."""
from collections import defaultdict, deque
from dataclasses import replace
from itertools import product
import json
import math
from time import perf_counter

import cv2
import numpy as np

from monster_match import load_matcher, frames, parser
from map_load import Atlas
from vision.titles import Titles, load_font
from vision.rom_match import RomMatcher
from player.node_domains import Q
from rom.rom_assets import Assets
from rta_node_input import marker_box, register
from run import resources, union, warp_traces
from shrine import Actor, Branch, Opportunity, Tape, opportunity, update, numbers, species_mask, first_spawn
from consumers import between, entry_draws, entry_floor, ordinary_profiles, pickup_schedule
from reaction import load_behaviours, reachable
from approach import Approach
from pickup_timer import attach_timer
from field import Unresolved
from player.approach import direction, route as approach_entries
from player.movement import Motion


SHRINE_PAD = (64,160)


def shrine_marker(top, reference, location, cfg):
    """Hull of party-marker pixels, including merged dots. No leader oracle."""
    left,upper = location
    roi = top[18:170,16:240]
    aligned = reference[upper:upper+152,left:left+224]
    delta = (aligned.astype(np.int16)-roi).mean(axis=2)
    mask = ((roi.max(axis=2)<90) & (delta>50)).astype(np.uint8)
    stats = cv2.connectedComponentsWithStats(mask)[2]
    points = []
    for x,y,w,h,area in stats[1:].tolist():
        if 3<=area<=100 and max(w,h)<=25:
            points.extend([(x+16,y+18),(x+w+15,y+h+17)])
    if not points:
        return None
    dx,dy = SHRINE_PAD
    registration = dict(shift=[16-left+dx,18-upper+dy],markers=points)
    x,_,z = marker_box(registration,cfg['origin'],cfg['scale'],1.5,(0,0))
    return x,z


class Route:
    def __init__(self, assets, font):
        self.titles = Titles(font,assets.names)
        self.title = None
        self.cfg = assets.configs
        self.maps = {}
        for name in ('F05','F06','D04M01','D04M02'):
            img = assets.images[self.cfg[name]['image']][:,:,::-1].copy()
            img[img[:,:,1] == 0] = (75,154,202)
            if name == 'D04M02':
                dx,dy = SHRINE_PAD
                img = cv2.copyMakeBorder(img,dy,dy,dx,dx,cv2.BORDER_CONSTANT,value=(75,154,202))
            self.maps[name] = img

    def locate(self, top, bottom, *, right_edge=None):
        self.title = None
        if max(top.max(), bottom.max()) < 24:
            return 'dark', None
        self.title = self.titles.read(top, right_edge=right_edge)
        if not self.title:
            return None, None
        keys = self.title['keys']
        if keys == ['D04']:
            return 'D04',None
        if np.std(top[18:170,10:245,1]) < 6:
            return None, None
        for name in ('F05','F06'):
            if name not in keys:
                continue
            r = register(top, self.maps[name])
            if r:
                c = self.cfg[name]
                if not r['markers']:
                    return name, None
                # Height is a separate hypothesis; report only marker XZ here.
                x,_,z = marker_box(r,c['origin'],c['scale'],1.5,(0,0))
                return name, (x,z)
        # Both rooms have exactly the same title. Require geometry;
        # a text hit alone must never trigger the pre-warp handoff.
        for name in ('D04M01','D04M02'):
            if name not in keys:
                continue
            ref = self.maps[name]
            if name == 'D04M02':
                result = cv2.matchTemplate(ref,top[18:170,16:240],cv2.TM_CCOEFF_NORMED)
            else:
                result = cv2.matchTemplate(top,ref,cv2.TM_CCOEFF_NORMED)
            _,score,_,location = cv2.minMaxLoc(result)
            if score > .53:
                marker = shrine_marker(top,ref,location,self.cfg[name]) if name=='D04M02' else None
                return name,marker
        return None,None


class Tracks:
    """Short one-to-one continuations only; lost tracks are not proof of death."""
    def __init__(self, hold=.24):
        self.serial = 0
        self.active = {}
        self.hold = hold

    def assign(self, now, objects):
        # Never confirm a single weak proposal by bridging a long dropout.
        self.active = {k:v for k,v in self.active.items()
                       if 0 <= now-v[0] <= (self.hold if v[3]>=2 else .24)}
        proposals = []
        for i,obj in enumerate(objects):
            for ident,(t,sp,pt,count) in self.active.items():
                dist = math.dist(obj['foot'],pt)
                if sp == obj['species'] and dist <= 9 + 230*(now-t):
                    proposals.append((dist,i,ident))
        used = set()
        for _,i,ident in sorted(proposals):
            if ident not in used and 'track' not in objects[i]:
                objects[i]['track'] = ident
                used.add(ident)
        for obj in objects:
            if 'track' not in obj:
                self.serial += 1
                obj['track'] = self.serial
            k = obj['track']
            obj['samples'] = self.active[k][3]+1 if k in self.active else 1
            self.active[k] = now,obj['species'],obj['foot'],obj['samples']


class Configurations:
    """Wait briefly for a joint configuration; never combine different frames."""
    def __init__(self):
        self.first = {}
        self.sent = set()

    def mark(self, now, active, objects, usable=True):
        self.first = {k:self.first.get(k,now) for k in active}
        self.sent.intersection_update(active)
        visible = [o for o in objects if o['samples']>=2 and o['species'] is not None]
        for o in visible:
            k = o['track']
            ready = usable and (len(visible)>1 or round(now-self.first[k],6)>=.2)
            o['new_configuration'] = ready and k not in self.sent
            if ready:
                self.sent.add(k)


def relative_box(hit):
    """Broad, uncalibrated flat-ground hypotheses, never exact world points."""
    u,v = hit['foot']
    def span(delta, scales):
        a,b = sorted(delta/s for s in scales)
        return math.floor((a-2)*Q), math.ceil((b+2)*Q)
    return hit['species'], *span(u-128,(10,23)), *span(v-110,(6,17))


def bind_observations(tape, groups, parent, rows, match, guards):
    """Resolve a previously hidden species at its original draw, not today's AT."""
    actors = []
    tests = []
    for i,a in enumerate(parent.actors):
        sp = match.get(a.node)
        if not sp:
            actors.append(a)
            continue
        if (a.box,a.born_at) not in guards[a.node] or a.observed not in (0,sp):
            return parent, {}
        if not a.observed:
            tests.append((i,species_mask(tape,groups[a.group],sp)))
        actors.append(Actor(a.node,a.group,0,sp,a.box,a.born_at))
    if not tests:
        return parent, rows
    filtered = {}
    for ages,bits in rows.items():
        for i,mask in tests:
            bits &= mask << ages[i]
        if bits:
            filtered[ages] = bits
    return Branch(parent.path,tuple(actors)), filtered


def join_offsets(result, parent, rows, branch, mask, tails):
    # `mask` is at the right edge BEFORE any independent tail draws. Join
    # the same p through this edge, not all p supported by another age row.
    index = {a.node:i for i,a in enumerate(parent.actors)}
    key = Branch(branch.path,tuple(Actor(a.node,a.group,0,a.observed,a.box,a.born_at)
                                   for a in branch.actors))
    out = result[key]
    hidden = [(j,index.get(a.node),a.age) for j,a in enumerate(branch.actors) if not a.observed]
    if not hidden:
        out[(0,)*len(branch.actors)] |= union(mask << d for d in tails)
        return
    for ages,bits in rows.items():
        supported = mask & (bits << branch.y)
        if not supported:
            continue
        next_ages = [0]*len(branch.actors)
        for d in tails:
            for j,i,age in hidden:
                next_ages[j] = age + d + (ages[i] if i is not None else 0)
            out[tuple(next_ages)] |= supported << d


def ordered_steps(steps, events, start, end):
    # Same update: generation, then resource scan, then monster movement.
    if not events:
        return steps
    cuts = [start] + [math.nextafter(s.time,-math.inf) for s in steps] + [end]
    slots = [Opportunity((),(),0)] + steps
    return [replace(s,after=between(events,left,right))
            for s,left,right in zip(slots,cuts,cuts[1:])]


class Online:
    """Finite diagnostic hypotheses, not guaranteed coverage of the true AT."""
    def __init__(self, maps, config, rules=None, events=(), *, motion=None, entries=None, profiles=None, atlas=None):
        self.events = events
        self.rules = rules or {}
        self.maps = maps
        self.config = config
        lo,hi = config['entry_window']
        self.floor = entry_floor(config['evidence']) if 'evidence' in config else 0
        lo = max(lo,self.floor)
        if not 0 <= lo <= hi:
            raise ValueError('entry window')
        self.bits = ((1 << (hi-lo+1))-1) << lo
        self.tape = Tape(config['seed'],hi+config['draw_budget'])
        self.zone = None
        self.history = deque(maxlen=512)
        self.parents = {}
        self.blocked = False
        self.last = None
        self.started = None
        self.unmatched = []
        self.clocked = None
        if 'clocked' in config:
            if motion is None or not entries or profiles is None:
                raise ValueError('clocked scenario requires ROM motion, transfers and pickup profiles')
            self.clocked = Approach(self,motion,entries,profiles,atlas)

    def enter(self, name, now):
        if name == self.zone:
            return
        if self.zone is not None:
            # A map gap is NOT estimated by counting black frames.
            gap = self.config['gaps'].get(self.zone+'>'+name)
            if not gap:
                self.blocked = True
                return
            # Gap excludes the explicitly scheduled pickups, if any.
            possible = {d+k for d in entry_draws(gap) for k in between(self.events,self.last,now)}
            if self.bits.bit_length()+max(possible)>len(self.tape.raw):
                self.blocked = True
                return
            self.bits = union(self.bits << d for d in possible)
        self.zone = name
        self.history.clear()
        self.last = now
        self.parents = {Branch(str(tuple(offset))):{():self.bits} for offset in self.config['offsets']}

    def facing_at(self, t):
        past = min(self.history,key=lambda pt:round(abs(pt[0]-(t-.35)),6))
        future = min(self.history,key=lambda pt:round(abs(pt[0]-(t+.35)),6))
        vx,vz = future[1]-past[1],future[2]-past[2]
        length = math.hypot(vx,vz)
        if length:
            return round(Q*vx/length),0,round(Q*vz/length)
        return None

    def observe(self, name, now, marker, objects, *, on_join=None):
        """Optionally expose supported edges before merging away known draw ages."""
        if self.blocked:
            return None
        if self.clocked:
            try:
                return self.clocked.observe(name,now,marker,objects,relative_box)
            except Unresolved as exc:
                self.blocked = True
                self.unmatched.append(now)
                return dict(status=str(exc),previous_pts=self.last,previous_count=self.bits.bit_count(),
                            certified=False)
        if name not in ('F05','F06'):
            if name == 'dark':
                self.history.clear()
            return None
        if self.started is None:
            self.started = now
        if marker is None:
            return None
        self.enter(name,now)
        if self.blocked:
            return {'status':'unknown_transition'}
        x,z = (sum(interval)//2 for interval in marker)
        self.history.append((now,x,z))
        # Trigger on a new track; include simultaneous continuing tracks too.
        hits = [o for o in objects if o['samples'] >= 2 and o['species'] is not None]
        if not any(o.get('new_configuration',o['samples']==2) for o in hits):
            return None
        boxes = [relative_box(o) for o in hits]
        nodes,groups = self.maps[int(name[1:])+20000]
        height = self.config['height'][name]
        # Actor age for deferred species is a draw-offset relation attached to
        # the spatial vertex, NOT another geometry to solve. Never cross-product
        # the ages of different actors or detach them from their supporting ATs.
        result = defaultdict(lambda: defaultdict(int))
        by_id = {g['id']:g for g in groups}
        tails = self.config['tail']
        if self.bits.bit_length()+9+max(tails)+max(between(self.events,self.last,now)) > len(self.tape.raw):
            self.blocked = True
            return {'status':'draw_budget'}
        # Coarse past opportunities only. Local alternative times are tried on
        # a contradiction, never a binary lag split at every video sample.
        for retry, shift in enumerate(self.config['phase_seconds']):
            for offset in self.config['offsets']:
                dx,dz = offset
                path = str(tuple(offset))
                poses = []
                for t,px,pz in self.history:
                    if t < self.last or (poses and round(t-poses[-1][0],6) < self.config['spacing']):
                        continue
                    if round(t-self.last,6) >= shift:
                        poses.append((t,px,pz))
                steps = []
                for t,px,pz in poses[-3:]:
                    facing = self.facing_at(t)
                    if facing is not None:
                        steps.append(opportunity(nodes,(px+dx,height,pz+dz),facing,self.config['tod'],time=t))
                steps = ordered_steps(steps,self.events,self.last,now)
                # Invert observed foot boxes against projected birth positions or
                # a reachable reaction envelope, NOT the held node coordinate.
                allowed = []
                possible = {(n,box,step.time) for step in steps for n,box in step.positions if box}
                possible.update((a.node,a.box,a.born_at) for b in self.parents if b.path == path
                                for a in b.actors)
                for species,x0,x1,z0,z1 in boxes:
                    options = defaultdict(set)
                    for n,box,born in possible:
                        bx,_,bz = reachable(box,born,species,self.history,now,offset,height,self.rules)
                        if (bx[0] <= x+dx+x1 and bx[1] >= x+dx+x0 and
                                bz[0] <= z+dz+z1 and bz[1] >= z+dz+z0):
                            options[n].add((box,born))
                    allowed.append(options)
                for assignment in product(*allowed):
                    if len(set(assignment)) != len(assignment):
                        continue
                    match = {n:b[0] for n,b in zip(assignment,boxes)}
                    guards = {n:opt[n] for n,opt in zip(assignment,allowed)}
                    for parent,relations in self.parents.items():
                        if parent.path != path:
                            continue
                        linked, reads = bind_observations(self.tape,by_id,parent,relations,match,guards)
                        if not reads:
                            continue
                        bits = union(reads.values())
                        for branch,mask in update(self.tape,nodes,groups,linked,bits,steps,match).items():
                            if any(a.node in guards and (a.box,a.born_at) not in guards[a.node]
                                   for a in branch.actors):
                                continue
                            if on_join is not None:
                                # The original parent distinguishes newly bound hidden actors.
                                on_join(parent,reads,branch,mask,match)
                            join_offsets(result,linked,reads,branch,mask,tails)
                            if len(result) > self.config['branch_budget']:
                                self.blocked = True
                                return {'status':'branch_budget'}
            if result:
                break
        if not result:
            # Do not fabricate extra draws, or overwrite the last accepted state.
            self.unmatched.append(now)
            return {'status':'no_match_under_assumptions','previous_pts':self.last,
                    'previous_count':self.bits.bit_count(),'boxes':boxes}
        self.parents = result
        self.bits = union(bits for reads in result.values() for bits in reads.values())
        self.last = now
        return {'status':'partial' if self.unmatched else 'conditional',
                'unmatched_pts':list(self.unmatched),'count':self.bits.bit_count(),'branches':len(result),
                'offset_rows':sum(map(len,result.values())),
                'phase_retry':retry,'boxes':boxes,'seconds_since_start':round(now-self.started,3),
                'entry_floor':self.floor, 'seed':self.config['seed'],
                'current':list(numbers(self.bits)) if self.bits.bit_count() <= 32 else None}


def arrival(session, plans):
    """Predict before the D04M01 warp. Never treat the last F06 AT as entry."""
    report = dict(observation_pts=session.last, previous_count=session.bits.bit_count())
    if session.blocked or session.unmatched or session.zone != 'F06' or not session.parents:
        return dict(report,status='unresolved_observations')
    clocked = getattr(session,'clocked',None)
    if clocked and clocked.walk_proof:
        report['certified'] = False
        try:
            proof,entry = clocked.walk_proof.arrival(clocked)
        except Unresolved as exc:
            return dict(report,status=str(exc))
        report['first_shrine'] = proof
        if entry is None:
            return dict(report,status=proof['status'])
        report['entry_values'] = list(numbers(entry)) if entry.bit_count()<=32 else None
    else:
        if 'to_shrine' not in session.config:
            return dict(report,status='unknown_entry_consumption')
        draws = entry_draws(session.config['to_shrine'])
        if session.bits.bit_length()+max(draws) > len(session.tape.raw):
            return dict(report,status='draw_budget')
        entry = union(session.bits << d for d in draws)
    report['entry_count'] = entry.bit_count()
    if not plans:
        return dict(report,status='no_control_domain')
    nodes,(group,) = session.maps[7402]
    trials = []
    for name,trace in plans:
        if entry.bit_length()+2*len(trace)+1 > len(session.tape.raw):
            return dict(report,status='draw_budget')
        trial = first_spawn(session.tape,entry,nodes,group,trace)
        trials.append(dict(name=name,**{k:v for k,v in trial.items() if k!='births'}))
    common = [t for t in trials if t['common']]
    best = min((t['worst_ms'] for t in common),default=None)
    status = 'conditional' if common else 'no_common_first_birth'
    if not common and any(not t['misses'] and (t['pending'] or t['unsupported']) for t in trials):
        status = 'unresolved_first_birth'
    return dict(report,status=status,trials=trials,
                fastest=[t['name'] for t in common if t['worst_ms']==best])


def encounter_species(maps):
    return {('D04M02' if zone==7402 else f'F{zone-20000:02}'):
            {s for g in groups for s,w in g['entries'] if w}
            for zone,(_,groups) in maps.items()}


def stream(args):
    matcher = load_matcher(args.bank,args.threshold)
    assets = Assets(args.rom)
    route = Route(assets,load_font(args.rom))
    maps = resources(args.rom,[20005,20006,7402])
    allowed = encounter_species(maps)
    session = None
    plans = []
    if args.scenario:
        config = json.loads(args.scenario.read_text(encoding='utf-8'))
        if args.pickup_timer:
            attach_timer(config,args.pickup_timer)
        events = pickup_schedule(args.rom,config['pickup']) if 'pickup' in config else ()
        extra = {}
        if getattr(args,'walk_proof',None):
            if 'clocked' not in config or 'walk_proof' in config['clocked']:
                raise ValueError('--walk-proof requires a clocked scenario without embedded proof')
            config['clocked']['walk_proof'] = json.loads(args.walk_proof.read_text(encoding='utf-8'))
            config.pop('gaps',None)  # explicitly replace the diagnostic total widths
        if 'clocked' in config:
            spring = config['clocked']['sweep']['spring']
            extra = dict(motion=Motion(assets),entries=approach_entries(args.rom,assets),
                         profiles=ordinary_profiles(args.rom,spring))
            evidence = config.get('evidence',{})
            if 'walk_proof' in config['clocked'] or evidence.get('load_source')=='atlas':
                atlas = Atlas()
                atlas.check_rom(args.rom.read_bytes())
                if evidence.get('load_source')=='atlas' and evidence.get('rom_sha1')!=atlas.sha1:
                    raise ValueError('entry floor and atlas ROM mismatch')
                extra['atlas'] = atlas
        session = Online(maps,config,load_behaviours(args.rom),events,**extra)
        if 'warp_search' in config:
            if session.clocked and session.clocked.walk_proof and 'blocked_updates' not in config['warp_search']:
                raise ValueError('walk proof needs an explicit hall input gate')
            plans = list(warp_traces(args.rom,config['warp_search']))
    configurations = Configurations() if isinstance(matcher,RomMatcher) else None
    tracks = Tracks(.50 if configurations else .24)
    previous = None
    last = -math.inf
    announced = False
    start_clock = None
    for pts,(top,bottom) in frames(args.source,args.start,args.seconds,args.paced):
        if session and session.clocked and not session.blocked and not announced:
            session.clocked.cue(pts,direction(bottom))
        if pts-last < 1/args.hz - 1e-6:
            continue
        last = pts
        start = perf_counter()
        name,marker = route.locate(top,bottom)
        if name in allowed and start_clock is None:
            start_clock = start
        if name != previous:
            tracks.active.clear()
            previous = name
        t = perf_counter()
        objects = matcher.locate(bottom,allowed[name]) if name in allowed else []
        match_ms = 1000*(perf_counter()-t)
        tracks.assign(pts,objects)
        if configurations:
            # An outdoor frame without a marker cannot update Online. Retry
            # on the next visible frame rather than losing the trigger.
            configurations.mark(pts,tracks.active,objects,marker is not None or name=='D04M02')
        support = session.observe(name,pts,marker,objects) if session else None
        handoff = None
        if session and name == 'D04M01' and not announced:
            handoff = arrival(session,plans)
            announced = True
        if support or handoff:
            target = support or handoff
            target['output_elapsed_s'] = round(perf_counter()-start_clock,4) if start_clock else None
            target['video_elapsed_s'] = round(pts-session.started,4) if session.started is not None else None
        # Post-warp evidence is a sighting, NOT an entry AT, new birth or
        # proof of the earlier control decision. Keep it off the approach DAG.
        sightings = [o['track'] for o in objects if o.get('new_configuration')] if name=='D04M02' else []
        yield dict(pts=pts,map=name,map_text=route.title,player_xz=marker,objects=objects,
                   shrine_sightings=sightings,at=support,shrine=handoff,
                   certified=False,match_ms=round(match_ms,3),work_ms=round(1000*(perf_counter()-start),3))


if __name__ == '__main__':
    from pathlib import Path
    p = parser()
    p.add_argument('--rom',required=True,type=Path)
    p.add_argument('--scenario',type=Path,help='conditional AT experiment; otherwise observations only')
    p.add_argument('--pickup-timer',type=Path,help='external pickup time bounds for a clocked scenario')
    p.add_argument('--walk-proof',type=Path,help='replace clocked gap hypotheses with JPN walk/load conditions')
    p.add_argument('--hz',type=float,default=15.)
    args = p.parse_args()
    if (args.pickup_timer or args.walk_proof) and not args.scenario:
        p.error('--pickup-timer and --walk-proof require --scenario')
    if not 0 < args.hz <= 240:
        p.error('invalid sample frequency')
    for record in stream(args):
        print(json.dumps(record,ensure_ascii=False),flush=True)

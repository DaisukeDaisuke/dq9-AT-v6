"""Causal F05/F06 clock and Q12 hypotheses. No observation-triggered draws."""
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, replace
from itertools import product

from consumers import Sweep, entry_draws
from field import Field, Model, Sight, Unresolved
from player.approach import Path, Walk
from run import union
from shrine import numbers


@dataclass
class Lane:
    walk: Walk
    sweep: Sweep
    rows: dict


class Approach:
    def __init__(self, session, motion, entries, profiles):
        self.session = session
        self.cfg = session.config['clocked']
        if any(k in session.config for k in ('tail','pickup','phase_seconds','spacing')) or session.events:
            raise ValueError('do not mix clocked updates and independent observation consumers')
        self.motion,self.entries,self.profiles = motion,entries,profiles
        self.cues = deque(maxlen=120)
        self.overflow = False
        self.lanes = []
        self.first = {}
        self.sample = 0
        self.ended = False
        self.feedback = []

    def cue(self, pts, target):
        # Capture before the 15 Hz enemy matcher subsamples the 60 Hz video.
        if len(self.cues)==self.cues.maxlen:
            self.overflow = True
        self.cues.append((pts,target))

    def scan(self, sweep, ms):
        spec = self.cfg['sweep']
        try:
            return sweep.tick(ms,full=spec.get('full',{}).get(str(sweep.index)),
                              special=spec.get('special',[0,1]))
        except ValueError as e:
            raise Unresolved('pickup_history') from e

    def seeds(self, name):
        s = self.session
        if s.zone is None:
            if name != self.cfg.get('start','F05'):
                raise Unresolved('unidentified_entry')
            for phase,rule,bias in product(self.cfg['sweep']['phases'],self.cfg['homes'],
                                           self.cfg.get('yaw_offsets',[0])):
                yield Sweep(self.profiles,window_start=phase['sweep'],**phase),s.bits,rule,bias
            return
        if (s.zone,name)!=('F05','F06'):
            raise Unresolved('unidentified_entry')
        gap = s.config['gaps'].get(s.zone+'>'+name)
        if not gap:
            raise Unresolved('unknown_transition')
        # Consume pending active updates before cutting the field. The gap is
        # from the END of this run, not from the last new enemy sighting.
        self.solve([])
        seeds = defaultdict(int)
        for lane in self.lanes:
            clock = lane.sweep
            bits = union(lane.rows.values())
            for dt in self.cfg.get('gap_scan_ms',[]):
                bits = union(self.model.shift(bits,d) for d in self.scan(clock,dt))
            phase = clock.seconds,clock.index,clock.sweep,clock.window_start
            path = lane.walk.path
            # Reset leases, not the player class or camera/input calibration.
            key = phase,path.home_rule,path.yaw_offset
            seeds[key] |= union(self.model.shift(bits,d) for d in entry_draws(gap))
        for (phase,rule,bias),bits in seeds.items():
            yield Sweep(self.profiles,*phase),bits,rule,bias

    def enter(self, name, now):
        s = self.session
        seeds = list(self.seeds(name))
        s.zone = name
        s.last = now
        self.sample = 0
        self.ended = False
        self.first.clear()
        self.lanes = []
        self.model = Model(s.tape,*s.maps[20000+int(name[1:])],s.rules,
                           high=self.cfg.get('high',False),budget=s.config['branch_budget'],motion=self.motion)
        c = self.cfg
        for (sweep,bits,rule,bias),phase,ms,k in product(seeds,c['phases'],c['start_ms'][name],
                                                        range(len(c['profiles']))):
            if not 0<=phase<2 or ms>=1000:
                raise ValueError('phase or pre-run clock outside empty-prefix model')
            path = Path(phase,rule,ms,k,bias)
            walk = Walk(self.motion,self.entries[name],self.model.nodes,path,c['profiles'][k],s.config['tod'])
            self.lanes.append(Lane(walk,replace(sweep),{Field(clock=max(0,ms)):bits}))
        if not self.lanes or len(self.lanes)>s.config['branch_budget']:
            raise Unresolved('branch_budget')
        s.bits = union(bits for _,bits,_,_ in seeds)
        s.parents = {}

    def consume(self, now, marker):
        if self.overflow:
            raise Unresolved('cue_buffer')
        while self.cues and self.cues[0][0]<=now:
            pts,target = self.cues.popleft()
            if target is None:
                if self.sample:
                    self.ended = True
                continue
            if self.ended:
                # Missing blue is not a stop or permission to bridge a battle.
                raise Unresolved('interrupted_input')
            if self.sample and abs(pts-self.prev_pts-1/60)>.003:
                raise Unresolved('capture_cadence')
            self.prev_pts = pts
            for lane in self.lanes:
                walk = lane.walk
                if self.sample%2 == walk.path.phase:
                    walk.step(pts,target,lambda dt:self.scan(lane.sweep,dt))
            self.sample += 1
        if marker and self.sample and not self.ended:
            self.lanes = [lane for lane in self.lanes if lane.walk.inside(marker,self.cfg['marker_margin'])]
            if not self.lanes:
                raise Unresolved('marker_path_conflict')

    def solve(self, sightings):
        s = self.session
        kept,feedback = [],[]
        count = 0
        cache = {}
        for lane in self.lanes:
            walk = lane.walk
            # Identical geometry, clocks and incoming read supports share this
            # join, but retain distinct sweep phases for the next interval.
            key = frozenset(lane.rows.items()),tuple(walk.pending),walk.xyz
            if key not in cache:
                cache[key] = self.model.join(lane.rows,walk.pending,walk.xyz,sightings)
            rows,prior = cache[key]
            if not rows:
                continue
            count += len(rows)
            if count>s.config['branch_budget']:
                raise Unresolved('branch_budget')
            feedback.append((walk.path,prior))
            kept.append(Lane(walk,lane.sweep,rows))
        if not kept:
            raise Unresolved('no_match_under_assumptions')
        self.feedback = feedback
        self.lanes = kept
        for lane in kept:
            lane.walk.pending.clear()
        s.parents = {i:lane.rows for i,lane in enumerate(kept)}
        s.bits = union(bits for lane in kept for bits in lane.rows.values())

    def witness(self, current, sightings):
        for lane in self.lanes:
            for f,mask in lane.rows.items():
                if mask & (1<<current):
                    z = current-f.y
                    def actor(a):
                        return dict(birth=self.model.nodes[a.birth]['id'],held=self.model.nodes[a.held]['id'],
                                    born=a.born,group=a.group,B=z+a.b,d=f.y-a.b)
                    return dict(A=current,Z=z,Y=f.y,clock=f.clock,path=asdict(lane.walk.path),
                                xyz=lane.walk.xyz,home=self.model.nodes[lane.walk.home]['id'],
                                sweep=lane.sweep.sweep,index=lane.sweep.index,
                                matched=[actor(next(a for a in f.actors if o.track in a.tracks))
                                         for o in sightings])
        raise AssertionError('missing field support')

    def describe(self, sightings):
        """Group jointly supported B and current A by d. Never multiply marginals."""
        s = self.session
        joint = defaultdict(int)
        for lane in self.lanes:
            for f,mask in lane.rows.items():
                offsets = tuple(f.y-next(a.b for a in f.actors if obs.track in a.tracks)
                                for obs in sightings)
                joint[offsets] |= mask
        extrema = sorted({next(numbers(s.bits)),s.bits.bit_length()-1})
        return dict(status='conditional',count=s.bits.bit_count(),
                    witnesses=[self.witness(a,sightings) for a in extrema],
                    current=list(numbers(s.bits)) if s.bits.bit_count()<=32 else None,
                    paths=len(self.lanes),branches=sum(len(lane.rows) for lane in self.lanes),
                    previous_supported=union(b for _,old in self.feedback for b in old.values()).bit_count(),
                    tracks=[o.track for o in sightings],
                    reads=[dict(d=offsets,count=bits.bit_count(),current_hex=hex(bits))
                           for offsets,bits in sorted(joint.items())],
                    entry_floor=s.floor,seed=s.config['seed'],certified=False)

    def observe(self, name, now, marker, objects, relative_box):
        s = self.session
        if name not in ('F05','F06'):
            if name=='dark':
                self.cues.clear()
                self.overflow = False
                if self.sample:
                    self.ended = True
            elif name is None and not self.sample:
                while self.cues and self.cues[0][1] is None:
                    self.cues.popleft()
            return None
        if s.started is None:
            s.started = now
        if s.zone!=name:
            self.enter(name,now)
        self.consume(now,marker)
        for obj in objects:
            self.first.setdefault(obj['track'],now)
        hits = [o for o in objects if o['samples']>=2 and o['species'] is not None]
        mode = self.cfg.get('continuations',False)
        # In active mode the gap starts at loss of the input cue. Neither
        # extrapolate the walk nor silently ignore a NEW configuration there.
        continuing = mode is True or (mode=='active' and self.sample and not self.ended)
        if not hits or not (continuing or any(o.get('new_configuration',o['samples']==2) for o in hits)):
            return None
        if not self.sample or self.ended:
            raise Unresolved('missing_input')
        pad = self.cfg.get('foot_margin',0)
        sightings = []
        for obj in hits:
            sp,x0,x1,z0,z1 = relative_box(obj)
            track = obj['track']
            sightings.append(Sight(sp,(x0-pad,x1+pad,z0-pad,z1+pad),self.first[track],track))
        self.solve(sightings)
        s.last = now
        return self.describe(sightings)

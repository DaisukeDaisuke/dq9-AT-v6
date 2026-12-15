"""Causal F05/F06 clock and Q12 hypotheses. No observation-triggered draws."""
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, replace
from itertools import product

from consumers import Sweep, entry_draws
from field import Field, Sight, Unresolved
from field_slide import Slide, Support, read_offsets, witness as trace_witness
from lag_retry import Retry
from pickup_timer import MAX_STEP_MS, quiet_window
from player.approach import Path, Walk
from run import union
from shrine import numbers
from walk_proof import WalkProof


@dataclass
class QuietClock:
    # No sweep index is known or needed while inside the exclusion window.
    elapsed_upper_ms: int = 0


@dataclass
class Lane:
    walk: Walk
    sweep: Sweep | QuietClock
    rows: dict
    sources: tuple = ()       # (previous path, AT mask before gap, gap width)
    entry_bits: int = 0


@dataclass
class Seed:
    sweep: Sweep | QuietClock
    bits: int
    rule: str
    bias: int
    offsets: tuple
    sources: tuple = ()


class Approach:
    def __init__(self, session, motion, entries, profiles, atlas=None):
        self.session = session
        self.cfg = session.config['clocked']
        self.retry = Retry(self.cfg.get('lag_retry',{}))
        self.projection = self.cfg.get('flat_camera',{})
        if not isinstance(self.projection,dict) or any(
                zone not in ('F05','F06') or type(px) is not int or px<0
                for zone,px in self.projection.items()):
            raise ValueError('flat_camera requires a pixel allowance per field')
        if any(k in session.config for k in ('tail','pickup','phase_seconds','spacing')) or session.events:
            raise ValueError('do not mix clocked updates and independent observation consumers')
        self.motion,self.entries,self.profiles = motion,entries,profiles
        spec = self.cfg['sweep']
        if 'timer' in spec and 'phases' in spec:
            raise ValueError('do not mix pickup timer bounds and sweep phases')
        self.window = quiet_window(profiles,spec['timer']) if 'timer' in spec else None
        self.walk_proof = None
        self.handoff = None
        self.exterior_pts = None
        if 'walk_proof' in self.cfg:
            if atlas is None or 'timer' not in spec:
                raise ValueError('walk proof requires the matching atlas and external pickup timer')
            if session.config.get('gaps') or 'to_shrine' in session.config or self.cfg.get('gap_scan_ms'):
                raise ValueError('walk proof replaces gap and arrival totals')
            self.walk_proof = WalkProof(atlas,self.cfg['walk_proof'])
        self.remaining_calls = None
        if self.window and 'max_calls' in spec['timer']:
            minimum = (self.window.start_ms[0]+MAX_STEP_MS-1)//MAX_STEP_MS
            self.remaining_calls = spec['timer']['max_calls']-minimum
        self.cues = deque(maxlen=120)
        self.overflow = False
        self.lanes = []
        self.first = {}
        self.sample = 0
        self.ended = False
        self.cue_lost = False
        self.feedback = []

    def cue(self, pts, target):
        # Capture before the 15 Hz enemy matcher subsamples the 60 Hz video.
        if self.sample and target is None:
            self.cue_lost = True
        if len(self.cues)==self.cues.maxlen:
            self.overflow = True
        self.cues.append((pts,target))

    def scan(self, sweep, ms):
        if isinstance(sweep,QuietClock):
            # Do not take the movement model's nominal 33/34 ms as a
            # guaranteed timer delta. Charge the entire possible increment.
            if (type(ms) is not int or not 0<=ms<=MAX_STEP_MS or
                    sweep.elapsed_upper_ms+MAX_STEP_MS>self.window.safe_for_ms):
                raise Unresolved('pickup_clock_unresolved')
            # Exactly MAX_STEP_MS is charged for every modeled call, even
            # for a zero-delta gap. F06 inherits the largest surviving charge.
            if (self.remaining_calls is not None and
                    sweep.elapsed_upper_ms >= self.remaining_calls*MAX_STEP_MS):
                raise Unresolved('pickup_call_bound_unresolved')
            sweep.elapsed_upper_ms += MAX_STEP_MS
            return (0,)
        spec = self.cfg['sweep']
        try:
            return sweep.tick(ms,full=spec.get('full',{}).get(str(sweep.index)),
                              special=spec.get('special',[0,1]))
        except ValueError as e:
            raise Unresolved('pickup_history') from e

    def seeds(self, name):
        s = self.session
        residuals = tuple(self.cfg.get('cue_offsets',[0]))
        if s.zone is None:
            if name != self.cfg.get('start','F05'):
                raise Unresolved('unidentified_entry')
            if self.window is not None:
                clocks = [QuietClock()]
            else:
                phases = self.cfg['sweep'].get('phases')
                if not phases:
                    raise Unresolved('pickup_clock_unresolved')
                clocks = [Sweep(self.profiles,window_start=p['sweep'],**p) for p in phases]
            for clock,rule,bias in product(clocks,self.cfg['homes'],self.cfg.get('yaw_offsets',[0])):
                yield Seed(clock,s.bits,rule,bias,residuals)
            return
        if (s.zone,name)!=('F05','F06'):
            raise Unresolved('unidentified_entry')
        gap = s.config.get('gaps',{}).get(s.zone+'>'+name)
        if not self.walk_proof and not gap:
            raise Unresolved('unknown_transition')
        # End of the modeled source ticks, including any old actors still
        # moving AFTER contact. No field generation is added for dark frames.
        self.solve([])
        if self.walk_proof:
            self.handoff = self.walk_proof.inspect(s.zone,((l.walk,l.rows) for l in self.lanes))
            gap = self.handoff['after_tail_draws']
            if gap is None:
                raise Unresolved(self.handoff['status'])
        seeds = defaultdict(lambda:defaultdict(int))
        elapsed = 0
        for lane in self.lanes:
            clock = replace(lane.sweep)
            bits = union(n.bits for n in lane.rows.values())
            widths = set(entry_draws(gap))
            for dt in self.cfg.get('gap_scan_ms',[]):
                draws = self.scan(clock,dt)
                widths = {w+d for w in widths for d in draws}
            if isinstance(clock,QuietClock):
                # A common upper bound preserves the exclusion proof without
                # duplicating F06 for every F05 walk duration.
                elapsed = max(elapsed,clock.elapsed_upper_ms)
                phase = None
            else:
                phase = clock.seconds,clock.index,clock.sweep,clock.window_start
            path = lane.walk.path
            # Reset leases, not the player class or camera/input calibration.
            # Only a break in the measured ray permits a new measurement
            # residual. A change of map alone need not break the input.
            offsets = residuals if self.cue_lost else (path.cue_offset,)
            key = phase,path.home_rule,path.yaw_offset,offsets
            for d in widths:
                seeds[key][path,d] |= bits
        for (phase,rule,bias,offsets),parents in seeds.items():
            sources = tuple((path,bits,d) for (path,d),bits in parents.items())
            bits = union(self.model.shift(b,d) for _,b,d in sources)
            clock = QuietClock(elapsed) if phase is None else Sweep(self.profiles,*phase)
            yield Seed(clock,bits,rule,bias,offsets,sources)

    def enter(self, name, now):
        s = self.session
        seeds = list(self.seeds(name))
        s.zone = name
        s.last = now
        self.sample = 0
        self.ended = False
        self.cue_lost = False
        self.first.clear()
        self.lanes = []
        self.model = Slide(s.tape,*s.maps[20000+int(name[1:])],s.rules,
                           high=self.cfg.get('high',False),budget=s.config['branch_budget'],motion=self.motion)
        c = self.cfg
        roots = {}
        starts = ((seed,r) for seed in seeds for r in seed.offsets)
        for (seed,residual),phase,ms,k in product(starts,c['phases'],c['start_ms'][name],
                                                   range(len(c['profiles']))):
            if not 0<=phase<2 or ms>=1000:
                raise ValueError('phase or pre-run clock outside empty-prefix model')
            path = Path(phase,seed.rule,ms,k,seed.bias,residual)
            box = self.walk_proof.edges[name]['exit_box_q12'] if self.walk_proof else None
            walk = Walk(self.motion,self.entries[name],self.model.nodes,path,c['profiles'][k],s.config['tod'],
                        exit_box=box)
            root = roots.setdefault(seed.bits,Support(seed.bits))
            self.lanes.append(Lane(walk,replace(seed.sweep),{Field(clock=max(0,ms)):root},
                                   seed.sources,seed.bits))
        if not self.lanes or len(self.lanes)>s.config['branch_budget']:
            raise Unresolved('branch_budget')
        s.bits = union(seed.bits for seed in seeds)
        s.parents = {}
        self.retry.save(self.lanes,self.sample)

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
            if self.retry.left:
                self.retry.cues.append((pts,target))
            shared = {}
            for lane in self.lanes:
                walk = lane.walk
                if self.sample%2 == walk.path.phase:
                    walk.step(pts,target,lambda dt:self.scan(lane.sweep,dt),shared)
            self.sample += 1
        if marker and self.sample and not self.ended:
            if self.retry.left:
                self.retry.markers[self.sample].append(marker)
            before = len(self.lanes)
            self.lanes = [lane for lane in self.lanes if lane.walk.inside(marker,self.cfg['marker_margin'])]
            if not self.lanes:
                raise Unresolved('marker_path_conflict')
            if len(self.lanes) != before and self.session.parents:
                self.sync_support()

    def sync_support(self):
        # Reproject the last SOLVED cut. Marker-only evidence can reject a
        # lane without advancing the AT cursor or consuming pending ticks.
        self.session.parents = {i:lane.rows for i,lane in enumerate(self.lanes)}
        self.session.bits = union(n.bits for lane in self.lanes for n in lane.rows.values())

    def joined(self, lanes, sightings):
        s = self.session
        kept,prior_cuts = [],[]
        count = 0
        cache = {}
        for lane in lanes:
            walk = lane.walk
            # Identical geometry, clocks and incoming read supports share this
            # join, but retain distinct sweep phases for the next interval.
            key = frozenset(lane.rows.items()),tuple(walk.pending),walk.xyz
            if key not in cache:
                rows,prior = self.model.join(lane.rows,walk.pending,walk.xyz,sightings)
                cache[key] = rows,prior,self.model.entries(rows)
            rows,prior,entry = cache[key]
            if not rows:
                continue
            count += len(rows)
            if count>s.config['branch_budget']:
                raise Unresolved('branch_budget')
            prior_cuts.append((walk.path,prior))
            # Propagate through the gap on this sweep/path and width only.
            sources = tuple((p,b & (entry>>w),w) for p,b,w in lane.sources if b & (entry>>w))
            if lane.sources and not sources:
                raise AssertionError('missing map predecessor')
            kept.append(Lane(walk,lane.sweep,rows,sources,entry))
        return kept,prior_cuts

    def solve(self, sightings):
        kept,prior_cuts = self.joined(self.lanes,sightings)
        if not kept and sightings and self.retry.left:
            kept,prior_cuts = self.joined(self.retry.alternatives(self),sightings)
            self.retry.reports.append(dict(zone=self.session.zone,previous_pts=self.session.last,
                                           trials=self.retry.trials,work=self.retry.work,
                                           retained=len(kept)))
        if not kept:
            raise Unresolved('no_match_under_assumptions')
        self.feedback = prior_cuts
        self.lanes = kept
        for lane in kept:
            lane.walk.pending.clear()
        self.sync_support()
        self.retry.save(kept,self.sample)

    def witness(self, current, sightings):
        for lane in self.lanes:
            for f,node in lane.rows.items():
                if node.bits & (1<<current):
                    z,births = trace_witness(node,current)
                    reads = {a.born:b for a,b in births}
                    source = None
                    if lane.sources:
                        path,d = next((p,w) for p,b,w in lane.sources if z>=w and b & (1<<(z-w)))
                        source = dict(path=asdict(path),A=z-d,gap=d)
                    def actor(a):
                        return dict(birth=self.model.nodes[a.birth]['id'],held=self.model.nodes[a.held]['id'],
                                    born=a.born,group=a.group,B=reads[a.born],d=current-reads[a.born])
                    return dict(A=current,Z=z,Y=current-z,clock=f.clock,path=asdict(lane.walk.path),
                                previous_field=source,
                                births=[dict(node=self.model.nodes[a.birth]['id'],born=a.born,B=b,
                                             xyz=a.pos) for a,b in births],
                                xyz=lane.walk.xyz,home=self.model.nodes[lane.walk.home]['id'],
                                sweep=None if self.window else lane.sweep.sweep,
                                index=None if self.window else lane.sweep.index,
                                matched=[actor(next(a for a in f.actors if o.track in a.tracks))
                                         for o in sightings])
        raise AssertionError('missing field support')

    def describe(self, sightings):
        """Group jointly supported B and current A by d. Never multiply marginals."""
        s = self.session
        joint = defaultdict(int)
        visited = set()
        if len(self.model.read_cache)>32768:
            self.model.read_cache.clear()
        for lane in self.lanes:
            for f,node in lane.rows.items():
                births = tuple(next(a.born for a in f.actors if obs.track in a.tracks)
                               for obs in sightings)
                if (node,births) not in visited:
                    visited.add((node,births))
                    for offsets,mask in read_offsets(node,births,memo=self.model.read_cache).items():
                        joint[offsets] |= mask
        entry_bits = union(lane.entry_bits for lane in self.lanes)
        extrema = sorted({next(numbers(s.bits)),s.bits.bit_length()-1})
        pickup = None
        if self.window:
            used = max(l.sweep.elapsed_upper_ms for l in self.lanes)
            pickup = dict(status='excluded',**asdict(self.window),elapsed_upper_ms=used,
                          remaining_ms=self.window.safe_for_ms-used)
        bridge = {}
        if self.handoff:
            widths = sorted({d for lane in self.lanes for _,_,d in lane.sources})
            bridge['walk_entry'] = dict(self.handoff,supported_draws=widths)
        if self.retry.reports:
            bridge['lag_retry'] = list(self.retry.reports)
        if self.projection:
            bridge['flat_camera'] = self.projection
        return dict(status='conditional',count=s.bits.bit_count(),pickup=pickup,**bridge,
                    witnesses=[self.witness(a,sightings) for a in extrema],
                    current=list(numbers(s.bits)) if s.bits.bit_count()<=32 else None,
                    paths=len(self.lanes),branches=sum(len(lane.rows) for lane in self.lanes),
                    previous_supported=union(b for _,old in self.feedback for b in old.values()).bit_count(),
                    entry_supported=entry_bits.bit_count(),
                    entry_values=list(numbers(entry_bits)) if entry_bits.bit_count()<=32 else None,
                    cue_offsets=sorted({l.walk.path.cue_offset for l in self.lanes}),
                    tracks=[o.track for o in sightings],
                    reads=[dict(d=offsets,count=bits.bit_count(),current_hex=hex(bits))
                           for offsets,bits in sorted(joint.items())],
                    entry_floor=s.floor,seed=s.config['seed'],certified=False)

    def observe(self, name, now, marker, objects, relative_box):
        s = self.session
        if name not in ('F05','F06'):
            if name=='D04' and s.zone=='F06' and self.exterior_pts is None:
                self.exterior_pts = now
            if name=='dark':
                self.cues.clear()
                self.overflow = False
                if self.sample:
                    self.ended = True
            elif name is None and not self.sample:
                while self.cues and self.cues[0][1] is None:
                    self.cues.popleft()
            return None
        if self.walk_proof and self.exterior_pts is not None:
            raise Unresolved('unexpected_field_reentry')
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
            span = ()
            if name in self.projection and 'xywh' in obj:
                left,_,width,_ = obj['xywh']
                px = self.projection[name]
                span = (left-px,left+width+px)
            sightings.append(Sight(sp,(x0-pad,x1+pad,z0-pad,z1+pad),self.first[track],track,span))
        self.solve(sightings)
        s.last = now
        return self.describe(sightings)

"""Observation-driven AT joins on a finite sequence of active JPN field updates.

A vertex carries an AT bitset, never a guessed RNG cursor. The left boundary
supplies clock and occupancy support; observations select reverse edges back to
that boundary. No invisible species is expanded just to fill an encounter table.
"""
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from math import isqrt

from player.attempt_geometry import div, mul
from player.node_domains import Q, node_at
from player.movement import TAU
from rta_birth_relation import eligible_groups, scaled_range
from shrine import opportunity, species_mask


class Unresolved(Exception):
    """The configured model/run budget cannot answer this query."""


def sub(a, b):
    return a[0]-b[0],a[1]-b[1],a[2]-b[2]


def length(v):
    x,y,z = v
    return (isqrt((x*x+y*y+z*z) << 2)+1) >> 1


RETENTION = 0x19000


def in_retention_box(pos, player):
    # 02031118: a closed box, not a radius or a test on the held node.
    return (abs(pos[0]-player[0]) <= RETENTION and abs(pos[1]-player[1]) <= RETENTION
            and abs(pos[2]-player[2]) <= RETENTION)


def outside_field(pos, t, flags=0, state=0):
    """021a1ad0, non-guest. Also used for stationary and newborn leases."""
    if not t.move or flags & 0x0e or state in (8,9) or 0xa08d <= t.zone <= 0xa221:
        return False
    if t.retainers is not None:
        return not any(in_retention_box(pos,p) for p in t.retainers)
    return not in_retention_box(pos,t.xyz) and not any(in_retention_box(pos,p) for p in t.party)


def despawn_reason(a, t):
    if t.move and a.state in (7,11) and not a.alpha:
        return 'fade'
    if outside_field(a.pos,t,a.flags_17d,a.state):
        return 'distance'
    return None


def fade_alpha(alpha, start, ms):
    # AdvanceEffects reloads current from the integer alpha each update;
    # ConfigureTween's slope, however, is fixed at entry (duration 125 ms).
    current = alpha*65535//31
    initial = start*65535//31
    return max(0, (current*125-initial*ms)*31//(65535*125))


def dot(a, b):
    return (sum(x*y for x,y in zip(a,b))+2048) >> 12


def unit(v):
    sq = sum(x*x for x in v)
    if not sq:
        return (0,0,0)
    factor = ((1 << 56)//sq)*isqrt(sq << 2)
    return tuple((factor*x+(1 << 44)) >> 45 for x in v)


def forward_q12(v, facing, distance):
    # JPN 02079238: round the inner product BEFORE dividing by length.
    # Nonpositive projections cannot pass the strict positive threshold.
    projection = dot(v,facing)
    return div(projection,distance) if distance and projection > 0 else 0


def along(p, direction, d):
    return tuple(x+mul(v,d) for x,v in zip(p,direction))


@lru_cache(maxsize=8192)
def project(p, home, target):
    """Point version of 02031468 then 020733d8. None rejects AFTER selection."""
    delta = sub(p,target)
    d = length(delta)
    if home == target or d <= 10*Q:
        return target
    segment = sub(home,target)
    size = length(segment)
    direction = tuple(mul(x,div(Q,size)) for x in segment)
    cosine = dot(direction,tuple(mul(x,div(Q,d)) for x in delta))
    step = mul(d,max(0,cosine))
    nearest = home if step > size else along(target,direction,step)
    r = length(sub(p,nearest))
    if r >= 10*Q:
        return None
    if r:
        v = max(0,Q-div(mul(r,r),100*Q))
        radius = mul((isqrt(v << 32)+512) >> 10,10*Q)
        if radius > 5*Q:
            delta = sub(target,nearest)
            return along(nearest,unit(delta),min(length(delta),radius))
    return target


@dataclass(frozen=True, slots=True)
class Pose:
    xyz: tuple
    facing: tuple
    home: int
    party: tuple = ()


@dataclass(frozen=True, slots=True)
class Tick:
    pts: float
    xyz: tuple
    facing: tuple
    home: int
    tod: int
    true_ms: int = 33
    effective_ms: int = 33
    ticks: int = 2
    pickup: tuple = (0,)  # one shared sweep, not per observation
    party: tuple = ()     # additional same-zone positions
    generate: bool = True
    move: bool = True
    register: bool = True
    before: Pose | None = None  # generation; xyz/facing/home above are post-move
    zone: int = 0         # current Zone3D ID; default ordinary map
    retainers: tuple | None = None  # eligible same-field slots 0..3; None = xyz + party
    wall_slots: tuple = ()  # state 7: collided after this step, flat path by default


@dataclass(frozen=True, slots=True)
class Monster:
    birth: int             # original node, not necessarily still held
    held: int
    group: int
    b: int                 # species read relative to this field's Z
    born: float
    pos: tuple
    facing: tuple
    state: int = 0
    since: int = 0         # effective clock at state entry
    awake: int = 0         # separate start of discovery clock
    first: bool = True
    goal: tuple = ()
    speed: int = 0
    seen: int = 0
    tracks: tuple = ()
    slot: int = 0
    recover: bool = False
    yaw: int = 0
    prohibited: bool = False
    flags_17d: int = 0    # special slot flags; normal walk's 0x40 is tracked by first
    alpha: int = 31       # inherited alpha for escape / explicit fade, not camera visibility
    fade_from: int = 0


@dataclass(frozen=True, slots=True)
class Despawn:
    pts: float
    born: float
    slot: int
    held: int
    pos: tuple
    reason: str


@dataclass(frozen=True, slots=True)
class Field:
    clock: int = 0         # true milliseconds since successful registration
    ms: int = 0            # effective time on the monster-update path
    y: int = 0
    actors: tuple = ()     # visible game slots, in update order, even off camera
    retired: frozenset = frozenset()
    scales: tuple = ()     # optional common projection domain, per history


@dataclass(frozen=True)
class Sight:
    species: int           # 0 = position only; leave the original draw unpinned
    relative: tuple        # xmin,xmax,zmin,zmax (Q12)
    first: float           # already visible by this PTS, not a birth time
    track: int
    span: tuple = ()       # possible screen X of the ground anchor


def holds(nodes, xyz, old, rule):
    """02028460 entry fallback; 020339c8 updates use the OLD index."""
    def distance(i):
        return length(sub(tuple(q*Q for q in nodes[i]['xyz']),xyz))
    if old is None:
        return min(range(len(nodes)),key=distance)
    if rule == 'global':
        return node_at(nodes,xyz)
    if rule == 'adjacent':
        base = distance(old)
        return next((i for i in reversed(nodes[old]['adj']) if distance(i)<base),old)
    if rule == 'retain':
        return old
    raise ValueError('unknown player node rule')


def horizontal(v):
    return v[0],0,v[2]


def spawn_ok(point, tick, actors):
    if point is None or any(length(sub(point,p)) < 7*Q//2 for p in (tick.xyz,*tick.party)):
        return False
    return not any(all(abs(d)<=r for d,r in zip(sub(a.pos,point),(3*Q,5*Q,3*Q)))
                   for a in actors)


def crowded(p, actors):
    count = 0
    for a in actors:
        x,y,z = sub(a.pos,p)
        count += abs(x)<=15*Q and -Q//2<=y<=3*Q//2 and abs(z)<=15*Q
    return count >= 3


class Model:
    def __init__(self, tape, nodes, groups, rules, *, high=False, budget=4096, motion=None):
        self.motion = motion
        self.tape, self.nodes, self.groups = tape,nodes,groups
        self.coords = [tuple(q*Q for q in n['xyz']) for n in nodes]
        self.by_id = {g['id']:g for g in groups}
        self.rules, self.high, self.budget = rules,high,budget
        self.species = {(g['id'],s):species_mask(tape,g,s)
                        for g in groups for s,w in g['entries'] if w}
        self.groups_at = {}
        for n,node in enumerate(nodes):
            for tod in (0,1):
                gs = eligible_groups(groups,node['attr'],tod)
                self.groups_at[n,tod] = [(g,tape.mask(*scaled_range(len(gs),j,j+1)))
                                         for j,g in enumerate(gs)]
        self.selector = lru_cache(maxsize=512)(self._selector)
        # The same slot often moves identically on several incoming masks.
        # Cache only the physical step, never detection, occupancy or reads.
        self.travel = lru_cache(maxsize=4096)(self._travel)

    def _selector(self, xyz, facing, home, tod):
        if not self.nodes[home]['adj']:
            return None
        return opportunity(self.nodes,xyz,facing,tod,False,home=home)

    def shift(self, bits, d):
        if d < 0:
            raise ValueError('negative draw count')
        if bits.bit_length()+d > len(self.tape.raw):
            raise Unresolved('draw_budget')
        return bits << d

    def restrict_draw(self, bits, guard, age=0):
        """Require the read at current cursor minus age; consuming is separate."""
        return bits & (guard << age)

    def choices(self, bits, options, fallback):
        if not fallback:
            yield options[0],bits
            return
        shifted = self.shift(bits,1)
        for j,n in enumerate(options):
            support = self.restrict_draw(shifted, self.tape.mask(modulus=len(options),residue=j))
            if support:
                yield n,support

    def target_facing(self, angle):
        si,co = self.motion.table[(angle << 12)//TAU]
        return int(si),0,int(co)

    def generation(self, f, bits, t):
        if not t.generate:
            yield f,bits
            return
        clock = f.clock+t.true_ms
        f = Field(clock,f.ms,f.y,f.actors,f.retired,f.scales)
        pose = t.before or t
        if clock < 1000 or len(f.actors)>=12 or crowded(pose.xyz,f.actors):
            yield f,bits
            return
        op = self.selector(pose.xyz,pose.facing,pose.home,t.tod)
        choices,mod = op.select({a.held for a in f.actors}) if op else ((),False)
        if not choices:
            yield f,bits
            return
        y = f.y+mod
        for n,selected in self.choices(bits,choices,mod):
            pos = project(pose.xyz,self.coords[pose.home],self.coords[n])
            groups = self.groups_at[n,int(bool(t.tod))]
            if self.nodes[n]['flags'] & 2 or not groups or not spawn_ok(pos,pose,f.actors):
                yield replace(f,y=y),selected
                continue
            for g,guard in groups:
                chosen = self.restrict_draw(self.shift(selected,1), guard)
                if not chosen:
                    continue
                if clock < 1000*g['delay']:
                    yield replace(f,y=y+1),chosen
                    continue
                drawn = self.shift(chosen,1)
                if not t.register:
                    yield replace(f,y=y+2),drawn
                    continue
                yield self.register(f,t,n,g['id'],pos,y+2),drawn

    def register(self, f, t, n, group, pos, b, sight=None):
        # 021a20c0: reuse the first free slot, not the end of birth order.
        slot = next((i for i,a in enumerate(f.actors) if i!=a.slot),len(f.actors))
        facing = unit(sub((t.before or t).xyz,pos))
        yaw = self.motion.bearing(facing[0],facing[2]) if self.motion else 0
        forward = self.target_facing(yaw) if self.motion else unit(horizontal(facing))
        actor = Monster(n,n,group,b,t.pts,pos,forward,since=f.ms,slot=slot,yaw=yaw,
                        seen=sight.species if sight else 0,tracks=(sight.track,) if sight else ())
        actors = f.actors[:slot]+(actor,)+f.actors[slot:]
        return replace(f,clock=0,y=b,actors=actors)

    def behaviours(self, a, y, bits):
        # The same species read is used for detection, speed and later sightings.
        # Combine species with identical ROM behaviour, do not choose a species.
        result = defaultdict(int)
        for sp,weight in self.by_id[a.group]['entries']:
            if not weight or a.seen not in (0,sp):
                continue
            support = self.restrict_draw(bits, self.species[a.group,sp], y-a.b)
            if support:
                if sp not in self.rules:
                    raise Unresolved('missing_behaviour')
                result[self.rules[sp]] |= support
        return result.items()

    def normal(self, a, f, bits, rule):
        """02076df4/02078e60. First mode-1 target need not enter state 2."""
        if rule.mode not in (1,2,3,4,5):
            raise Unresolved('movement_mode')
        options = ()
        target = a.held
        if a.recover and rule.mode!=2:
            # 02079040/02028638: no random choice, ID 0 for a first-index win.
            nearest = holds(self.nodes,a.pos,None,'global')
            target = nearest or next((i for i,n in enumerate(self.nodes) if n['id']==0),None)
            if target is None:
                raise Unresolved('invalid_recovery_node')
        elif not a.first or rule.mode == 2:
            attr = self.by_id[a.group]['attr']
            occupied = {other.held for other in f.actors}
            options = tuple(n for n in self.nodes[a.held]['adj'] if n not in occupied
                            and (not self.nodes[n]['attr'] or self.nodes[n]['attr'] & attr))
        for n,support in self.choices(bits,options or (target,),bool(options)):
            actor = replace(a,first=False,held=n)
            goal = self.coords[n]
            if rule.mode == 2:
                if a.first or n != a.held:
                    raise Unresolved('state_3_motion')
            elif length(sub(goal,a.pos)) >= Q:
                if not 0 <= rule.speed <= 3:
                    raise Unresolved('movement_speed')
                actor = replace(actor,state=2,since=f.ms,goal=goal,recover=False,
                                speed=(0,154,230,450)[rule.speed])
            # A failed enter or a same-state request does not restart the wait.
            yield actor,int(bool(options)),support

    def react(self, a, f, t, bits, rule):
        for state,cost,parity in rule.reactions(self.high,f.ms-a.since):
            support = self.shift(bits,cost)
            if parity is not None:
                support = self.restrict_draw(support, self.tape.mask(modulus=2,residue=parity))
            if not support:
                continue
            if state == 10:
                yield a,0,support
                continue
            if state == 7:
                # 020781e8: negate AFTER 3D normalization, then clear Y.
                # The heading is set once, not steered towards the endpoint.
                direction = horizontal(tuple(-x for x in unit(sub(t.xyz,a.pos))))
                yield replace(a,state=7,since=f.ms,goal=along(a.pos,direction,5*Q),
                              facing=direction,speed=450,first=False),cost,support
                continue
            if state not in (4,5,6):
                raise Unresolved('reaction_state')
            goal = t.xyz if state == 4 else along(a.pos,unit(sub(t.xyz,a.pos)),(10 if state==5 else -10)*Q)
            yield replace(a,state=state,since=f.ms,goal=goal,speed=450,first=False),cost,support

    def _travel(self, a, ticks):
        # Flat unobstructed travel. The held index changes at selection,
        # never by snapping the position to it.
        facing = a.facing if a.state == 7 else unit(sub(a.goal,a.pos))
        if self.motion:
            target = self.motion.bearing(facing[0],facing[2])
            turn = 0x97 if a.state==4 else 0x328
            yaw,dx,dz = self.motion.travel(a.yaw,target,a.speed,turn,ticks)
            x,y,z = a.pos
            return replace(a,pos=(x+dx,y,z+dz),yaw=yaw,
                           facing=facing if a.state == 7 else self.target_facing(target))
        facing = unit(horizontal(facing))
        return replace(a,pos=along(a.pos,facing,a.speed*ticks),facing=facing)

    def movement(self, a, f, t, bits):
        if a.state in (8,9):
            if a.state == 9 and a.flags_17d & 8:
                raise Unresolved('attached_monster_position')  # 0207964c needs party radii
            yield a,0,bits
            return
        if a.state in (7,11):
            # 020332ac advances effects before 02078398 / 02078660. A newly
            # started fade cannot free a slot until a subsequent update.
            if a.state == 11 or a.fade_from:
                start = a.fade_from or a.alpha
                a = replace(a,speed=0,fade_from=start,alpha=fade_alpha(a.alpha,start,t.effective_ms))
            else:
                a = self.travel(a,t.ticks)
                # Only the actor's Y is cleared, NOT the fixed goal's Y.
                if a.alpha == 31 and (a.slot in t.wall_slots or
                                      length(sub(horizontal(a.pos),a.goal)) < 2*Q):
                    a = replace(a,speed=0,fade_from=31)
            yield a,0,bits
            return
        if a.state == 0:
            if f.ms-a.since > 1000:
                a = replace(a,state=1,since=f.ms,awake=f.ms)
            yield a,0,bits
            return
        if a.state in (2,4,5,6,10):
            a = self.travel(a,t.ticks)
        if a.state in (4,5,6):
            d = length(sub(t.xyz,a.pos))
            done = (d>15*Q//2 or d<Q) if a.state==4 else length(horizontal(sub(a.goal,a.pos)))<3*Q//2
            if done:
                # Recovery is not a new random normal decision.
                a = replace(a,state=1,since=f.ms,awake=f.ms,goal=(),speed=0,
                            recover=True,prohibited=a.state==4)
            elif a.state == 4:
                a = replace(a,goal=t.xyz)
            yield a,0,bits
            return
        if a.state == 10:
            for rule,support in self.behaviours(a,f.y,bits):
                yield from self.react(a,f,t,support,rule)
            return
        if a.state not in (1,2):
            raise Unresolved('monster_state')
        v = sub(t.xyz,a.pos)
        distance = length(v)
        detect = not a.prohibited and f.ms-a.awake>=2000 and distance<=15*Q//2
        walk = not a.prohibited and a.state==1 and f.ms-a.since>4000
        if not detect and not walk:
            if a.state == 2 and length(horizontal(sub(a.goal,a.pos)))<Q:
                a = replace(a,state=1,since=f.ms,speed=0,goal=())
            yield a,0,bits
            return
        for rule,support in self.behaviours(a,f.y,bits):
            if detect and rule.notices(f.ms-a.awake,distance,forward_q12(v,a.facing,distance),state=a.state):
                yield replace(a,state=10,since=f.ms,goal=t.xyz,speed=0),0,support
            elif walk:
                yield from self.normal(a,f,support,rule)
            elif a.state==2 and length(horizontal(sub(a.goal,a.pos)))<Q:
                yield replace(a,state=1,since=f.ms,speed=0,goal=()),0,support
            else:
                yield a,0,support

    def advance(self, f, bits, t):
        for child,mask,_,_ in self.advance_events(f,bits,t):
            yield child,mask

    def advance_events(self, f, bits, t, *, proven=None):
        """Registration precedes pickup and slot updates, even for a zero-lifetime birth."""
        if not 0<=t.true_ms<=50 or t.effective_ms<0 or not 0<=t.ticks<=3 or not t.pickup:
            raise ValueError('invalid field update')
        generated = self.generation(f,bits,t) if proven is None else (proven,)
        for g,after in generated:
            born = None
            if len(g.actors) > len(f.actors):
                born = next(a for a in g.actors if a.b == g.y)
            for child,mask,removed in self._slot_updates(g,after,t):
                yield child,mask,born,removed

    def after_generation(self, g, after, t):
        for child,mask,_ in self._slot_updates(g,after,t):
            yield child,mask

    def _slot_updates(self, g, after, t):
        for d in t.pickup:
            row = Field(g.clock,g.ms+(t.effective_ms if t.move else 0),g.y+d,g.actors,g.retired,g.scales)
            pending = [(row,self.shift(after,d),())]
            if t.move:
                for original in row.actors:
                    following = []
                    for w,mask,removed in pending:
                        for actor,cost,valid in self.movement(original,w,t,mask):
                            reason = despawn_reason(actor,t)
                            if reason:
                                # Free the updated lease before the next slot, not
                                # before this tick's generation or this actor's draw.
                                population = tuple(a for a in w.actors if a is not original)
                                event = Despawn(t.pts,actor.born,actor.slot,actor.held,actor.pos,reason)
                                following.append((replace(w,y=w.y+cost,actors=population,
                                                          retired=w.retired.union(actor.tracks)),
                                                  valid,removed+(event,)))
                            elif actor is original and not cost:
                                following.append((w,valid,removed))
                            else:
                                i = w.actors.index(original)
                                population = w.actors[:i]+(actor,)+w.actors[i+1:]
                                following.append((replace(w,y=w.y+cost,actors=population),valid,removed))
                    pending = following
                    if len(pending)>self.budget:
                        raise Unresolved('branch_budget')
            yield from pending

    def match(self, f, bits, xyz, sightings, reach=0, *, geometry_only=False):
        """Injective right boundary. Track continuity is independent of leases."""
        def bind(i, used, actors, support):
            if i==len(sightings):
                yield replace(f,actors=actors),support
                return
            s = sightings[i]
            x0,x1,z0,z1 = s.relative
            if s.track in f.retired:
                return
            for j,a in enumerate(actors):
                if j in used or a.born>s.first or (s.species and a.seen not in (0,s.species)):
                    continue
                if any(s.track in other.tracks for k,other in enumerate(actors) if k!=j):
                    continue
                x,_,z = sub(a.pos,xyz)
                if not (x0-reach<=x<=x1+reach and z0-reach<=z<=z1+reach):
                    continue
                valid = support if geometry_only or not s.species else self.restrict_draw(
                    support, self.species.get((a.group,s.species),0), f.y-a.b)
                if valid:
                    tracks = a.tracks if s.track in a.tracks else a.tracks+(s.track,)
                    actor = replace(a,seen=s.species or a.seen,tracks=tracks)
                    yield from bind(i+1,used|{j},actors[:j]+(actor,)+actors[j+1:],valid)
        yield from bind(0,set(),f.actors,bits)

    @staticmethod
    def deadlines(ticks, sightings):
        # Send the right-hand demands to their latest possible birth cuts
        # BEFORE growing occupancy support. Beyond each deadline an actor
        # must already exist; it can still travel, but not change its B.
        deadlines = defaultdict(list)
        reach = 0
        for i in reversed(range(len(ticks))):
            t = ticks[i]
            reach += 450*t.ticks if t.move else 0
            if any(s.first<t.pts and (not i or ticks[i-1].pts<=s.first) for s in sightings):
                deadlines[i] = ([s for s in sightings if s.first<t.pts],reach)
        return deadlines

    def join(self, parents, ticks, xyz, sightings):
        """Explicit offsets: end support and the exact supported previous cut."""
        deadlines = self.deadlines(ticks,sightings)
        rows = parents
        layers = []
        for i,t in enumerate(ticks):
            if i in deadlines:
                due,radius = deadlines[i]
                feasible = defaultdict(int)
                for f,bits in rows.items():
                    for _,mask in self.match(f,bits,xyz,due,radius):
                        feasible[f] |= mask
                if not feasible:
                    return {},{}
                rows = feasible
            incoming = defaultdict(list)
            following = defaultdict(int)
            for parent,bits in rows.items():
                for child,mask in self.advance(parent,bits,t):
                    incoming[child].append((parent,mask))
                    following[child] |= mask
                    if len(following)>self.budget:
                        raise Unresolved('branch_budget')
            rows = following
            layers.append(incoming)
        end,needed = defaultdict(int),defaultdict(int)
        for f,bits in rows.items():
            for bound,mask in self.match(f,bits,xyz,sightings):
                end[bound] |= mask
                needed[f] |= mask
                if len(end)>self.budget:
                    raise Unresolved('branch_budget')
        for layer in reversed(layers):
            prior = defaultdict(int)
            for child,required in needed.items():
                for parent,allowed in layer[child]:
                    valid = required & allowed
                    if valid:
                        prior[parent] |= valid >> (child.y-parent.y)
            needed = prior
        return dict(end),dict(needed)

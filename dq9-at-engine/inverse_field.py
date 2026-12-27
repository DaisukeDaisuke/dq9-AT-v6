"""Clocked field inverse queries. No Field or Monster is materialised here.

A demand is a set of observations still to be supplied by births in the
suffix. Bit i on its vertex means that the suffix can start at cursor i;
it is NOT a marginal on the entry AT. Each arc keeps its own draw guard.
Unknown occupancy/motion gives a *necessary* precondition. Its exact guard
must be discharged against the same left witness, never another lane.
"""
from collections import defaultdict
from dataclasses import dataclass

from field import Unresolved, crowded, outside_field, project, spawn_ok
from foot_domain import intersect
from run import union


@dataclass(frozen=True, slots=True)
class Site:
    held: int
    group: int
    pos: tuple
    flags_17d = 0  # 020733d8 passes zero to normal registration


@dataclass(frozen=True, slots=True)
class Trial:
    width: int
    guard: int               # at generation exit (B on successful registration)
    site: Site | None = None


IDLE = (Trial(0,-1),)


def trials(model, t, clock, actors):
    """Exact local inverse alphabet given the *pre*-selection leases.

    clock includes this tick. A rejection after a draw doesn't undo it.
    This does not apply a transition, split an AT set or create an actor.
    """
    p = t.before or t
    if not t.generate or clock<1000 or len(actors)>=12 or crowded(p.xyz,actors):
        return IDLE
    op = model.selector(p.xyz,p.facing,p.home,t.tod)
    choices,fallback = op.select({a.held for a in actors}) if op else ((),False)
    if not choices:
        return IDLE
    result = defaultdict(int)
    for j,n in enumerate(choices):
        select = model.tape.mask(modulus=len(choices),residue=j) if fallback else -1
        pos = project(p.xyz,model.coords[p.home],model.coords[n])
        groups = model.groups_at[n,int(bool(t.tod))]
        if model.nodes[n]['flags'] & 2 or not groups or not spawn_ok(pos,p,actors):
            result[int(fallback),None] |= select
            continue
        for group,guard in groups:
            valid = guard & (select<<1)
            if clock < 1000*group['delay']:
                result[1+fallback,None] |= valid
            else:
                birth = Site(n,group['id'],pos) if t.register else None
                result[2+fallback,birth] |= valid<<1
    return tuple(Trial(w,mask,site) for (w,site),mask in result.items())


def static_prefix(model, f, ticks):
    """Ch.38: only forced leases. Stop on the first ambiguous change.

    No species, slot state, RNG cursor or alternative history is predicted.
    A new stationary slot cannot detect until >1000 + >=2000 effective ms.
    """
    clock,actors,ms = f.clock,f.actors,f.ms
    if any(a.state not in (0,1) for a in actors):
        return
    limit = min((a.since+3000 if not a.state else min(a.awake+1999,a.since+4000)
                 for a in actors),default=None)
    for t in ticks:
        if t.move:
            ms += t.effective_ms
            if limit is not None and ms>limit:
                return
        if t.generate:
            clock += t.true_ms
        local = trials(model,t,clock,actors)
        yield local
        sites = {r.site for r in local}
        if len(sites)!=1:
            return
        site, = sites
        if site:
            actors += (site,)
            clock = 0
            bound = ms-(t.effective_ms if t.move else 0)+3000
            limit = min(limit,bound) if limit is not None else bound
        if t.move and actors:
            actors = tuple(a for a in actors if not outside_field(a.pos,t,a.flags_17d))


def possible_births(model, t, upper):
    """Delayed lease test: higher ranked nodes must be occupied, or ALL
    positive nodes must be occupied for fallback. The concrete order and
    modulus are checked at discharge, before creating the physical child.
    """
    if not t.generate or not t.register or upper<1000:
        return
    p = t.before or t
    op = model.selector(p.xyz,p.facing,p.home,t.tod)
    if not op:
        return
    for n in op.candidates:
        if model.nodes[n]['flags'] & 2:
            continue
        pos = project(p.xyz,model.coords[p.home],model.coords[n])
        if not spawn_ok(pos,p,()) or outside_field(pos,t):
            continue
        for g,guard in model.groups_at[n,int(bool(t.tod))]:
            if upper>=1000*g['delay']:
                yield Trial(2 if n in op.ranked else 3,guard<<1,Site(n,g['id'],pos))


def covers(pos, xyz, sight, radius):
    x,z = pos[0]-xyz[0],pos[2]-xyz[2]
    x0,x1,z0,z1 = sight.relative
    return x0-radius<=x<=x1+radius and z0-radius<=z<=z1+radius


def undo(bits, widths):
    return union(bits>>w for w in widths) if bits!=-1 else -1


@dataclass(slots=True)
class Arc:
    trial: Trial | None       # None: suspended hidden/failure/idle predicate
    bind: int                 # zero or one observation bit
    before: int              # supporting pre-generation ATs
    after: int               # required after movement


@dataclass(slots=True)
class Layer:
    fixed: tuple | None
    edges: dict
    stationary_birth: bool


class Query:
    """Generate parent demands from T to the previous cut. Complexity in
    the observation subsets, not in permutations of unobserved histories.
    The right mask is rebased at every step, so different suffix widths can
    share a subproblem; the actual widths remain on distinct arcs.
    """
    def __init__(self, model, parents, ticks, xyz, sights):
        self.sights = sights
        self.xyz = xyz
        if any(not 0<=t.true_ms<=50 or t.effective_ms<0 or not 0<=t.ticks<=3 or
               not t.pickup or min(t.pickup)<0 for t in ticks):
            raise ValueError('invalid field update')
        self.duration = sum(t.effective_ms for t in ticks if t.move)
        self.layers = []
        self.reach = 0
        self.left = {0:-1}
        self.stats = model.stats
        if not parents or not ticks or not sights:
            return
        if all(s.first<ticks[0].pts for s in sights):
            self.reach = sum(450*t.ticks for t in ticks if t.move)
            return
        # No left physical expansion. Supply a single forced footprint only
        # where it is known. An uncertain footprint is not an empty map.
        fixed = list(static_prefix(model,next(iter(parents)),ticks)) if len(parents)==1 else []
        self.stats['forced_ticks'] += len(fixed)
        clock = max(f.clock for f in parents)
        elapsed = 0
        max_at = max(n.bits.bit_length()-1 for n in parents.values())
        slots = max(len(f.actors) for f in parents)
        bounds = []
        for i,t in enumerate(ticks):
            if t.generate:
                clock += t.true_ms
            if t.move:
                elapsed += t.effective_ms
            local = fixed[i] if i<len(fixed) else None
            # One movement draw at most per active slot. A new slot cannot
            # consult a behaviour in its first 3000 effective milliseconds.
            moves = 0 if local or not t.move else min(12,slots+(clock//1000 if elapsed>3000 else 0))
            width = max(r.width for r in local) if local else (3 if t.generate and clock>=1000 else 0)
            bounds.append((clock,moves,max_at,width))
            max_at += width+max(t.pickup)+moves

        # Start with the empty demand at T. Undo the movement and pickup
        # consumers FIRST. Only now can we test a species bit at B.
        ms = 0
        outside = -1 << len(model.tape.raw)
        for i in reversed(range(len(ticks))):
            t = ticks[i]
            upper,moves,cap,width = bounds[i]
            local = fixed[i] if i<len(fixed) else None
            if t.move:
                ms += t.effective_ms
                self.reach += 450*t.ticks
            radius = 0 if ms<=3000 else self.reach
            demands = defaultdict(int)
            edges = defaultdict(list)
            earlier = (1<<(cap+1))-1
            # Don't infer impossibility from an exhausted tape. An actual
            # crossing must reach model.shift and be reported as unresolved.
            unknown = outside if cap+width>=len(model.tape.raw) else 0
            options = local if local is not None else possible_births(model,t,upper)
            if all(t.pts>s.first for s in sights):
                options = ()
            bindings = []
            for r in options:
                # A newborn that dies immediately still consumes on the
                # hidden arc, but cannot supply any end-of-update sight.
                if not r.site or outside_field(r.site.pos,t):
                    continue
                for j,s in enumerate(sights):
                    if t.pts>s.first or not covers(r.site.pos,xyz,s,radius):
                        continue
                    # A position-only track still needs a successful registration
                    # and its full draw width. Delay only the species predicate.
                    sp = model.species.get((r.site.group,s.species)) if s.species else -1
                    if sp is not None:
                        bindings.append((1<<j,r,sp))
            for need,after in self.left.items():
                at_b = undo(undo(after,range(moves+1)),t.pickup)
                if local is None:
                    # Undetermined lease, crowding, clock or failed trial.
                    # A single suspended arc, not four free draw choices.
                    valid = earlier & undo(at_b,range(width+1))
                    if valid:
                        demands[need] |= valid
                        edges[need].append(Arc(None,0,valid,after))
                else:
                    for r in local:
                        valid = earlier & ((at_b & (r.guard|unknown))>>r.width)
                        if valid:
                            demands[need] |= valid
                            edges[need].append(Arc(r,0,valid,after))
                for bit,r,sp in bindings:
                    if need & bit:
                        continue
                    valid = earlier & ((at_b & ((r.guard & sp)|unknown))>>r.width)
                    if not valid:
                        self.stats['read_rejects'] += 1
                        continue
                    demands[need|bit] |= valid
                    edges[need|bit].append(Arc(r,bit,valid,after))
                    self.stats['birth_arcs'] += 1
                    if len(demands)>model.budget+1:
                        raise Unresolved('branch_budget')
            self.layers.append(Layer(local,dict(edges),not radius))
            self.left = demands
        self.layers.reverse()

    def old(self, need):
        return [s for j,s in enumerate(self.sights) if not need & (1<<j)]

    def prove(self, model, i, f, bits, t, need):
        """Discharge the actual left occupancy on an existing reverse arc.
        Yield no physical state until its own AT preimage is nonempty.
        """
        layer = self.layers[i]
        clock = f.clock+(t.true_ms if t.generate else 0)
        local = layer.fixed
        for arc in layer.edges.get(need,()):
            pre = bits & arc.before
            if not pre:
                continue
            if local is None:
                local = trials(model,t,clock,f.actors)
            for r in (arc.trial,) if layer.fixed is not None else local:
                if arc.trial is not None and (r.site!=arc.trial.site or r.width!=arc.trial.width):
                    continue
                mask = model.shift(pre,r.width) & r.guard
                if not mask:
                    continue
                sight = self.sights[arc.bind.bit_length()-1] if arc.bind else None
                if sight and sight.span and layer.stationary_birth:
                    x,_,z = r.site.pos
                    if intersect(f.scales,x-self.xyz[0],z-self.xyz[2],sight.span) is None:
                        self.stats['projection_rejects'] += 1
                        continue
                yield r,clock,mask,sight,need^arc.bind,arc.after

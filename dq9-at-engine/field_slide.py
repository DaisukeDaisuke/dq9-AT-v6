"""Persistent AT support for clocked fields. Physical state is not a draw log.

In the compact keys Field.y and Monster.b are zero: the edge records its
width and the (possibly interior) species read. Never union the masks of
unrelated incoming edges when looking up an old read. Model.join is the
explicit-offset reference implementation.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace

from field import Despawn, Field, Model, Monster, Unresolved, despawn_reason, length, sub
from player.node_domains import Q
from foot_domain import intersect
from inverse_field import Query, covers
from run import union


@dataclass(frozen=True, slots=True)
class Edge:
    parent: 'Support'
    mask: int                 # allowed AFTER the transition
    width: int = 0
    birth: Monster | None = None  # registration, even if removed on this update
    despawns: tuple[Despawn, ...] = ()


@dataclass(eq=False, slots=True, frozen=True)
class Support:
    bits: int
    edges: tuple = ()         # no edges = map entry
    boundary: Field | None = None  # physical state at the start of a join


def merge(edges, boundary=None):
    if boundary is None and len(edges)==1:
        e = edges[0]
        if not e.width and not e.despawns and e.mask==e.parent.bits:
            return e.parent
    return Support(union(e.mask for e in edges),tuple(edges),boundary)


def _postorder(root, memo, dependencies):
    """Visit only missing subproblems, without a Python frame per cut."""
    stack = [(root,False)]
    while stack:
        key,ready = stack.pop()
        if key in memo:
            continue
        if ready:
            yield key
        else:
            stack.append((key,True))
            stack.extend((child,False) for child in dependencies(key) if child not in memo)


def constrain(node, born, allowed, memo):
    """Keep just the paths whose draw at 'born' satisfies allowed, not
    just their end bits. Two such paths can reconverge at the same AT.
    """
    root = node,born,allowed
    def dependencies(key):
        for e in key[0].edges:
            if e.birth is None or e.birth.born!=born:
                yield e.parent,born,allowed

    for key in _postorder(root,memo,dependencies):
        n = key[0]
        kept = []
        for e in n.edges:
            if e.birth is not None and e.birth.born==born:
                parent = e.parent
                mask = e.mask & (allowed << (e.width-e.birth.b))
            else:
                parent = memo[e.parent,born,allowed]
                mask = e.mask & (parent.bits << e.width)
            if mask:
                kept.append(e if parent is e.parent and mask==e.mask else replace(e,parent=parent,mask=mask))
        memo[key] = n if n.edges and tuple(kept)==n.edges else merge(kept,n.boundary)
    return memo[root]


def feedback(rows, *, entry=False):
    """Reverse one cut or all the way to the empty map. Each parent gets
    only the preimage on its own edge, even where different widths meet.
    """
    result = defaultdict(int)
    pending = list((n,n.bits) for n in rows.values())
    visited = defaultdict(int)
    while pending:
        n,bits = pending.pop()
        bits &= ~visited[n]
        if not bits:
            continue
        visited[n] |= bits
        if not n.edges or (not entry and n.boundary is not None):
            result[n.boundary] |= bits
            continue
        for e in n.edges:
            pending.append((e.parent,(bits & e.mask)>>e.width))
    return dict(result)


def cut_widths(rows):
    """Last solved AT masks by (entry to last cut, last cut to join end).

    The tail may have constrained an old species read. Ask the surviving
    boundary node, not the original unfiltered parent, for its entry ages.
    """
    result = defaultdict(int)
    ages = {}
    pending = [(n,0,n.bits) for n in rows.values()]
    visited = defaultdict(int)
    while pending:
        n,width,bits = pending.pop()
        bits &= ~visited[n,width]
        if not bits:
            continue
        visited[n,width] |= bits
        if n.boundary is not None:
            if n not in ages:
                ages[n] = read_offsets(n,(),include_entry=True)
            for (y,),mask in ages[n].items():
                if bits & mask:
                    result[y,width] |= bits & mask
        elif not n.edges:
            raise ValueError('missing observation cut')
        else:
            for e in n.edges:
                pending.append((e.parent,width+e.width,(bits & e.mask)>>e.width))
    return dict(result)


def read_offsets(node, births, *, include_entry=False, memo=None):
    """Joint d=A-B on the SAME path; optionally prepend the entry age Y."""
    entry = object()
    root = node,(entry,)+births if include_entry else births
    if memo is None:
        memo = {}
    def dependencies(key):
        n,wanted = key
        if wanted:
            for e in n.edges:
                older = wanted if e.birth is None else tuple(b for b in wanted if b!=e.birth.born)
                yield e.parent,older

    for key in _postorder(root,memo,dependencies):
        n,wanted = key
        if not wanted:
            memo[key] = {():n.bits}
            continue
        if not n.edges and wanted==(entry,):
            memo[key] = {(0,):n.bits}
            continue
        out = defaultdict(int)
        for e,dep in zip(n.edges,dependencies(key)):
            born = e.birth.born if e.birth is not None else None
            for offsets,bits in memo[dep].items():
                mask = (bits << e.width) & e.mask
                if mask:
                    it = iter(offsets)
                    ages = tuple(e.width-e.birth.b if b==born else next(it)+e.width for b in wanted)
                    out[ages] |= mask
        memo[key] = dict(out)
    return memo[root]


def witness(node, current):
    """One connected entry and its birth reads, not independent minima."""
    births = []
    while node.edges:
        edge = next(e for e in node.edges if e.mask & (1<<current))
        current -= edge.width
        if edge.birth is not None:
            births.append((edge.birth,current+edge.birth.b))
        node = edge.parent
    return current,tuple(reversed(births))


class _NeedRead(Exception):
    pass


class Slide(Model):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.stats = Counter()
        self.read_cache = {}
        self.entry_cache = {}

    def entries(self, rows):
        # The preimage is reusable only for a whole supported subgraph.
        # A narrower request must go through the individual incoming edges.
        cache = self.entry_cache
        if len(cache)>16384:
            cache.clear()
        result = 0
        for root in rows.values():
            pending = [(root,root.bits)]
            visited = defaultdict(int)
            bits = 0
            while pending:
                n,b = pending.pop()
                if n in cache and b==n.bits:
                    bits |= cache[n]
                    continue
                b &= ~visited[n]
                if not b:
                    continue
                visited[n] |= b
                if not n.edges:
                    bits |= b
                else:
                    for e in n.edges:
                        pending.append((e.parent,(b & e.mask)>>e.width))
            cache[root] = bits
            result |= bits
        return result

    def behaviours(self, a, y, bits):
        if not a.seen:
            raise _NeedRead(a)
        if a.seen not in self.rules:
            raise Unresolved('missing_behaviour')
        return ((self.rules[a.seen],bits),)

    def transitions(self, f, node, tick, memo, proof=None):
        # The first part of a demanded edge has already been checked at B.
        # Re-check support on that SAME edge after a deferred behaviour read.
        try:
            proven,after = None,-1
            if proof is not None:
                r,clock,mask,sight,after = proof
                mask &= node.bits << r.width
                if not mask:
                    return
                if r.site:
                    site = r.site
                    g = self.register(f,tick,site.held,site.group,site.pos,r.width,sight)
                else:
                    g = Field(clock,f.ms,r.width,f.actors,f.retired,f.scales)
                proven = g,mask
            # Buffer until all deferred behaviour reads succeed.
            children = list(self.advance_events(f,node.bits,tick,proven=proven))
        except _NeedRead as request:
            a, = request.args
            # A representative is local to this tick, NOT a sighting. Keep
            # the union of equal rules on the original birth edge instead.
            groups = {}
            for sp,weight in self.by_id[a.group]['entries']:
                if weight:
                    rule = self.rules.get(sp)
                    rep,mask = groups.get(rule,(sp,0))
                    groups[rule] = rep,mask | self.species[a.group,sp]
            for sp,mask in groups.values():
                valid = constrain(node,a.born,mask,memo)
                if not valid.bits:
                    continue
                actors = tuple(replace(x,seen=sp) if x.born==a.born else x for x in f.actors)
                for child,edge in self.transitions(replace(f,actors=actors),valid,tick,memo,proof):
                    actors = tuple(replace(x,seen=0) if x.born==a.born else x for x in child.actors)
                    yield replace(child,actors=actors),edge
            return
        for child,mask,born,removed in children:
            mask &= after
            if not mask:
                continue
            if born is not None:
                actors = tuple(replace(a,b=0) if a.b else a for a in child.actors)
            else:
                actors = child.actors
            state = replace(child,y=0,actors=actors) if child.y else child
            yield state,Edge(node,mask,child.y,born,removed)

    def pin_reads(self, state, bound, node, memo, mask=-1):
        """Constrain newly identified actors on their own original edges."""
        for a,b in zip(state.actors,bound.actors,strict=True):
            if b.seen and not a.seen:
                node = constrain(node,a.born,self.species.get((a.group,b.seen),0),memo)
                if not node.bits & mask:
                    break
        return node

    def anchors(self, parents, query, xyz, memo):
        # A track not supplied by a reverse birth arc must already have
        # existed. Bind its ORIGINAL read before considering any movement.
        incoming = defaultdict(list)
        for need,mask in query.left.items():
            old = query.old(need)
            for f,n in parents.items():
                if len(old)>len(f.actors) or not mask & n.bits:
                    continue
                if need and any(need & (1<<j) and (s.track in f.retired or
                                any(s.track in a.tracks for a in f.actors))
                                for j,s in enumerate(query.sights)):
                    continue
                for bound,_ in self.match(f,n.bits,xyz,old,query.reach,geometry_only=True):
                    if not self.stationary_ok(bound,query,old):
                        continue
                    valid = self.pin_reads(f,bound,n,memo,mask)
                    bits = valid.bits & mask
                    if bits:
                        boundary = merge([Edge(valid,bits)],f)
                        incoming[bound,need].append(Edge(boundary,bits))
                        if len(incoming)>self.budget:
                            raise Unresolved('branch_budget')
        return {key:merge(edges) for key,edges in incoming.items()}

    @staticmethod
    def stationary_ok(f, query, old):
        domain = f.scales
        for s in old:
            if not s.span:
                continue
            a = next(a for a in f.actors if s.track in a.tracks)
            end = f.ms+query.duration
            if ((a.state==0 and end-a.since<=3000) or
                    (a.state==1 and end-a.awake<2000 and end-a.since<=4000)):
                domain = intersect(domain,a.pos[0]-query.xyz[0],a.pos[2]-query.xyz[2],s.span)
                if domain is None:
                    return False
        return True

    @staticmethod
    def finish(f, xyz, sightings):
        # Assignment and reads were pinned at the left cut or at birth.
        domain = f.scales
        for s in sightings:
            a = next((a for a in f.actors if s.track in a.tracks),None)
            if a is None or s.track in f.retired or not covers(a.pos,xyz,s,0):
                return None
            if s.span:
                domain = intersect(domain,a.pos[0]-xyz[0],a.pos[2]-xyz[2],s.span)
                if domain is None:
                    return None
        return f if domain==f.scales else replace(f,scales=domain)

    @staticmethod
    def quiet(f, t):
        # A clock-only interval has exactly one predecessor and no read.
        # Don't build a physical edge for each idle slot at each update.
        clock = f.clock+(t.true_ms if t.generate else 0)
        if (t.generate and clock>=1000) or t.pickup!=(0,) or t.party:
            return None
        if not t.move:
            return Field(clock,f.ms,0,f.actors,f.retired,f.scales)
        ms = f.ms+t.effective_ms
        for a in f.actors:
            if a.state==0:
                if ms-a.since>1000:
                    return None
            elif a.state==1:
                if not a.prohibited and (ms-a.since>4000 or (ms-a.awake>=2000 and
                        length(sub(t.xyz,a.pos))<=15*Q//2)):
                    return None
            else:
                return None
            if despawn_reason(a,t):
                return None
        return Field(clock,ms,0,f.actors,f.retired,f.scales)

    def join(self, parents, ticks, xyz, sightings):
        query = Query(self,parents,ticks,xyz,sightings)
        memo = {}
        rows = self.anchors(parents,query,xyz,memo)
        if not rows:
            self.stats['rejected_before_physics'] += 1
            return {},{}
        for i,t in enumerate(ticks):
            incoming = defaultdict(list)
            for (f,need),node in rows.items():
                idle = self.quiet(f,t)
                if idle is not None:
                    incoming[idle,need].append(Edge(node,node.bits))
                    continue
                self.stats['physical_checks'] += 1
                if not need:
                    # All reads already pinned: this is the B -> A tail,
                    # not an unconstrained search for the observed births.
                    for child,edge in self.transitions(f,node,t,memo):
                        incoming[child,0].append(edge)
                else:
                    for r,clock,mask,sight,rest,after in query.prove(self,i,f,node.bits,t,need):
                        proof = r,clock,mask,sight,after
                        for child,edge in self.transitions(f,node,t,memo,proof):
                            incoming[child,rest].append(edge)
                if len(incoming)>self.budget:
                    raise Unresolved('branch_budget')
            rows = {key:merge(edges) for key,edges in incoming.items()}
            if not rows:
                return {},{}
        # Exact position, survival and injectivity for the already bound tracks.
        end = defaultdict(list)
        for (f,need),n in rows.items():
            if not need:
                bound = self.finish(f,xyz,sightings)
                if bound is not None:
                    end[bound].append(Edge(n,n.bits))
        final = {f:merge(edges) for f,edges in end.items()}
        return final,feedback(final)

"""Persistent AT support for clocked fields. Physical state is not a draw log.

In the compact keys Field.y and Monster.b are zero: the edge records its
width and the (possibly interior) species read. Never union the masks of
unrelated incoming edges when looking up an old read. Model.join is the
explicit-offset reference implementation.
"""
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache

from field import Field, Model, Monster, Unresolved
from run import union


@dataclass(frozen=True, slots=True)
class Edge:
    parent: 'Support'
    mask: int                 # allowed AFTER the transition
    width: int = 0
    birth: Monster | None = None  # b is relative to edge start


@dataclass(eq=False, slots=True, frozen=True)
class Support:
    bits: int
    edges: tuple = ()         # no edges = map entry
    boundary: Field | None = None  # physical state at the start of a join


def merge(edges, boundary=None):
    if boundary is None and len(edges)==1:
        e = edges[0]
        if not e.width and e.mask==e.parent.bits:
            return e.parent
    return Support(union(e.mask for e in edges),tuple(edges),boundary)


def constrain(node, born, allowed, memo):
    """Keep just the paths whose draw at 'born' satisfies allowed, not
    just their end bits. Two such paths can reconverge at the same AT.
    """
    key = node,born,allowed
    if key in memo:
        return memo[key]
    kept = []
    for e in node.edges:
        if e.birth is not None and e.birth.born==born:
            parent = e.parent
            mask = e.mask & (allowed << (e.width-e.birth.b))
        else:
            parent = constrain(e.parent,born,allowed,memo)
            mask = e.mask & (parent.bits << e.width)
        if mask:
            kept.append(e if parent is e.parent and mask==e.mask else Edge(parent,mask,e.width,e.birth))
    result = node if tuple(kept)==node.edges and node.edges else merge(kept,node.boundary)
    memo[key] = result
    return result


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


def read_offsets(node, births, *, include_entry=False):
    """Joint d=A-B on the SAME path; optionally prepend the entry age Y."""
    entry = object()
    @lru_cache(None)
    def visit(n, wanted):
        if not wanted:
            return {():n.bits}
        if not n.edges and wanted==(entry,):
            return {(0,):n.bits}
        out = defaultdict(int)
        for e in n.edges:
            born = e.birth.born if e.birth is not None else None
            older = tuple(b for b in wanted if b!=born)
            for offsets,bits in visit(e.parent,older).items():
                mask = (bits << e.width) & e.mask
                if mask:
                    it = iter(offsets)
                    key = tuple(e.width-e.birth.b if b==born else next(it)+e.width for b in wanted)
                    out[key] |= mask
        return dict(out)
    result = visit(node,(entry,)+births if include_entry else births)
    visit.cache_clear()
    return result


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
    def behaviours(self, a, y, bits):
        if not a.seen:
            raise _NeedRead(a)
        if a.seen not in self.rules:
            raise Unresolved('missing_behaviour')
        return ((self.rules[a.seen],bits),)

    def transitions(self, f, node, tick, memo):
        # No speculative species split on birth. Only a movement decision
        # that actually consults a rule can force the old read here.
        try:
            children = list(self.advance(f,node.bits,tick))
        except _NeedRead as request:
            a, = request.args
            for sp,weight in self.by_id[a.group]['entries']:
                if not weight:
                    continue
                valid = constrain(node,a.born,self.species[a.group,sp],memo)
                if valid.bits:
                    actors = tuple(replace(x,seen=sp) if x.born==a.born else x for x in f.actors)
                    yield from self.transitions(replace(f,actors=actors),valid,tick,memo)
            return
        for child,mask in children:
            born = next((a for a in child.actors if a.b),None)
            if born is not None:
                actors = tuple(replace(a,b=0) if a is born else a for a in child.actors)
            else:
                actors = child.actors
            state = replace(child,y=0,actors=actors) if child.y else child
            yield state,Edge(node,mask,child.y,born)

    def join(self, parents, ticks, xyz, sightings):
        # Right-hand deadlines constrain live slots. Only the final match
        # binds tracks; a feasible intermediate assignment need not be unique.
        deadlines = self.deadlines(ticks,sightings)
        rows = {f:merge([Edge(n,n.bits)],f) for f,n in parents.items()}
        memo = {}
        for i,t in enumerate(ticks):
            incoming = defaultdict(list)
            for f,node in rows.items():
                if i in deadlines:
                    due,radius = deadlines[i]
                    if not any(self.match(f,node.bits,xyz,due,radius,geometry_only=True)):
                        continue
                for child,edge in self.transitions(f,node,t,memo):
                    incoming[child].append(edge)
                    if len(incoming)>self.budget:
                        raise Unresolved('branch_budget')
            rows = {f:merge(edges) for f,edges in incoming.items()}
            if not rows:
                return {},{}
        end = defaultdict(list)
        for f,node in rows.items():
            for bound,_ in self.match(f,node.bits,xyz,sightings,geometry_only=True):
                valid = node
                for old,a in zip(f.actors,bound.actors):
                    if a.seen and not old.seen:
                        valid = constrain(valid,a.born,self.species.get((a.group,a.seen),0),memo)
                        if not valid.bits:
                            break
                if valid.bits:
                    end[bound].append(Edge(valid,valid.bits))
                    if len(end)>self.budget:
                        raise Unresolved('branch_budget')
        final = {f:merge(edges) for f,edges in end.items()}
        return final,feedback(final)

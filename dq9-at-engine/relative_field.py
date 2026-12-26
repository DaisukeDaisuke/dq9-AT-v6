"""Inverse field cuts before connecting a numbered AT tape.

One word is a set of possible 15-bit returns, NOT a sample from an RNG.
Different words are independent in this relaxation. A reread intersects the
original word. Edges keep endpoint assignments on the very same trajectory.
"""
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache

from field import Field, Model, Unresolved
from foot_domain import intersect
from inverse_field import covers, possible_births


class Raw:
    @staticmethod
    @lru_cache(None)
    def mask(lo=0, hi=32768, modulus=1, residue=0):
        if modulus == 1:
            return ((1 << (hi-lo))-1) << lo
        return sum(1 << r for r in range(lo, hi) if r % modulus == residue)


@dataclass(eq=False, slots=True)
class Cut:
    time: int | None  # None for internal draw edges
    state: Field | None
    y: int
    parents: dict  # ordered set of (previous vertex, tuple of (draw index, domain id))


def record(layer, source, words, child, valid, time=None):
    """Only live species are readable in the future. Archive other guards.

    In particular, repeating a failed two-way selector need not double the
    state count. Both restrictions still exist on separate incoming edges.
    """
    if child.y+1 != len(valid):
        raise RuntimeError('relative cursor drift')
    active = [0]*len(valid)
    for actor in child.actors:
        active[actor.b] = valid[actor.b]
    key = child, tuple(active)
    delta = () if valid is words else tuple((i, g) for i, g in enumerate(valid)
                                            if g and (i >= len(words) or words[i] != g))
    node = layer.get(key)
    if node is None:
        node = Cut(time, child if time is not None else None, child.y, {})
        layer[key] = node
    node.parents[source, delta] = None


def compact(layer):
    # Elide a silent operation only when it has a single actual predecessor.
    for key, n in layer.items():
        if len(n.parents) == 1:
            parent, delta = next(iter(n.parents))
            if not delta and parent.y == n.y:
                layer[key] = parent
    return layer


class Relative(Model):
    """Field transitions with relative draw predicates, no invented seed.

    words[0] is an unused sentinel. Non-empty support always has y+1 entries.
    The small integers in `words` intern domains (0 = unrestricted).
    """
    def __init__(self, nodes, groups, rules, **kwargs):
        super().__init__(Raw(), nodes, groups, rules, **kwargs)
        self.domains = [Raw.mask()]
        self.ids = {self.domains[0]: 0}

    def shift(self, words, d):
        if d < 0:
            raise ValueError('negative consumption')
        return words+(0,)*d

    def restrict_draw(self, words, guard, age=0):
        i = len(words)-1-age
        if not 1 <= i < len(words):
            raise ValueError('draw outside field epoch')
        before = self.domains[words[i]]
        keep = before & guard
        if not keep:
            return ()
        if before == keep:
            return words
        if keep not in self.ids:
            self.ids[keep] = len(self.domains)
            self.domains.append(keep)
        return words[:i]+(self.ids[keep],)+words[i+1:]

    def behaviours(self, actor, y, words):
        # Union only within one read, one group and one behaviour class.
        guards = defaultdict(int)
        for sp, weight in self.by_id[actor.group]['entries']:
            if weight and actor.seen in (0, sp):
                guards[self.rules.get(sp)] |= self.species[actor.group, sp]
        for rule, guard in guards.items():
            valid = self.restrict_draw(words, guard, y-actor.b)
            if valid:
                if rule is None:
                    raise Unresolved('missing_behaviour')
                yield rule, valid

    def deadlines_for(self, ticks, xyz, sights, clock):
        """Return latest candidate birth indices from right to left.

        Ignore occupancy only here. If no remaining birth can meet a demand,
        the same actor must be on the left; never fill all unseen slots.
        """
        clocks = []
        for tick in ticks:
            if tick.generate:
                clock += tick.true_ms
            clocks.append(clock)
        need = set(sights)
        due = defaultdict(list)
        ms = reach = 0
        for i in reversed(range(len(ticks))):
            t = ticks[i]
            after = reach
            if t.move:
                ms += t.effective_ms
                reach += 450*t.ticks
            if not need:
                break
            for trial in possible_births(self, t, clocks[i]):
                site = trial.site
                for sight in tuple(need):
                    if (t.pts <= sight.first and (site.group, sight.species) in self.species
                            and covers(site.pos, xyz, sight, 0 if ms <= 3000 else reach)):
                        due[i+1].append((sight, after))
                        need.remove(sight)
        due[0].extend((s, reach) for s in need)
        return due

    def join(self, parents, ticks, xyz, sightings):
        """One physical lane, one joint observation. Also used across cuts."""
        if not parents:
            return {}
        if not ticks or ticks[-1].xyz != xyz or any(a.pts >= b.pts for a, b in zip(ticks, ticks[1:])):
            raise ValueError('expected increasing updates ending at the observation pose')
        if any(n.time >= ticks[0].pts for n in parents.values()):
            raise ValueError('updates overlap previous cut')
        roots = parents
        due = self.deadlines_for(ticks, xyz, sightings, max(f.clock for f, _ in parents))
        for i in range(len(ticks)+1):
            if due.get(i) and i < len(ticks):
                # Bind at the last possible producer, or at the previous cut.
                # Final matching checks survival, exact geometry and injectivity.
                demanded, radius = zip(*due[i])
                bound = {}
                for (state, words), source in roots.items():
                    for child, valid in self.match(state, words, xyz, demanded, max(radius)):
                        record(bound, source, words, child, valid)
                        if len(bound) > self.budget:
                            raise Unresolved('relative_budget')
                roots = compact(bound)
            if not roots or i == len(ticks):
                break
            following = {}
            for (state, words), source in roots.items():
                for child, valid in self.advance(state, words, ticks[i]):
                    record(following, source, words, child, valid)
                    if len(following) > self.budget:
                        raise Unresolved('relative_budget')
            roots = compact(following)
        end = {}
        for (state, words), source in roots.items():
            for child, valid in self.match(state, words, xyz, sightings):
                scales = child.scales
                for s in sightings:
                    if not s.span:
                        continue
                    a = next(a for a in child.actors if s.track in a.tracks)
                    scales = intersect(scales, a.pos[0]-xyz[0], a.pos[2]-xyz[2], s.span)
                    if scales is None:
                        break
                if scales is None:
                    continue
                record(end, source, words, replace(child, scales=scales), valid, ticks[-1].pts)
                if len(end) > self.budget:
                    raise Unresolved('relative_budget')
        return end


def clock_cells(groups, increments):
    """Partition empty-entry c=0..999 by all potential clock comparisons.

    Supply generator increments (zero when suspended). Until the first
    success we compare c+sum to a threshold; afterwards c is forgotten.
    This is not a discretisation of the protagonist's motion or an estimate
    of wall-clock time. The schedule must be the same within each cell.
    """
    thresholds = {1000} | {1000*g['delay'] for g in groups if g['delay'] > 1}
    cuts = {0, 1000}
    elapsed = 0
    for dt in increments:
        if type(dt) is not int or not 0 <= dt <= 50:
            raise ValueError('invalid generator increment')
        elapsed += dt
        cuts.update(t-elapsed for t in thresholds if 0 < t-elapsed < 1000)
    points = sorted(cuts)
    return [(a, b-1) for a, b in zip(points, points[1:])]


def empty(clock):
    if not 0 <= clock < 1000:
        raise ValueError('expected a pre-trial entry clock')
    f = Field(clock=clock)
    return {(f, (0,)): Cut(-1, f, 0, {})}


def project(nodes, current):
    """Back-project each root's B-Z, group, species and node support by track."""
    seen = set()
    ys, bindings = defaultdict(set), defaultdict(set)
    todo = list(current)
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        seen.add(n)
        todo.extend(parent for parent, _ in n.parents)
        if n.time is None:
            continue
        ys[n.time].add(n.y)
        for a in n.state.actors:
            for track in a.tracks:
                bindings[track].add((a.b, a.group, a.seen, nodes[a.birth]['id'], a.born))
    return ys, bindings


def joint_reads(graph, count, budget=100_000):
    """Project complete (Y, B1-Z, ..., Bn-Z) tuples, including retired tracks.

    This is a diagnostic projection, never the input to the next join. A
    prefix may be shared only at the actual vertex, not at a shared Y.
    """
    prefixes = []
    for _, y, tracks, incoming in graph['vertices']:
        if not incoming:
            if y or tracks:
                raise ValueError('nonempty field origin')
            prefixes.append({(0,)*count})
            continue
        if not tracks and len(incoming) == 1:
            prefixes.append(prefixes[incoming[0][0]])
            continue
        answers = set()
        for parent, _ in incoming:
            for prefix in prefixes[parent]:
                row = list(prefix)
                for i, b in tracks:
                    if not 1 <= i <= count or not 1 <= b <= y or row[i-1] not in (0, b):
                        raise ValueError('track changed birth')
                    row[i-1] = b
                answers.add(tuple(row))
                if len(answers) > budget:
                    raise Unresolved('joint_read_budget')
        prefixes.append(answers)
    result = set()
    for _, roots in graph['roots']:
        for root in roots:
            for row in prefixes[root]:
                if 0 in row:
                    raise ValueError('missing track on a complete path')
                result.add((graph['vertices'][root][1], *row))
                if len(result) > budget:
                    raise Unresolved('joint_read_budget')
    return sorted(result)


def export(model, lanes):
    """Serialize the actual disjunction, not a product of the projected answers.

    Each incoming edge references the relative R[Z+j] it tests, even on a
    reread many cuts after a birth. Its parent's Y and its own Y give width.
    """
    ids, vertices = {}, []
    used = set()

    def number(root):
        stack = [root]
        while stack:
            n = stack[-1]
            if n in ids:
                stack.pop()
                continue
            pending = [p for p, _ in n.parents if p not in ids]
            if pending:
                stack.extend(pending)
                continue
            incoming = []
            for parent, guards in n.parents:
                if parent.y > n.y or any(not 1 <= j <= n.y for j, g in guards):
                    raise RuntimeError('invalid guard edge')
                used.update(g for j, g in guards)
                incoming.append((ids[parent], guards))
            tracks = []
            if n.state is not None:
                tracks = [(track, a.b) for a in n.state.actors for track in a.tracks]
            ids[n] = len(vertices)
            vertices.append((n.time, n.y, tracks, sorted(incoming)))
            stack.pop()
        return ids[root]

    roots = [(lane, [number(n) for n in states.values()]) for lane, states in lanes.items()]
    return dict(format='relative-field-1', roots=roots, vertices=vertices,
                domains={g: hex(model.domains[g]) for g in sorted(used)})

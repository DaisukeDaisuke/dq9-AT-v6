"""Incremental inverse field DAG with correlated pose/AT feedback.

A lane names one consistent sequence of Q12 / clock / input hypotheses. The
solver never picks a representative from surviving poses, nor feeds their
marginal votes back into the next update. Counts are AFTER the last draw.
"""
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from math import isfinite, prod

from field import Field, Sight, Tick, Unresolved
from field_slide import Edge, Slide, Support, merge
from run import union


@dataclass(frozen=True)
class Observation:
    """One image-plane association hypothesis with a relative Q12 box.

    Reuse a track only in branches asserting the same body. Unknown species
    is the complete set of possible IDs, not an empty set. For uncertain
    associations supply alternative frames to update(), including () for a
    possible background-only interpretation.
    """
    track: int
    species: tuple[int, ...]
    relative: tuple[int, int, int, int]
    span: tuple = ()

    def choices(self, pts):
        x0, x1, z0, z1 = self.relative
        if (x0 > x1 or z0 > z1 or any(type(x) is not int for x in self.relative)
                or not self.species or any(type(s) is not int or s <= 0 for s in self.species)
                or type(self.track) is not int or self.track <= 0
                or (self.span and (len(self.span) != 2 or self.span[0] > self.span[1]))):
            raise ValueError('invalid observation')
        return tuple(Sight(s, self.relative, pts, self.track, self.span)
                     for s in sorted(set(self.species)))


@dataclass(frozen=True)
class Segment:
    ticks: tuple[Tick, ...]
    xyz: tuple[int, int, int]
    marker_ok: bool = True


def interpretations(frames, pts, budget):
    """Disjunction of joint configurations, not a product across frames."""
    seen = set()
    for frame in frames:
        if len({o.track for o in frame}) != len(frame):
            raise ValueError('a track cannot occupy two positions in one frame')
        choices = [o.choices(pts) for o in frame]
        if prod(map(len, choices)) > budget:
            raise Unresolved('observation_budget')
        for option in product(*choices):
            seen.add(option)
            if len(seen) > budget:
                raise Unresolved('observation_budget')
    if not seen:
        raise ValueError('expected at least one frame hypothesis')
    return seen


def preimages(rows, depth, mask, budget):
    """Return the projection onto EVERY earlier (cut, lane, Field) on demand.

    A Support.boundary in Slide.join marks precisely one left cut. Walk the
    filtered persistent graph, NOT the previously published marginal masks.
    An edge may have the same end bit as a different edge of another width.
    """
    history = [defaultdict(int) for _ in range(depth + 1)]
    todo = []
    for lane, states in rows.items():
        for state, node in states.items():
            bits = node.bits & mask
            if bits:
                history[depth][lane, state] |= bits
                todo.append((lane, depth, node, bits))
    visited = defaultdict(int)
    while todo:
        lane, level, node, bits = todo.pop()
        key = lane, level, node
        bits &= ~visited[key]
        if not bits:
            continue
        visited[key] |= bits
        if len(visited) > budget:
            raise Unresolved('feedback_budget')
        if node.boundary is not None:
            level -= 1
            if level < 0:
                raise RuntimeError('extra left boundary')
            history[level][lane, node.boundary] |= bits
        if not node.edges and level:
            raise RuntimeError('lost a left boundary')
        uncovered = bits
        for e in node.edges:
            old = ((bits & e.mask) >> e.width) & e.parent.bits
            if old:
                uncovered &= ~(old << e.width)
                todo.append((lane, level, e.parent, old))
        if node.edges and uncovered:
            raise RuntimeError('current AT has no supported predecessor')
    return [dict(cut) for cut in history]


def by_lane(cut):
    result = defaultdict(int)
    for (lane, _), bits in cut.items():
        result[lane] |= bits
    return dict(result)


class MicroSlide:
    """Start at an empty entry. transfer() starts another empty epoch.

    origins maps lane -> (entry AT bits, true ms already accumulated). The
    caller keeps the lane's physical inputs coherent across cuts. All lanes
    use the same connected tape and field. A limit aborts the entire update;
    no partially computed survivor set is ever committed.
    """
    def __init__(self, model: Slide, origins, *, graph_budget=500_000):
        if not origins or graph_budget < 1 or model.budget < 1:
            raise ValueError('invalid domain or budget')
        if len(origins) > model.budget:
            raise Unresolved('branch_budget')
        self.model = model
        self.graph_budget = graph_budget
        self.rows = {}
        for lane, (bits, clock) in origins.items():
            if type(clock) is not int or not 0 <= clock < 1000:
                raise ValueError('empty prefix must be below the first trial threshold')
            model.tape.check(bits, 0)
            self.rows[lane] = {Field(clock=clock): Support(bits)}
        self.times = []
        self.poses = []
        self.epochs = {0: model}
        self._history = preimages(self.rows, 0, -1, graph_budget)
        self.pending_error = None

    def feedback(self, current=None):
        """Optionally condition the entire history on a subset of current bits."""
        if current is None:
            return [dict(cut) for cut in self._history]
        return preimages(self.rows, len(self.times), current, self.graph_budget)

    @property
    def bits(self):
        return union(n.bits for states in self.rows.values() for n in states.values())

    def decision(self):
        bits = self.bits
        count = bits.bit_count()
        status = ('UNRESOLVED' if self.pending_error else 'CONTRADICTION' if not bits else
                  'UNIQUE_IN_MODEL' if count == 1 else 'AMBIGUOUS')
        return dict(status=status, reason=self.pending_error, certified=False,
                    unique_in_model=status == 'UNIQUE_IN_MODEL',
                    through=self.times[-1] if self.times else None,
                    distinct_A=count if not self.pending_error else None,
                    current_AT=bits.bit_length()-1 if status == 'UNIQUE_IN_MODEL' else None,
                    lanes=len(self.rows), states=sum(map(len, self.rows.values())))

    def explain(self, a):
        """One joined Z, B values, tails and pose hypothesis supporting A=a."""
        if self.pending_error or a < 0 or not (self.bits >> a) & 1:
            raise ValueError('not a supported current AT')
        for lane, states in self.rows.items():
            for field, node in states.items():
                if (node.bits >> a) & 1:
                    cursor, level = a, len(self.times)
                    epochs = iter(reversed(self.epochs))
                    start = next(epochs)
                    births, despawns, cuts, tracks = [], [], {level: a}, {}
                    for actor in field.actors:
                        tracks[actor.born] = actor.tracks
                    while node.edges:
                        if node.boundary is not None:
                            level -= 1
                            cuts[level] = cursor
                            for actor in node.boundary.actors:
                                tracks.setdefault(actor.born, actor.tracks)
                            if level < start:
                                start = next(epochs)
                        e = next(e for e in node.edges if (e.mask >> cursor) & 1)
                        cursor -= e.width
                        for event in reversed(e.despawns):
                            despawns.append(dict(pts=event.pts, epoch=start, born=event.born,
                                                 slot=event.slot, reason=event.reason, xyz=event.pos,
                                                 held_id=self.epochs[start].nodes[event.held]['id']))
                        if e.birth is not None:
                            m = e.birth
                            b = cursor+m.b
                            births.append(dict(pts=m.born, epoch=start,
                                               node_id=self.epochs[start].nodes[m.birth]['id'],
                                               group=m.group, B=b, d=a-b,
                                               tracks=tracks.get(m.born, ())))
                        node = e.parent
                    z = cuts[max(self.epochs)]
                    return dict(lane=lane, Z=z, A=a, Y=a-z, cuts=[cuts[i] for i in range(len(cuts))],
                                births=list(reversed(births)), despawns=list(reversed(despawns)))
        raise RuntimeError('missing witness')

    def _commit(self, pts, following, xyz):
        history = preimages(following, len(self.times)+1, -1, self.graph_budget)
        self.rows, self._history = following, history
        self.times.append(pts)
        self.poses.append(xyz)
        self.pending_error = None

    def transfer(self, pts, model, entries, gaps):
        """Confirmed reset only, not a fade. entries[lane] = (entry XYZ, clock).

        gaps(lane, old_field) supplies the possible draw widths across the
        transition for that history. Unknown is NOT zero. Use absolute,
        increasing timestamps on both sides. No births during the gap.
        """
        if model.tape is not self.model.tape or not isfinite(pts) or self.times and pts <= self.times[-1]:
            raise ValueError('need same tape and increasing cut')
        if not self.rows or set(entries) != set(self.rows):
            raise ValueError('missing transfer')
        following, xyz = {}, {}
        remaining = model.budget
        try:
            for lane, parents in self.rows.items():
                xyz[lane], clock = entries[lane]
                if type(clock) is not int or not 0 <= clock < 1000:
                    raise ValueError('invalid empty prefix')
                edges = []
                for old, parent in parents.items():
                    widths = gaps(lane, old)
                    if widths is None:
                        raise Unresolved('unknown_transition')
                    boundary = merge([Edge(parent, parent.bits)], old)
                    for d in set(widths):
                        if type(d) is not int or d < 0:
                            raise ValueError('invalid transition width')
                        remaining -= 1
                        if remaining < 0:
                            raise Unresolved('branch_budget')
                        edges.append(Edge(boundary, model.shift(parent.bits, d), d))
                if edges:
                    following[lane] = {Field(clock=clock): merge(edges)}
            self._commit(pts, following, xyz)
        except Unresolved as exc:
            self.pending_error = str(exc)
            raise
        self.model = model
        self.epochs[len(self.times)] = model
        return self.decision()

    def update(self, pts, segments, frames):
        """Consume (last_pts, pts] exactly once; one or more alternative frames.

        The physical joins start with the NEW demand, even on the first cut.
        The previous supported graph is its left boundary. Empty evidence is
        [()], never a statement about empty occupancy. No synthetic tail.
        """
        if not isfinite(pts) or self.times and pts <= self.times[-1]:
            raise ValueError('non-increasing cut')
        if set(segments) != set(self.rows) or not self.rows:
            raise ValueError('supply every surviving lane exactly once')
        following = {}
        xyz = {}
        remaining = self.model.budget
        try:
            options = interpretations(frames, pts, remaining)
            for lane, parents in self.rows.items():
                part = segments[lane]
                if not part.marker_ok:
                    continue
                last = self.times[-1] if self.times else float('-inf')
                for t in part.ticks:
                    if not last < t.pts <= pts:
                        raise ValueError('reused or unordered physical update')
                    last = t.pts
                if part.ticks and part.xyz != part.ticks[-1].xyz:
                    raise ValueError('observation and trajectory disagree')
                if not part.ticks and self.poses and self.poses[-1][lane] != part.xyz:
                    raise ValueError('pose changed without an update')
                edges = defaultdict(list)
                for sights in options:
                    end, _ = self.model.join(parents, part.ticks, part.xyz, sights)
                    for state, support in end.items():
                        edges[state].append(Edge(support, support.bits))
                        remaining -= 1
                        if remaining < 0:
                            raise Unresolved('branch_budget')
                if edges:
                    following[lane] = {f: merge(es) for f, es in edges.items()}
                    xyz[lane] = part.xyz
            # Audit intact reversibility before publishing even a singleton.
            self._commit(pts, following, xyz)
        except Unresolved as exc:
            self.pending_error = str(exc)
            raise
        return self.decision()

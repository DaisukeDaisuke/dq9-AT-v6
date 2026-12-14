"""Conditional AT inference for short, stationary-enemy observation windows.

Numbers are counts AFTER a draw. Bit i denotes AT i; bit zero is never a draw.
No emulator state, sampled AT replays or forward field simulator.
"""
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, product
from math import isqrt

from player.attempt_geometry import projection
from player.node_domains import Q, distance_bounds, node_at
from rta_birth_relation import eligible_groups, raw_tape, scaled_range


def numbers(bits):
    while bits:
        bit = bits & -bits
        yield bit.bit_length() - 1
        bits ^= bit


class Tape:
    def __init__(self, seed, cap):
        if isinstance(seed, str):
            seed = int(seed, 0)
        if not 0 <= seed < 2**32 or cap < 1:
            raise ValueError('invalid seed or tape length')
        self.raw = raw_tape(seed, cap)
        self.cache = {}

    def mask(self, lo=0, hi=32768, modulus=1, residue=0):
        key = lo, hi, modulus, residue
        if key not in self.cache:
            block = bytearray((len(self.raw) + 7) // 8)
            for i, r in enumerate(self.raw):
                if i and lo <= r < hi and r % modulus == residue:
                    block[i >> 3] |= 1 << (i & 7)
            self.cache[key] = int.from_bytes(block, 'little')
        return self.cache[key]

    def check(self, bits, extra):
        if bits <= 0 or extra < 0 or bits.bit_length() + extra > len(self.raw):
            raise ValueError('empty AT set or incomplete tape')


def species_mask(tape, group, species):
    total = sum(w for _, w in group['entries'])
    start = result = 0
    for ident, weight in group['entries']:
        if ident == species and weight:
            result |= tape.mask(*scaled_range(total, start, start + weight))
        start += weight
    return result


@dataclass(frozen=True)
class Opportunity:
    # Node indices (not external IDs) in ROM order, and positive scores in rank order.
    candidates: tuple
    ranked: tuple
    tod: int
    optional: bool = True
    positions: tuple = ()
    time: float = 0.
    after: tuple = (0,)  # independent draws after this trial, before the next

    def select(self, occupied):
        for n in self.ranked:
            if n not in occupied:
                return (n,), False
        return tuple(n for n in self.candidates if n not in occupied), True


def opportunity(nodes, xyz, facing, tod, optional=True, *, time=None, home=None):
    """Use the supplied held index, or the 0x1200 rule for a point pose."""
    if home is None:
        home = node_at(nodes, xyz)
    scores = {}
    for n in [*nodes[home]['adj'], home]:
        delta = tuple(v * Q - p for v, p in zip(nodes[n]['xyz'], xyz, strict=True))
        sq = sum(v*v for v in delta)
        root = isqrt(sq << 2)
        if n == home and (root + 1) >> 1 <= 5 * Q:
            continue
        if not sq:
            # Still a member of the fallback list; party check follows selection.
            scores[n] = 0
            continue
        factor = ((1 << 56) // sq) * root
        unit = [(factor*v + (1 << 44)) >> 45 for v in delta]
        scores[n] = (sum(a*b for a, b in zip(unit, facing, strict=True)) + 2048) >> 12
    rank = sorted((n for n in scores if scores[n] > 0), key=scores.get, reverse=True)
    if time is None:
        return Opportunity(tuple(scores), tuple(rank), tod, optional)
    positions = []
    for n in scores:
        box, _ = spawn_box(nodes, xyz, n, home=home)
        if box and distance_bounds(box, xyz)[1] >= 7*Q//2:
            positions.append((n, tuple(box)))
        else:
            positions.append((n, ()))  # keep rejected nodes in the original selector
    return Opportunity(tuple(scores), tuple(rank), tod, optional, tuple(positions), time)


def spawn_box(nodes, xyz, n, *, home=None):
    target = tuple(v*Q for v in nodes[n]['xyz'])
    home = tuple(v*Q for v in nodes[node_at(nodes, xyz) if home is None else home]['xyz'])
    point = [(v, v) for v in xyz]
    return projection(point, home, target, distance_bounds(point, target))


def sightings(nodes, player, boxes):
    """Injective associations for unmoved, unprojected births. Relative Q12 XZ boxes."""
    options = []
    for species, xmin, xmax, zmin, zmax in boxes:
        options.append([(n, species) for n, node in enumerate(nodes)
                        if xmin <= node['xyz'][0]*Q - player[0] <= xmax
                        and zmin <= node['xyz'][2]*Q - player[2] <= zmax])
    for assignment in product(*options):
        if len(dict(assignment)) == len(boxes):
            yield dict(assignment)


@dataclass(frozen=True, order=True)
class Actor:
    node: int
    group: int
    age: int  # draws since species, not elapsed time
    observed: int = 0  # fixed only after a positive observation
    box: tuple = ()
    born_at: float = 0.


@dataclass(frozen=True)
class Branch:
    path: str
    actors: tuple = ()
    y: int = 0


def update(tape, nodes, groups, parent, previous, steps, seen, tail=0):
    """Return {Branch: current AT bits} for ONE correlated path and tail hypothesis.

    Steps are optional/required successful opportunities. No movement, despawn,
    failed attempts consuming draws or other intervening draws in this submodel.
    Reverse demands are occupied/empty node sets *at the current cut*.
    """
    width = sum((3 if s.candidates else 0)+max(s.after) for s in steps)
    tape.check(previous, width + tail)
    by_id = {g['id']: g for g in groups}
    old = {a.node for a in parent.actors}
    for a in parent.actors:
        if a.node in seen:
            if a.observed:
                if a.observed != seen[a.node]:
                    return {}
            else:
                previous &= species_mask(tape, by_id[a.group], seen[a.node]) << a.age
    if not previous:
        return {}
    # Upper support only; the exact width and parent mask are joined at the left edge.
    support = ((1 << (previous.bit_length() + width)) - 1) << tail
    possible = [old]
    for step in steps:
        possible.append(possible[-1].union(step.candidates))
    if not seen.keys() <= possible[-1]:
        return {}
    layer = {(frozenset(seen), frozenset(), (), tail): support}
    for i in reversed(range(len(steps))):
        step = steps[i]
        if step.after != (0,):
            # Undo later consumers first. They shift the next read position,
            # not the draws of actors already removed from the right.
            shifted = defaultdict(int)
            for (need,empty,born,d), bits in layer.items():
                for draws in step.after:
                    if draws < 0:
                        raise ValueError('negative draw count')
                    shifted[need,empty,born,d+draws] |= bits
            layer = shifted
        before = defaultdict(int)
        for (need, empty, born, d), bits in layer.items():
            if step.optional and need <= possible[i] and len(need - old) <= i:
                before[need, empty, born, d] |= bits
            if len(old) + len(born) >= 12:
                continue
            # Only infer prior occupancy for THIS selector, not every map node.
            local = set(step.candidates)
            fixed = old | (need - local)
            unknown = sorted((local & possible[i]) - old - empty)
            for size in range(min(i - len(fixed - old), len(unknown)) + 1):
                for subset in combinations(unknown, size):
                    occupied = fixed.union(subset)
                    choices, fallback = step.select(occupied)
                    for j, n in enumerate(choices):
                        if n in empty or not need <= occupied | {n} or nodes[n]['flags'] & 2:
                            continue
                        box = dict(step.positions).get(n, ())
                        if step.positions and not box:
                            continue
                        mask = bits
                        if fallback:
                            mask &= tape.mask(modulus=len(choices), residue=j) << (d+2)
                        if not mask:
                            continue
                        eligible = eligible_groups(groups, nodes[n]['attr'], step.tod)
                        for k, g in enumerate(eligible):
                            valid = mask & (tape.mask(*scaled_range(len(eligible), k, k+1)) << (d+1))
                            if n in seen:
                                valid &= species_mask(tape, g, seen[n]) << d
                            if not valid:
                                continue
                            actor = Actor(n, g['id'], d, seen.get(n, 0), box, step.time)
                            actors = tuple(sorted((*born, actor)))
                            key = (frozenset(occupied), empty | (local - occupied), actors, d+2+fallback)
                            before[key] |= valid
        layer = before
    result = defaultdict(int)
    for (need, empty, born, d), bits in layer.items():
        valid = bits & (previous << d)
        if valid and need <= old and not empty & old:
            actors = [Actor(a.node, a.group, a.age+d, seen.get(a.node, a.observed), a.box, a.born_at)
                      for a in parent.actors]
            result[Branch(parent.path, tuple(sorted(actors + list(born))), parent.y+d)] |= valid
    return dict(result)


def first_spawn(tape, entry, nodes, group, trace):
    """D04M02, empty field, single leader. Trace starts at a reset clock.

    Each row is one active update (true ms, Q12 position, Q12 heading).
    Partition entry AT bits on actual fallback choices, including rejected nodes.
    Stop at the FIRST successful birth even when it is not the target.
    """
    if group['id'] != 30 or group['tod'] != 2 or not trace:
        raise ValueError('expected D04M02 group and active updates')
    tape.check(entry, 2*len(trace) + 1)
    metal = species_mask(tape, group, 3)
    pending = {0: entry}
    clock = hits = misses = unsupported = 0
    births = []
    for dt, xyz, facing in trace:
        if not 0 < dt <= 50:
            raise ValueError('invalid true delta')
        clock += dt
        if clock < 1000:
            continue
        choices, fallback = opportunity(nodes, xyz, facing, 1).select(set())
        if not choices:
            continue
        following = defaultdict(int)
        for d, bits in pending.items():
            pos = d + fallback
            for j, n in enumerate(choices):
                selected = bits
                if fallback:
                    selected &= tape.mask(modulus=len(choices), residue=j) >> pos
                if not selected:
                    continue
                box, failure = spawn_box(nodes, xyz, n)
                if box is None or nodes[n]['flags'] & 2 or distance_bounds(box, xyz)[1] < 7*Q//2:
                    following[pos] |= selected
                elif failure or distance_bounds(box, xyz)[0] < 7*Q//2:
                    unsupported |= selected  # ambiguous projection / distance guard
                elif clock < 1000*group['delay']:
                    following[pos+1] |= selected
                else:
                    target = selected & (metal >> (pos+2))
                    misses |= selected ^ target
                    if target:
                        hits |= target
                        births.append(dict(ms=clock, node=nodes[n]['id'],
                                           species_offset=pos+2, entries=list(numbers(target))))
        pending = following
        if not pending:
            break
    return dict(common=hits == entry, hits=hits.bit_count(), misses=misses.bit_count(),
                unsupported=unsupported.bit_count(), pending=sum(b.bit_count() for b in pending.values()),
                worst_ms=max((b['ms'] for b in births), default=None) if hits == entry else None,
                births=births)

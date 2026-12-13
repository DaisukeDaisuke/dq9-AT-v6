"""Conditional heading and Q12 interval guards for JPN func_020733d8.

No game clock, seed, actor IDs or guest poses. These are outer predicates:
individual extrema need not have a simultaneous point witness inside a cell.
"""
import math

from player.node_domains import Q, distance_bounds


def product(a, b):
    p = (a[0]*b[0], a[0]*b[1], a[1]*b[0], a[1]*b[1])
    return min(p), max(p)


def mul(a, b):
    return (a*b + 2048) >> 12


def div(a, b):
    return (((a << 32) // b) + 0x80000) >> 20


def normalized(vector):
    """Component bounds for rom_geometry::normalize, including integer rounding."""
    lo = sum(max(a, -b, 0)**2 for a, b in vector)
    hi = sum(max(abs(a), abs(b))**2 for a, b in vector)
    if not lo:
        return [(-Q, Q) if a or b else (0, 0) for a, b in vector]
    # floor(2^56/s)*floor(2*sqrt(s)). Bound each factor independently,
    # then tighten using 2^57/sqrt(s) and the two truncation errors.
    k = 1 << 56
    root = math.isqrt(hi) + 1
    lower = max((k//hi)*math.isqrt(lo << 2), 2*k//root - k//lo - 2*root - 1)
    upper = min((k//lo)*math.isqrt(hi << 2), 2*k//math.isqrt(lo))
    return [tuple((v + (1 << 44)) >> 45 for v in product(d, (lower, upper)))
            for d in vector]


def heading_sectors(before, after, slack):
    """Enclose travel bearings of endpoint boxes, widened by slack degrees.

    A possible stop carries no facing evidence. Do not choose a center yaw.
    """
    x, z = [(after[k][0]-before[k][1], after[k][1]-before[k][0]) for k in (0, 2)]
    if (x[0] <= 0 <= x[1] and z[0] <= 0 <= z[1]) or slack == 180:
        lo, hi = 0, 4095
    else:
        mid = math.atan2(sum(x), sum(z))
        angles = [mid + math.remainder(math.atan2(a, b)-mid, math.tau) for a in x for b in z]
        pad = math.radians(slack)
        lo = math.floor((min(angles)-pad)*4096/math.tau)
        hi = min(lo+4095, math.ceil((max(angles)+pad)*4096/math.tau))
    # Keep facing correlated across candidates. A single [-Q,Q]^2 would
    # invent a zero vector and admit fallback even when surrounded. Split
    # on fixed LUT boundaries; sin and cos are monotone in each sector.
    sectors = []
    while lo <= hi:
        end = min(hi, lo | 127)
        sectors.append(tuple(tuple(sorted(round(Q*fn(k*math.tau/4096)) for k in (lo, end)))
                             for fn in (math.sin, math.cos)))
        lo = end + 1
    return sectors


def headings(layers, span, slack):
    if span < 1 or not 0 <= slack <= 180:
        raise ValueError('invalid heading span or slack')
    hulls = []
    for layer in layers:
        boxes = [c['box'] for c in layer if c['supported']]
        hulls.append([(min(b[k][0] for b in boxes), max(b[k][1] for b in boxes))
                      for k in range(3)])
    return [heading_sectors(hulls[max(0, i-span)], hulls[min(len(layers)-1, i+span)], slack)
            for i in range(len(layers))]


def scores(u, facing):
    x, z = product(facing[0], u[0]), product(facing[1], u[2])
    return tuple((a+b+2048) >> 12 for a, b in zip(x, z))


def projection(p, home, target, distance):
    """Interval extension of rom_geometry.hpp:distance_to_segment/birth_position.

    Return possible points (including the uncorrected node when applicable)
    and whether a projection failure can occur. No party test on the raw
    node if only the projected branch can be taken.
    """
    direct = [(v, v) for v in target]
    if home == target or distance[1] <= 0xa000:
        return direct, False
    raw = distance[0] <= 0xa000
    length = distance_bounds(direct, home)[0]
    direction = [mul(b-a, div(Q, length)) for a, b in zip(target, home)]
    d = max(distance[0], 0xa001), distance[1]
    inv = div(Q, d[1]), div(Q, d[0])
    to = [tuple((v+2048) >> 12 for v in product((a-t, b-t), inv))
          for (a, b), t in zip(p, target)]
    parts = [product((v, v), b) for v, b in zip(direction, to)]
    cos = [(sum(v[i] for v in parts)+2048) >> 12 for i in range(2)]
    along = [mul(r, max(0, c)) for r, c in zip(d, cos)]
    near = []
    for t, h, v in zip(target, home, direction):
        values = [t + mul(v, min(length, x)) for x in along] if along[0] <= length else []
        if along[1] > length:
            values.append(h)
        near.append((min(values), max(values)))
    delta = [(a-y, b-x) for (a, b), (x, y) in zip(p, near)]
    low, high = distance_bounds(delta, (0, 0, 0))
    failed = high >= 0xa000
    if low >= 0xa000:
        return direct if raw else None, True
    def radius(r):
        v = max(0, Q-div(mul(r, r), 0x64000))
        return mul((math.isqrt(v << 32)+512) >> 10, 0xa000)
    small, large = radius(min(0x9fff, high)), radius(low)
    if large <= 0x5000 or high == 0:
        return direct, failed
    raw |= low == 0 or small <= 0x5000
    a, b = distance_bounds(near, target)
    step = min(a, max(0x5001, small)), min(b, large)
    unit = normalized([(t-y, t-x) for (x, y), t in zip(near, target)])
    result = []
    for (x, y), u, t in zip(near, unit, target):
        a, b = product(u, step)
        low, high = x+((a+2048) >> 12), y+((b+2048) >> 12)
        # The step never exceeds rounded |target-near| or 10Q. Bounding
        # near and unit independently otherwise permits large overshoots.
        # Normalization truncates the scale downward, then rounds components
        # (<=5 raw at 10Q); length and final multiplication add <=1 raw.
        low = max(low, min(x, t)-6)
        high = min(high, max(y, t)+6)
        result.append((min(low, t), max(high, t)) if raw else (low, high))
    return result, failed


def minimal_masks(masks):
    """A smaller required set of unavailable nodes subsumes a larger one."""
    result = []
    for mask in sorted(masks):
        if not any(m & mask == m for m in result):
            result.append(mask)
    return tuple(result)


def geometry(nodes, cell, sectors, anchors):
    """Keep ROM order, including nodes that can only cause failures.

    Store dominance bits, not score magnitudes: later occupancy may remove
    *any* winner. A positive tie is won by the earlier ROM neighbor.
    """
    h, p = cell['node'], cell['box']
    home = tuple(v*Q for v in nodes[h]['xyz'])
    candidates = list(nodes[h]['adj'])
    optional = False
    if candidates and h not in candidates and True in cell['self_candidate']:
        candidates.append(h)
        optional = False in cell['self_candidate']
    areas, units, tests = {}, [], []
    for n in candidates:
        q = tuple(v*Q for v in nodes[n]['xyz'])
        units.append(normalized([(v-b, v-a) for (a, b), v in zip(p, q)]))
        area, failed = projection(p, home, q, distance_bounds(p, q))
        reasons, crowd = [], 0
        if failed:
            reasons.append('projection')
        if area is not None:
            delta = [(x-b, y-a) for (x, y), (a, b) in zip(area, p)]
            lo, hi = distance_bounds(delta, (0, 0, 0))
            if lo < 0x3800:
                reasons.append('leader_distance')
            if nodes[n]['flags'] & 2:
                reasons.append('flags')
            elif hi >= 0x3800:
                xz = tuple((a/Q, b/Q) for a, b in area[::2])
                areas[n] = xz
                # Conditional crowd hypothesis: another held actor can still
                # be at its anchor. Height overlap is unresolved.
                for t, box in enumerate(anchors or ()):
                    if all(max(a-3, x) <= min(b+3, y) for (a, b), (x, y) in zip(xz, box)):
                        crowd |= 1 << t
        tests.append((tuple(reasons), crowd, n in areas))
    blockers = [set() for n in candidates]
    fallback = set()
    for facing in sectors:
        bounds = [scores(u, facing) for u in units]
        fallback.add(sum(1 << i for i, (low, _) in enumerate(bounds) if low > 0))
        for i, (_, high) in enumerate(bounds):
            if high > 0:
                blockers[i].add(sum(1 << j for j, (other, _) in enumerate(bounds)
                                    if other > high or (other == high and j < i)))
    result = tuple((n, minimal_masks(blockers[i]), *tests[i]) for i, n in enumerate(candidates))
    return (optional, result, minimal_masks(fallback)), areas


def selectors(signature, occupied):
    """Yield (candidate list, positive winner or None for rand()%count)."""
    optional, records, fallback = signature
    for variant in (records[:-1], records) if optional else (records,):
        available = tuple(r for r in variant if r[0] not in occupied)
        if not available:
            continue
        mask = sum(1 << j for j, r in enumerate(variant) if r[0] not in occupied)
        for r in available:
            if any(not (m & mask) for m in r[1]):
                yield available, r[0]
        if any(not (m & mask) for m in fallback):
            yield available, None

"""Retrospective F06 experiment on the *existing* hybrid passage DAG.

Run like auto_passage. Published answers are not changed. All projections
below label hypotheses with the AT at the end of the passage, not at the
queried image. Stop at the first west cut; never cross a transfer.
"""
from collections import defaultdict
from time import perf_counter

import cv2 as cv

from field import Unresolved
from foot_domain import intersect
from run import union
from shrine import numbers
from . import auto_passage
from .edge_axes import RADIUS
from .micro import observations
from .seeded_passage import bits_of


def sweep(rows, depth, visit, *, current=-1, camera=False, budget=500_000, frontier=32_768):
    """Fold incoming supports one observation interval at a time.

    The callback sees a physical state at a cut and the *terminal* bits that
    reach it. Return None to reject that suffix, otherwise the common camera
    domain (empty tuple if unused). Only collect results at/behind the last
    predicate. Never intersect independently projected AT sets to join facts.
    """
    begin = perf_counter()
    jobs = defaultdict(int)
    for lane, states in rows.items():
        for state, node in states.items():
            bits = node.bits & current
            if bits:
                domain = visit(depth, lane, state, bits, state.scales if camera else ())
                if domain is not None:
                    jobs[lane, node, 0, domain] |= bits
    stats = dict(keys=0, scalar_keys=0, batches=0, peak_keys=0, max_tail=0)
    # A boundary labels the left state, so consume it when arriving, not
    # again when starting the preceding interval. Stop before the first join.
    for level in range(depth-1, 0, -1):
        seen = defaultdict(int)
        prior = defaultdict(int)
        while jobs:
            if len(jobs)+len(seen)+len(prior) > frontier or stats['batches'] >= budget:
                raise Unresolved('requery_budget')
            key, local = jobs.popitem()
            lane, node, age, domain = key
            fresh = local & ~seen[key]
            if not fresh:
                continue
            seen[key] |= fresh
            stats['scalar_keys'] += fresh.bit_count()
            stats['batches'] += 1
            stats['max_tail'] = max(stats['max_tail'], age)
            left = node.boundary
            if left is not None:
                domain = visit(level, lane, left, fresh << age, domain)
                if domain is None:
                    continue
            target = prior if left is not None else jobs
            missing = fresh
            for e in node.edges:
                parent = ((fresh & e.mask) >> e.width) & e.parent.bits
                if parent:
                    missing &= ~(parent << e.width)
                    target[lane, e.parent, age+e.width, domain] |= parent
            if missing:
                raise AssertionError('missing supported cut')
        stats['keys'] += len(seen)
        stats['peak_keys'] = max(stats['peak_keys'], len(seen)+len(prior))
        jobs = prior
    result = union(bits << age for (_, _, age, _), bits in jobs.items())
    stats['seconds'] = round(perf_counter()-begin, 6)
    return result, stats


def occupancy(patterns, current):
    """A missing node on ONE path is not proof of vacancy for that AT."""
    if union(patterns.values()) != current:
        raise AssertionError('incomplete preimage')
    for node in sorted(set().union(*patterns)):
        yes = union(bits for held, bits in patterns.items() if node in held)
        no = union(bits for held, bits in patterns.items() if node not in held)
        yield node, yes, no


def ledger(report, spots, margin):
    """Same fragment numbering as pin_passage. Store only withheld axes."""
    names = {}
    records = defaultdict(list)
    modes = {(q['f'], s['track']): s['mode'] for q in report['queries'] for s in q['questions']}
    tracks = defaultdict(dict)
    for level, cut in enumerate(report['cuts'], 1):
        f = cut['f']
        points = spots.get(f, [])
        obs = observations(dict(f=f, spots=points), names, margin, 'all')
        for o, s in zip(obs, points, strict=True):
            mode = modes.get((f, o.track), 'full')
            tracks[o.track][f] = (s, mode)
            for axis in ('x', 'z'):
                if mode not in (axis, 'full'):
                    records[level].append((o, axis))
    return records, tracks


def offset(field, track, pose):
    actor, = (a for a in field.actors if track in a.tracks)
    return actor.pos[0]-pose[0], actor.pos[2]-pose[1]


def tighten(field, pose, domain, obs, axis):
    x, z = offset(field, obs.track, pose)
    x0, x1, z0, z1 = obs.relative
    if axis == 'z':
        return domain if z0 <= z <= z1 else None
    return intersect(domain, x, z, obs.span) if x0 <= x <= x1 else None


def verify(frames, track, f, axis):
    """Re-read a withheld position from a later clear view of the same part.

    Fixed old patch, no updating the template with predictions. Require a
    continuous accepted track and a unique match inside the later vote box.
    A different part, a gap or no evidence is NOT evidence of absence.
    """
    old, _ = track[f]
    x, y, r = old['x'], old['y'], RADIUS
    if min(x, y, 255-x, 191-y) < r:
        return None
    patch = frames[f, y-r:y+r+1, x-r:x+r+1]
    if cv.meanStdDev(patch)[1].max() < 8:
        return None
    for later in range(f+3, f+13, 3):
        if later not in track:
            break
        s, mode = track[later]
        if mode not in ('full', axis):
            continue
        u, v = s['x'], s['y']
        left, top = max(0, u-3*r), max(0, v-3*r)
        roi = frames[later, top:v+3*r+1, left:u+3*r+1]
        scores = cv.matchTemplate(roi, patch, cv.TM_CCOEFF_NORMED)
        _, best, _, (i, j) = cv.minMaxLoc(scores)
        scores[max(0,j-4):j+5, max(0,i-4):i+5] = -1
        if best >= .8 and best-float(scores.max()) >= .1 and max(abs(left+i+r-u), abs(top+j+r-v)) <= r:
            return dict(later=later, score=round(best, 4))
    return None


def review(model, rows, report, spots, axes, margin):
    start = perf_counter()
    cuts, paths = report['cuts'], report['paths']
    current = bits_of(rows)
    size = current.bit_count()
    records, tracks = ledger(report, spots, margin)
    patterns = defaultdict(lambda: defaultdict(int))
    unlinked = defaultdict(set)
    possible = defaultdict(int)

    def pose(level, lane):
        path = paths[lane]
        return path['poses'][cuts[level-1]['f']-path['start']]

    def collect(level, lane, state, bits, domain):
        held = frozenset(model.nodes[a.held]['id'] for a in state.actors)
        patterns[level][held] |= bits
        unlinked[level].update(model.nodes[a.held]['id'] for a in state.actors if not a.tracks)
        for o, axis in records.get(level, ()):
            if tighten(state, pose(level, lane), domain, o, axis) is not None:
                possible[level, o.track, axis] |= bits
        return domain

    # Carry the complete final projection domain, including observations
    # *later* than the queried image. Keep different domains separate.
    back, stats = sweep(rows, len(cuts), collect, camera=True)
    if back != current:
        raise AssertionError('lost a terminal candidate')
    questions = []
    for level, table in patterns.items():
        for node, yes, no in occupancy(table, current):
            forced = size-no.bit_count()
            vacant = size-yes.bit_count()
            if forced and vacant:
                questions.append(dict(f=cuts[level-1]['f'], node=node, occupied=forced,
                                      vacant=vacant, either=size-forced-vacant,
                                      worst_gain=min(forced, vacant), unlinked=node in unlinked[level]))
    questions.sort(key=lambda q: (-q['worst_gain'], q['f'], q['node']))
    selected = defaultdict(list)
    probes = []
    single = current
    for level, points in records.items():
        f = cuts[level-1]['f']
        for o, axis in points:
            bits = possible[level, o.track, axis]
            check = verify(axes.frames, tracks[o.track], f, axis)
            probes.append(dict(f=f, track=o.track, axis=axis, if_measured=bits.bit_count(), image=check))
            if check:
                selected[level].append((o, axis))
                single &= bits

    def joint(level, lane, state, bits, domain):
        for o, axis in selected.get(level, ()):
            domain = tighten(state, pose(level, lane), domain, o, axis)
            if domain is None:
                break
        return domain

    result, extra = sweep(rows, len(cuts), joint, camera=True) if selected else (current, None)
    if result & ~single:
        raise AssertionError('joint answer exceeds marginal bounds')
    return dict(status='SUPPORTED' if result else 'CONTRADICTION', scan=stats, joint=extra,
                seconds=round(perf_counter()-start, 6), count=result.bit_count(),
                marginal_upper=single.bit_count(), removed=list(numbers(current & ~result)),
                probes=probes, split_count=len(questions), best=questions[:5],
                patterns=max(map(len, patterns.values())))


if __name__ == '__main__':
    auto_passage.main(review=review)

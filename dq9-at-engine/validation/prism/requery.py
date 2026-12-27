"""Retrospective F06 experiment on the *existing* hybrid passage DAG.

auto_passage publishes refine()'s joint answer. Running this module directly
retains the old diagnostic: first-pass answers plus a later-image-only review.
All projections label hypotheses with the AT at the end of the passage, not
at the queried image. Stop at the first west cut; never cross a transfer.
"""
from collections import defaultdict
from dataclasses import replace
from time import perf_counter

import cv2 as cv

from field import Unresolved
from field_slide import _postorder, merge
from foot_domain import intersect
from run import union
from shrine import numbers
from .occupancy_edge import anchors, targets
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


def match_patch(frame, patch, x, y):
    """A unique match in the neighbourhood of the recorded colour peak."""
    r = RADIUS
    left, top = max(0, x-3*r), max(0, y-3*r)
    roi = frame[top:y+3*r+1, left:x+3*r+1]
    scores = cv.matchTemplate(roi, patch, cv.TM_CCOEFF_NORMED)
    _, best, _, (i, j) = cv.minMaxLoc(scores)
    scores[max(0,j-4):j+5, max(0,i-4):i+5] = -1
    if best >= .8 and best-float(scores.max()) >= .1 and max(abs(left+i+r-x), abs(top+j+r-y)) <= r:
        return best, left+i+r, top+j+r
    return None


def verify(frames, track, f, axis, *, outgoing=False):
    """Re-read a withheld position from a clear view of the same part.

    Fixed old patch, no updating the template with predictions. Require a
    continuous accepted track and a unique match inside the reference vote box.
    A different part, a gap or no evidence is NOT evidence of absence.
    """
    old, _ = track[f]
    x, y, r = old['x'], old['y'], RADIUS
    if min(x, y, 255-x, 191-y) < r:
        return None
    patch = frames[f, y-r:y+r+1, x-r:x+r+1]
    if cv.meanStdDev(patch)[1].max() < 8:
        return None
    refs = anchors(track, f, axis) if outgoing else range(f+3, f+13, 3)
    for ref in refs:
        if ref not in track:
            break
        s, mode = track[ref]
        if mode not in ('full', axis):
            continue
        matched = match_patch(frames[ref], patch, s['x'], s['y'])
        if matched is None:
            continue
        score, u, v = matched
        if not outgoing:
            return dict(later=ref, score=round(score, 4))
        # On exit the vote may jump between limbs. Require a round trip
        # back to the original patch, not merely another part of the actor.
        part = frames[ref, v-r:v+r+1, u-r:u+r+1]
        back = match_patch(frames[f], part, x, y)
        if back is not None and max(abs(back[1]-x), abs(back[2]-y)) <= 2:
            return dict(earlier=ref, score=round(score, 4), reverse=round(back[0], 4))
    return None


def retained(rows, depth, visit, budget=500_000):
    """Materialize the joint sweep's surviving edges before leaving F06.

    Terminal bits alone would let an incompatible lane with the same AT
    influence the exit. No later F06 camera observations are made here.
    """
    kept = {}
    memo = {}

    def parents(key):
        node, level, lane, domain = key
        if level == 1:
            return
        if node.boundary is not None:
            level -= 1
            domain = visit(level, lane, node.boundary, node.bits, domain)
            if domain is None:
                return
        for e in node.edges:
            yield e.parent, level, lane, domain

    for lane, states in rows.items():
        for state, root in states.items():
            domain = visit(depth, lane, state, root.bits, state.scales)
            if domain is None:
                continue
            start = root, depth, lane, domain
            for key in _postorder(start, memo, parents):
                if len(memo) >= budget:
                    raise Unresolved('retained_graph_budget')
                node, level, _, _ = key
                if level == 1:
                    memo[key] = node
                    continue
                edges = []
                for edge, child in zip(node.edges, parents(key)):
                    parent = memo[child]
                    mask = edge.mask & (parent.bits << edge.width)
                    if mask:
                        edges.append(edge if parent is edge.parent and mask == edge.mask else
                                     replace(edge, parent=parent, mask=mask))
                memo[key] = node if tuple(edges) == node.edges else merge(edges, node.boundary)
            if memo[start].bits:
                kept.setdefault(lane, {})[state] = memo[start]
    return kept


def refine(model, rows, report, spots, axes, margin, *, targeted=True, keep_paths=False):
    """Return terminal AT bits after joint verification and an audit trail."""
    start = perf_counter()
    cuts, paths = report['cuts'], report['paths']
    current = bits_of(rows)
    size = current.bit_count()
    records, tracks = ledger(report, spots, margin)
    patterns = defaultdict(lambda: defaultdict(int))
    unlinked = defaultdict(set)
    possible = defaultdict(int)
    rejected = defaultdict(int)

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
            elif targeted:
                rejected[level, o.track, axis] |= bits
        return domain

    # Carry the complete final projection domain, including observations
    # *later* than the queried image. Keep different domains separate.
    back, stats = sweep(rows, len(cuts), collect, camera=True)
    if back != current:
        raise AssertionError('lost a terminal candidate')
    splits = []
    for level, table in patterns.items():
        for node, yes, no in occupancy(table, current):
            forced = size-no.bit_count()
            vacant = size-yes.bit_count()
            if forced and vacant:
                q = dict(f=cuts[level-1]['f'], node=node, occupied=forced,
                         vacant=vacant, either=size-forced-vacant,
                         worst_gain=min(forced, vacant), unlinked=node in unlinked[level])
                splits.append((q, yes & ~no, no & ~yes))
    splits.sort(key=lambda item: (-item[0]['worst_gain'], item[0]['f'], item[0]['node']))
    schedule = targets(splits, possible, rejected, tracks, cuts) if targeted else {}
    selected = defaultdict(list)
    probes = []
    single = current
    for level, points in records.items():
        f = cuts[level-1]['f']
        for o, axis in points:
            key = level, o.track, axis
            bits = possible[key]
            check = verify(axes.frames, tracks[o.track], f, axis)
            probe = dict(f=f, track=o.track, axis=axis, if_measured=bits.bit_count())
            if key in schedule:
                probe['target'] = schedule[key]
                if not check:
                    check = verify(axes.frames, tracks[o.track], f, axis, outgoing=True)
            probes.append(dict(probe, image=check))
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
    if targeted:
        # Report remaining ATs in the original groups. This is not a new
        # classification of the surviving histories of ambiguous ATs.
        chosen = {(q['f'], q['node']) for q in schedule.values()}
        groups = {}
        for i, (q, held, free) in enumerate(splits):
            key = q['f'], q['node']
            if i < 5 or key in chosen:
                q['remaining_by_original_group'] = dict(occupied=(result & held).bit_count(),
                                                       vacant=(result & free).bit_count(),
                                                       either=(result & ~(held | free)).bit_count())
                groups[key] = q
        for target in schedule.values():
            target.update(groups[target['f'], target['node']])
    audit = dict(status='SUPPORTED' if result else 'CONTRADICTION', scan=stats, joint=extra,
                 seconds=round(perf_counter()-start, 6), count=result.bit_count(),
                 marginal_upper=single.bit_count(), removed=list(numbers(current & ~result)),
                 probes=probes, split_count=len(splits), best=[q for q, _, _ in splits[:5]],
                 patterns=max(map(len, patterns.values())))
    if keep_paths:
        paths = retained(rows, len(cuts), joint) if selected else rows
        if bits_of(paths) != result:
            raise AssertionError('requery graph disagrees with sweep')
        return result, audit, paths
    return result, audit


def review(model, rows, report, spots, axes, margin):
    return refine(model, rows, report, spots, axes, margin, targeted=False)[1]


if __name__ == '__main__':
    from . import auto_passage
    auto_passage.main(review=review)

"""Offline hall comparison: bind feet first, then label the original birth.

Only the DAG has node indices. Image fragments carry a time, a screen foot
and an optional label. Never turn the DAG's own species predictions into hits.
"""
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from math import ceil, cos, dist, hypot, pi, sin

from field import Sight, Unresolved
from field_slide import read_offsets
from live import relative_box
from shrine import numbers
from .seeded_passage import bits_of, summary, update


@dataclass(frozen=True)
class Foot:
    track: int
    xy: tuple
    label: int = 0  # emitted once, at the confirmation frame
    xywh: tuple = ()  # image-only support for the birth pulse query

    def box(self):
        return relative_box(dict(foot=self.xy, species=None))[1:]

    def sight(self, f):
        x0, x1, z0, z1 = self.box()
        r = ceil(hypot(max(abs(x0), abs(x1)), max(abs(z0), abs(z1))))
        return Sight(0, (-r, r, -r, r), f, self.track)


def fragments(samples):
    """Backfill confirmed short tracks, including earlier ambiguous labels.

    Require a unique continuation in both directions. A gap or crossing
    starts a fresh fragment, not a new birth. Later fragments may still
    bind the same actor. Only simultaneous objects must be distinct.
    """
    paths = []
    active = {}
    for f, hits in sorted(samples.items()):
        active = {i: last for i, last in active.items() if f-last <= 7}
        links = defaultdict(list)
        users = defaultdict(int)
        for j, hit in enumerate(hits):
            for i, last in active.items():
                if dist(hit['foot'], paths[i][-1][1]) <= 9 + 230*(f-last)/30:
                    links[j].append(i)
                    users[i] += 1
        for j, hit in enumerate(hits):
            opts = links[j]
            if len(opts) == 1 and users[opts[0]] == 1:
                i = opts[0]
            else:
                i = len(paths)
                paths.append([])
            paths[i].append((f, tuple(hit['foot']), hit['species'], tuple(hit.get('xywh', ()))))
            active[i] = f
    events = defaultdict(list)
    for track, path in enumerate(paths, 1):
        if len(path) < 3:
            continue
        # A repeated position is useful even if the templates never agree.
        # A disputed identification must not erase the geometry or pick a winner.
        known = [(f, sp) for f, _, sp, _ in path if sp is not None]
        confirmed, label = None, 0
        if len(known) >= 3 and len({sp for _, sp in known}) == 1:
            confirmed, label = known[2]
        for f, xy, _, box in path:
            events[f].append(Foot(track, xy, label if f == confirmed else 0, box))
    return dict(sorted(events.items()))


# Rounding to the nearest degree displaces each component by at most radius*pi/360.
# Expand by that much rather than rejecting a continuous yaw between bins.
_YAW = tuple((cos(i*pi/180), sin(i*pi/180)) for i in range(360))


@lru_cache(maxsize=8192)
def angles(x, z, box):
    x0, x1, z0, z1 = box
    slack = ceil(hypot(x, z)*pi/360)
    return sum(1 << i for i, (c, s) in enumerate(_YAW)
               if x0-slack <= c*x-s*z <= x1+slack and z0-slack <= s*x+c*z <= z1+slack)


def fits(state, xyz, feet):
    """Exact radial bounds; one camera for simultaneous feet, free to turn later."""
    yaw = -1
    for foot in feet:
        a = next(a for a in state.actors if foot.track in a.tracks)
        x, z = a.pos[0]-xyz[0], a.pos[2]-xyz[2]
        box = foot.box()
        x0, x1, z0, z1 = box
        near = max(0, x0, -x1)**2 + max(0, z0, -z1)**2
        far = max(x0*x0, x1*x1) + max(z0*z0, z1*z1)
        if not near <= x*x+z*z <= far:
            return False
        if len(feet) > 1:
            yaw &= angles(x, z, box)
            if not yaw:
                return False
    return True


def predictions(model, rows, track):
    """Marginal AT counts per possible image label, before reading that label."""
    masks = defaultdict(int)
    memo = {}
    for states in rows.values():
        for state, node in states.items():
            actor = next(a for a in state.actors if track in a.tracks)
            if actor.seen:
                masks[actor.seen] |= node.bits
                continue
            for (d,), bits in read_offsets(node, (actor.born,), memo=memo).items():
                for sp, weight in model.by_id[actor.group]['entries']:
                    if weight:
                        masks[sp] |= bits & (model.species[actor.group, sp] << d)
    return {sp: bits.bit_count() for sp, bits in sorted(masks.items()) if bits}


def node_support(model, rows):
    # Include previously observed actors still alive offscreen. These are
    # diagnostics, never independent projections to rejoin onto the field.
    masks = defaultdict(lambda: defaultdict(int))
    for states in rows.values():
        for state, node in states.items():
            for actor in state.actors:
                for track in actor.tracks:
                    key = model.nodes[actor.birth]['id'], model.nodes[actor.held]['id']
                    masks[track][key] |= node.bits
    return {track: [dict(birth_id=b, held_id=h, count=m.bit_count()) for (b, h), m in sorted(pairs.items())]
            for track, pairs in masks.items()}


def restrict_births(rows, windows):
    """Filter whole states, not marginal ATs. A track's birth survives a node change."""
    kept = {}
    prior, matched = defaultdict(set), defaultdict(set)
    for lane, states in rows.items():
        for state, support in states.items():
            births = {track: a.born for a in state.actors for track in a.tracks if track in windows}
            for track, t in births.items():
                prior[track].add(t)
            if all(track in births and lo <= births[track] <= hi
                   for track, (lo, hi) in windows.items()):
                kept.setdefault(lane, {})[state] = support
                for track, t in births.items():
                    matched[track].add(t)
    # Marginal lists for inspection only, never rejoined as a Cartesian product.
    check = dict(windows=windows, before=bits_of(rows).bit_count(), after=bits_of(kept).bit_count(),
                 possible={i: sorted(prior[i]) for i in windows},
                 matched={i: sorted(matched[i]) for i in windows})
    return kept, check


def solve(model, initial, lanes, samples, checkpoints, start, project, *, windows=None, withhold=None):
    """Same entrance and trajectory proposals as the first-per-species control.

    Times are absolute within the clip. All cuts are retrospective: a fragment
    may have needed later frames for confirmation. Restrict the input to the
    control endpoint before constructing fragments.
    """
    end = max(checkpoints)
    events = fragments({f: hits for f, hits in samples.items() if f <= end})
    if not events:
        raise Unresolved('no_confirmed_hall_fragment')
    if withhold is not None:
        # Mask only the label after linking. Keep all feet and track IDs.
        events = {f: [replace(p, label=0) if p.track == withhold else p for p in feet]
                  for f, feet in events.items()}
    report = dict(offline=True, images_through=end, samples=sum(map(len, events.values())), fragments={}, cuts=[])
    for f, feet in events.items():
        for foot in feet:
            segment = report['fragments'].setdefault(foot.track, dict(first=f, confirmed=None))
            segment['last'] = f
            if foot.label:
                segment['confirmed'] = f
    rows, last = initial, -1
    identified = set()
    for f in sorted(set(events) | set(checkpoints)):
        feet = events.get(f, [])
        sights = tuple(foot.sight(f) for foot in feet)
        labels = tuple(replace(s, species=foot.label) for s, foot in zip(sights, feet) if foot.label)
        following = {}
        for lane, parents in rows.items():
            ticks = [t for k, t in lanes[lane].items() if last < k <= f]
            if not ticks:
                raise Unresolved('hall_sighting_outside_motion')
            states = update(model, parents, ticks, (sights,))
            states = {s: n for s, n in states.items() if fits(s, ticks[-1].xyz, feet)}
            if states:
                following[lane] = states
        if windows and following:
            due = {p.track: windows[p.track] for p in feet if p.track in windows
                   and report['fragments'][p.track]['first'] == f}
            if due:
                following, check = restrict_births(following, due)
                report.setdefault('birth_checks', []).append(dict(f=f, **check))
                if not following:
                    report.update(status='CONTRADICTION', failed_at=f, failed_stage='birth_window')
                    return report
        before = bits_of(following)
        evidence = [dict(track=s.track, observed=s.species, predicted=predictions(model, following, s.track))
                    for s in labels]
        identified.update(s.track for s in labels)
        if labels and following:
            # A zero-duration join pins the original B on the already bound
            # actor. No new generation, motion or extra draw at recognition.
            bound = {}
            for lane, states in following.items():
                kept, _ = model.join(states, [], lanes[lane][f].xyz, labels)
                if kept:
                    bound[lane] = kept
            following = bound
        current = bits_of(following)
        unknown = {p.track: predictions(model, following, p.track) for p in feet if p.track not in identified}
        report['cuts'].append(dict(
            f=f, through=round(start+f/30, 3), tracks=[p.track for p in feet],
            before_label=before.bit_count(), labels=evidence,
            unlabelled=unknown, nodes=node_support(model, following),
            **summary(current), retrospective=project(following)))
        if not current:
            report.update(status='CONTRADICTION', failed_at=f, failed_stage='label' if before else 'position')
            return report
        rows, last = following, f
    report.update(status='SUPPORTED', through=report['cuts'][-1]['through'],
                  count=current.bit_count(), current=list(numbers(current)))
    return report

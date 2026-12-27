"""Conditional F05/F06 edge queries. No predicted actor is itself a sighting.

A forecast asks what a coarse location would distinguish BEFORE using the
current species. Bind images on the same incoming edges, without replaying
physics or inventing a second observation boundary.
"""
from collections import defaultdict
from dataclasses import replace

from field import Unresolved
from field_slide import Edge, merge, read_offsets
from inverse_field import covers
from run import union
from .micro import FREE
from .seeded_passage import bits_of, update


# A trigger to inspect a potential partial view, NOT a pixel displacement.
BAND = 19


def side(interval, free):
    """Only use signs already implied by the original closed Q12 box."""
    lo, hi = interval
    if hi < 0:
        return free[0], -1
    if lo > 0:
        return 1, free[1]
    return free


def regions(obs, x, y):
    """Coarse question and the fallback retaining the transverse measurement."""
    left_right = min(x, 255-x) < BAND
    top_bottom = min(y, 191-y) < BAND
    xx, zz = obs.relative[:2], obs.relative[2:]
    sx, sz = side(xx, FREE[:2]), side(zz, FREE[2:])
    coarse = replace(obs, relative=sx+sz, span=())
    strip = replace(obs, relative=(sx if left_right else xx)+(sz if top_bottom else zz),
                    span=() if left_right else obs.span)
    return coarse, strip


class Question:
    """Marginal masks for choosing a measurement, never for resuming a lane."""
    def __init__(self, obs):
        self.obs = obs
        self.by_species = defaultdict(int)
        self.by_site = defaultdict(int)
        self.births = set()

    def inspect(self, model, state, node, xyz, memo):
        track = self.obs.track
        if track in state.retired:
            return
        linked = [a for a in state.actors if track in a.tracks]
        for a in linked or state.actors:
            if not covers(a.pos, xyz, self.obs, 0):
                continue
            self.by_site[model.nodes[a.birth]['id']] |= node.bits
            self.births.add(a.born)
            if a.seen:
                self.by_species[a.seen] |= node.bits
                continue
            # Monster.b in a compact key is zero, NOT the position of its draw.
            # A-B depends on the incoming edge, even at the same current AT.
            for (age,), bits in read_offsets(node, (a.born,), memo=memo).items():
                for sp, weight in model.by_id[a.group]['entries']:
                    if weight:
                        self.by_species[sp] |= bits & (model.species[a.group, sp] << age)

    def report(self):
        masks = {s: b for s, b in self.by_species.items() if b}
        return dict(track=self.obs.track, box=self.obs.relative,
                    births=sorted(self.births),
                    sites={s:b.bit_count() for s,b in sorted(self.by_site.items())},
                    species={s:b.bit_count() for s,b in sorted(masks.items())},
                    distinguishes=len(set(masks.values())) > 1,
                    location=union(masks.values()).bit_count())


def query(model, rows, segments, previous, f, obs, spots, images=None):
    """Use the same predecessor cuts for planning and the eventual joint join.

    No forecast of a free-AT field on first acquisition. On later cuts extend
    only through the current image, including unseen births and movement.
    """
    planned = list(obs)
    requests = {}
    for j, (o, s) in enumerate(zip(obs, spots, strict=True)):
        coarse, strip = regions(o, s['x'], s['y'])
        if strip == o and f != s['segment']:
            continue
        planned[j] = strip
        requests[j] = Question(coarse)
    if not requests:
        return obs, {}, None, None

    forecast = None
    if previous >= 0:
        forecast = {}
        for i, parents in rows.items():
            seq = segments[i]
            forecast[i] = update(model, parents, seq, [()])
            memo = {}
            for state, node in forecast[i].items():
                for q in requests.values():
                    q.inspect(model, state, node, seq[-1].xyz, memo)
                if len(memo) > model.budget:
                    memo.clear()

    details = []
    deadlines = {}
    for j, q in requests.items():
        o, s = obs[j], spots[j]
        report = q.report()
        # If a quadrant isolates one birth site, use that coarse location.
        # Even when colour is already known, a missing body can shift the
        # peak across the transverse axis. A site is NOT an actor identity:
        # still require the full joint match, including on a repeated track.
        if (planned[j] != o and len(q.by_site) == 1 and
                q.obs.relative[:2] != FREE[:2] and q.obs.relative[2:] != FREE[2:]):
            planned[j] = q.obs
            mode = 'quadrant'
        else:
            mode = 'strip' if planned[j] != o else 'full'
        compatible = union(q.by_species.get(sp, 0) for sp in o.species)
        report.update(mode=mode, pixel=[s['x'], s['y']], observed=list(o.species),
                      joint_upper=compatible.bit_count() if forecast is not None else None)
        if images is not None and f == s['segment'] and len(q.births) > 1:
            first = images.earlier(f, s)
            if first is not None and first < max(q.births):
                deadlines[o.track] = first
                report['visible_by'] = first
        details.append(report)
    count = bits_of(forecast).bit_count() if forecast is not None else None
    return tuple(planned), deadlines, dict(f=f, forecast=count, questions=details), forecast


def bind_forecast(model, rows, xyz, options):
    """Intersect a cut with the full joint configuration, not marginal masks.

    All ticks in the segment, including births at this cut, are already in
    rows. Match injectively, constrain each B on the same path, and keep the
    incoming lane's original boundary for feedback to the previous cut.
    """
    incoming = defaultdict(list)
    memo = {}
    for sights in options:
        for state, node in rows.items():
            for bound, _ in model.match(state, node.bits, xyz, sights, geometry_only=True):
                final = model.finish(bound, xyz, sights)
                if final is None:
                    continue
                valid = model.pin_reads(state, bound, node, memo)
                if valid.bits:
                    incoming[final].append(Edge(valid, valid.bits))
                    if len(incoming) > model.budget:
                        raise Unresolved('branch_budget')
            if len(memo) > model.budget:
                memo.clear()
    return {state:merge(edges) for state,edges in incoming.items()}


def visible_by(options, deadlines):
    """An earlier view limits the latest birth; it does not set a spawn tick."""
    if not deadlines:
        return options
    return {tuple(replace(s, first=min(s.first, deadlines[s.track]))
                  if s.track in deadlines else s for s in group) for group in options}

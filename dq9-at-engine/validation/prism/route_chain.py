"""Continue the supported west histories to the shrine; project later evidence back.

An offline hypothesis: ordinary loads, fixed-rate motion, no intervening
battle or unmodelled event draws. Never restart with a free west/hall window.
"""

from collections import defaultdict
from dataclasses import replace
import json
from math import ceil, hypot

from field import Field, Unresolved
from live import Tracks, relative_box
from micro_slide import Observation, interpretations
from player.map_cues import Cue, PinReader, read_cues
from player.pin_motion import infer, pixel
from relative_field import clock_cells
from shrine import numbers
from .first_hall import LOADS
from .hall_pulse import measure
from .hall_tracks import fragments, solve as solve_tracks
from .pin_hall import tail
from .pin_passage import ticks
from .route_video import RIGHT_EDGE
from .seeded_passage import Transfer, bits_of, handoff, summary, update


def project(rows, budget=500_000):
    """Return marginal counts at transfers, never use them to resume a route."""
    masks = defaultdict(int)
    widths = defaultdict(set)
    lanes = defaultdict(set)
    seen = defaultdict(int)
    todo = [(n, n.bits, None) for states in rows.values() for n in states.values()]
    while todo:
        node, bits, tail_lane = todo.pop()
        bits &= ~seen[node, tail_lane]
        if not bits:
            continue
        seen[node, tail_lane] |= bits
        # A single join connects the west cut to contact + old-actor tail.
        if tail_lane is not None and node.boundary is not None:
            masks["west_cut"] |= bits
            lanes["west_cut"].add(tail_lane)
            tail_lane = None
        if len(seen) > budget:
            raise Unresolved("route_feedback_budget")
        for edge in node.edges:
            parent = edge.parent
            prior = ((bits & edge.mask) >> edge.width) & parent.bits
            if not prior:
                continue
            if isinstance(parent, Transfer):
                name = parent.source
                masks[name] |= prior
                lanes[name].add(parent.bias)
                widths[name].add(edge.width)
                if name == "F05":
                    continue
            todo.append((parent, prior, parent.bias if isinstance(parent, Transfer) else tail_lane))
    return {
        name: dict(**summary(mask), lanes=sorted(lanes[name]), widths=sorted(widths[name]))
        for name, mask in masks.items()
    }


def hall_frames(survey, frames, west_cut, limit=None):
    """Check both same-title rooms. Stop before the first break in the hall."""
    route, points = [], {}
    wanted = ("D04", "D04M01", "D04M02")
    for f, frame in enumerate(frames):
        if f <= west_cut or (f-west_cut) % 3:
            continue
        # Bound the transfer search, not the time spent in D04M02.
        if not points and f-west_cut >= 35*30:
            break
        name, marker = survey.reader.locate(frame[:, :256], frame[:, 256:], right_edge=RIGHT_EDGE)
        if len(route) < len(wanted):
            if name in (None, "dark", route[-1][0] if route else "F06"):
                continue
            if name != wanted[len(route)]:
                raise Unresolved("unexpected_shrine_route")
            route.append((name, f))
        if len(route) == len(wanted):
            if name != "D04M02":
                break
            points[f] = marker
            if limit is not None and f - route[-1][1] >= limit:
                break
    if not points:
        raise Unresolved("missing_hall_transfer")
    return route, points


def image_hits(hits):
    return [dict(foot=tuple(h['foot']), species=h['species'], xywh=tuple(h.get('xywh', ())))
            for h in hits]


def dense_samples(frames, samples, matcher, species):
    """Fill in the intervening frames without changing the 10 Hz control."""
    return {f: samples[f] if f in samples else image_hits(matcher.locate(frames[f, :, 256:], species))
            for f in range(min(samples), max(samples)+1)}


def sightings(frames, points, matcher, species, *, samples=None):
    """Use repeated ROM matches. Do not count a reacquired species as a new birth."""
    tracks = Tracks()
    accepted = {}
    events = {}
    for f in points:
        hits = matcher.locate(frames[f, :, 256:], species)
        if samples is not None:
            samples[f] = image_hits(hits)
        tracks.assign(f / 30, hits)
        for h in hits:
            sp = h["species"]
            if h["samples"] < 3 or sp is None or sp in accepted:
                continue
            accepted[sp] = len(accepted) + 1
            # The hall camera turns. Enclose all rotations of the old foot
            # box; a screen quadrant alone is not a world-space direction.
            _, x0, x1, z0, z1 = relative_box(h)
            r = ceil(hypot(max(abs(x0), abs(x1)), max(abs(z0), abs(z1))))
            events.setdefault(f, []).append(Observation(accepted[sp], (sp,), (-r, r, -r, r)))
    return events


def compare_tracks(info, model, initial, lanes, samples, events, start, offset, frames, first, end,
                   *, dense=None):
    # All runs must have the same endpoint, even for an unlabelled fragment.
    checkpoints = {f+offset for f in events if f <= end} | {end+offset}

    def run(hits, **options):
        try:
            return solve_tracks(model, initial, lanes, hits, checkpoints, start, project, **options)
        except Unresolved as exc:
            return dict(status='UNRESOLVED', reason=str(exc))

    hits = {f+offset: h for f, h in samples.items() if f <= end}
    tracked = info['tracked'] = run(hits)
    if dense is not None:
        # The additional frames can reveal a short fragment OR a conflicting
        # template on a previously accepted one. Never intersect marginal ATs.
        info['dense'] = run({f+offset: h for f, h in dense.items() if f <= end})
    if tracked.get('failed_stage') == 'label' and len(tracked['cuts'][-1]['labels']) == 1:
        # One diagnostic replay, never a replacement for the strict answer.
        label, = tracked['cuts'][-1]['labels']
        probe = info['label_probe'] = dict(conditional=True, withheld_at=tracked['failed_at'], **label)
        probe.update(run(hits, withhold=label['track']))
    if tracked['status'] != 'SUPPORTED':
        return
    evidence = measure(frames[first:end+1, :, 256:], first+offset, fragments(hits))
    windows = {i: p['window'] for i, p in evidence.items() if p['status'] == 'candidate'}
    pulse = info['pulse'] = dict(conditional=True, offline=True, images_through=end+offset,
                                 evidence=evidence, status='NO_EVIDENCE')
    if windows:
        pulse.update(run(hits, windows=windows))


def proposals(assets, points, end, entry, args):
    scale = assets.configs["D04M02"]["scale"]
    cues = []
    for f in range(min(points), end + 1):
        marker = points.get(f)
        pin = None
        # Ignore the very large hulls from the entrance fade. Keep the
        # original trajectory estimator's discrete pad hypotheses, not a
        # fixed input sequence from a previously reviewed recording.
        if marker and all((hi - lo) * scale <= 12 * 4096**2 for lo, hi in marker):
            pin = tuple(pixel((lo + hi) // 2, scale) for lo, hi in marker)
        cues.append(Cue(f, pin, None, None))
    if sum(c.pin is not None for c in cues) < 3:
        raise Unresolved("missing_hall_pins")
    # Rank turns through the next two 10 Hz marker samples within this clip.
    paths, _ = infer(cues, entry, scale, assets, biases=(0,), beam=args.beam, width=args.width,
                     pad_preview=0 if args.hall_first_only else 6)
    if not paths:
        raise Unresolved("no_hall_trajectory")
    return paths


def shrine_loads(atlas, route, visit, entry_kind):
    """Select load widths only; the same DAG handoff retains every exit parent."""
    if visit == 'unknown' or (visit == 'auto' and entry_kind != 'walk'):
        return dict(profile='unknown', **atlas.route([dict(key=k) for k, _ in route]))
    # First visit includes the in-room NPC rebuild after event 4050. Its
    # zero draws are not a fourth map, nor a reset of the incoming AT mask.
    steps = json.loads(LOADS.read_text())
    if [s['key'] for s in steps if s.get('mode') != 'npc_only'] != [k for k, _ in route]:
        raise Unresolved('unexpected_shrine_route')
    result = atlas.route(steps)
    if result['load_draws'] != [32]:
        raise Unresolved('unexpected_first_shrine_load')
    return dict(profile='first_visit', basis='town_walk' if visit == 'auto' else 'explicit', **result)


def continue_route(args, row, survey, atlas, models, rows, report, entry, box, matcher, decode):
    start = row["window"][0]
    cut = report["cuts"][-1]["f"]
    # Use the same integer-second decoding origin relative to the 30 Hz grid.
    offset = (cut // 30) * 30
    frames, route, points = decode(survey, args.video, start + offset // 30, cut - offset, args.hall_horizon)
    if args.hall_horizon is not None and max(points)-min(points) != args.hall_horizon:
        raise Unresolved('short_hall_horizon')
    info = row["hall"] = dict(route=[(k, f + offset) for k, f in route])
    cues = read_cues(frames, range(cut - offset, route[0][1]), PinReader(survey.assets, "F06"),
                     origin=args.touch_origin)
    cues = [replace(c, f=c.f + offset) for c in cues]
    if cues[0].angle != report["cues"][-1]["angle"]:
        raise Unresolved("discontinuous_west_decode")
    exits = {}
    info["contacts"] = tail(
        models["F06"], rows, report, entry, box, cues, survey.assets, 8, exit_states=exits,
        party_size=args.party_size
    )
    if not exits or set(exits) != set(rows):
        raise Unresolved("missing_exit_lane")
    info["loads"] = shrine_loads(atlas, route, row['shrine_visit'], row['entry']['kind'])
    root = handoff(models["F06"], exits, info["loads"]["load_draws"], source="F06")
    info["entry"] = summary(root.bits)
    model = models["D04M02"]
    allowed = {sp for group in model.groups for sp, weight in group["entries"] if weight}
    samples = {} if not args.hall_first_only else None
    events = sightings(frames, points, matcher, allowed, samples=samples)
    # The control's first sighting per species must not truncate the track
    # evidence. Advance to the last in-room sample even across a quiet tail.
    dense = dense_samples(frames, samples, matcher, allowed) if samples else None
    if not events and not (samples and (fragments(samples) or fragments(dense))):
        raise Unresolved('no_repeated_hall_match')
    end = max(events) if args.hall_first_only and args.hall_horizon is None else max(points)
    info['images_through'] = end + offset
    if events:
        events.setdefault(end, [])
    (target,) = (e for e in survey.assets.entries["D04M02"] if e["source"] == "D04M01")
    paths = proposals(survey.assets, points, end, target, args)
    # Absolute frame labels across maps, including the deferred birth reads.
    lanes = {i: ticks(model, replace(p, start=p.start + offset), target, None, party_size=args.party_size)
             for i, p in enumerate(paths)}
    rows = {
        i: {Field(clock=c): root for c, _ in clock_cells(model.groups, [33] * len(seq))}
        for i, seq in lanes.items()
    }
    if samples is not None:
        compare_tracks(info, model, rows, lanes, samples, events, start, offset, frames, min(points), end,
                       dense=dense)
    info["cuts"] = []
    last = -1
    for local, obs in events.items():
        f = local + offset
        options = interpretations([obs], f, model.budget)
        following = {}
        for lane, parents in rows.items():
            seq = [t for k, t in lanes[lane].items() if last < k <= f]
            if not seq:
                raise Unresolved("hall_sighting_outside_motion")
            states = update(model, parents, seq, options)
            if states:
                following[lane] = states
        current = bits_of(following)
        info["cuts"].append(
            dict(
                f=f,
                through=round(start + f / 30, 3),
                species=[o.species[0] for o in obs],
                **summary(current),
                retrospective=project(following),
            )
        )
        if not following:
            info["status"] = "CONTRADICTION"
            break
        rows, last = following, f
    if not events:
        info.update(status='UNRESOLVED', reason='no_repeated_hall_match')
    elif following:
        info.update(
            status="SUPPORTED",
            through=info["cuts"][-1]["through"],
            current=list(numbers(current)),
            count=current.bit_count(),
        )

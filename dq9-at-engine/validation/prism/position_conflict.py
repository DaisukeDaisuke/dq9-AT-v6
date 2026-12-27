"""At each first empty seeded cut, vary only the position checks.

All rechecks start at the same parent graph. Never feed rescued paths to
later frames; the result is local, not a new inference for the passage.
"""
import argparse
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from . import seeded_passage as p
from .micro import FREE, Q


CASES = {'Qi6': ('F06', 1032, 84), 'xFM': ('F05', 555, 83)}


def diagnose(key, args, survey, atlas, maps, rules):
    name, cut, lower = CASES[key]
    video, = args.videos.glob('*'+key+'*.mp4')
    if not video.stem.endswith('['+p.RUNS[key]+']'):
        raise ValueError('wrong recording')
    route, fields = survey.read(key, p.decode(args.videos, key))
    if [k for k, _ in route[:3]] != ['M03', 'F05', 'F06']:
        raise ValueError('wrong route')
    sample, = (s for s in fields[name] if s.f == cut)
    spot, = sample.spots
    print(key, name, cut, 'map', sample.marker, 'bottom', spot['x'], spot['y'], spot['bound'])
    update = p.update

    def probe(model, parents, ticks, options):
        if ticks[-1].pts != cut:
            return update(model, parents, ticks, options)
        (sight,), = options
        checks = {'base': sight, 'no_span': replace(sight, span=()),
                  'no_box': replace(sight, relative=FREE),
                  'neither': replace(sight, relative=FREE, span=())}
        for label, s in checks.items():
            hits = update(model, parents, ticks, [(s,)])
            counts[label] = counts.get(label, 0) | p.bits_of({0: hits})
            if label == 'neither':
                for state in hits:
                    actor, = (a for a in state.actors if s.track in a.tracks)
                    offsets.add(tuple(round((x-y)/Q, 3) for x, y in
                                      zip(actor.pos[::2], ticks[-1].xyz[::2], strict=True)))
        return update(model, parents, ticks, options)

    for marker in (3, float('inf')):
        counts, offsets = {}, set()
        opts = argparse.Namespace(lower=lower, width=20000, west_end=540, bias=(-64, 0, 64),
                                  marker=marker, delta=(33,), tod=1, fade=8, budget=16384,
                                  anchor=48, geometry='all', short_touch=True, uncollected=False)
        with patch.object(p, 'update', probe):
            report = p.solve(maps, atlas, rules, survey, key, fields, opts)
        last = report[name]['cuts'][-1]
        if last['f'] != cut or last['count'] or not counts:
            raise AssertionError('first contradiction changed')
        print(key, 'marker', marker, 'AT counts', {k: v.bit_count() for k, v in counts.items()},
              'model XZ', sorted(offsets))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('rom', 'enc', 'videos', 'dev'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    p.cv.setNumThreads(1)
    survey = p.Survey(args.rom, args.enc, args.dev)
    atlas = p.MapLoads(args.rom)
    maps = p.resources(args.rom, [20005, 20006])
    rules = p.load_behaviours(args.rom)
    for key in CASES:
        diagnose(key, args, survey, atlas, maps, rules)


if __name__ == '__main__':
    main()

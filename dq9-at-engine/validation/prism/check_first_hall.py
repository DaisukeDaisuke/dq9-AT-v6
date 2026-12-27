"""Post-forecast audit of SaCQ. Manual review times are NOT inference inputs."""
import argparse
import json
from math import cos, radians, sin
from pathlib import Path
import subprocess

import cv2 as cv
import numpy as np

from live import relative_box
from monster_match import load_matcher
from .first_hall import CUTS, END, KEY, RUNS, START

# The first mummy leaves at bottom right; the second enters at the top.
# The third (top-clipped) knight was read by eye during the forecast window.
# Check its identity separately on later frames. Never use their coordinates.
REVIEW = ((1992, 2044, 108), (2082, 2128, 108), (2172, 2172, 83))


SIGNALS = (1969, 2061, 2150)  # approximate onset by eye, not game timestamps


def observe(video, bank):
    cmd = ['ffmpeg', '-v', 'error', '-ss', str(START), '-threads', '2', '-i', str(video),
           '-an', '-vf', 'crop=1920:720:0:0,scale=512:192:flags=area,fps=30,'
           f'trim=start_frame={CUTS[0]}:end_frame=2282,crop=256:192:256:0',
           '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-']
    frames = np.frombuffer(subprocess.check_output(cmd), np.uint8).reshape(2282-CUTS[0], 192, 256, 3)
    matcher = load_matcher(bank)
    tracks = [[], [], []]
    unassigned, later = [], []
    for f, frame in enumerate(frames, CUTS[0]):
        for h in matcher.locate(frame, [3, 31, 83, 108]):
            if f > END:
                if h['foot'][1] < 60:
                    later.append((f, h))
                continue
            for i, (start, end, sp) in enumerate(REVIEW[:2]):
                if start <= f <= end and h['species'] == sp:
                    tracks[i].append((f, h['foot']))
                    break
            else:
                unassigned.append((f, h))
    if any(not track for track in tracks[:2]):
        raise ValueError('missing reviewed track')
    tracks[2].append((2172, [104, 26]))
    return tracks, unassigned, later


def check(trial, ticks, tracks, angle):
    # Three distinct individuals required. The third group delay expires
    # before the end only on some rows; a fourth is impossible in this cut.
    births = trial['births']
    if len(births) != 3 or [b['species'] for b in births] != [108, 108, 83]:
        return None
    # First track precedes even the earliest second birth. The second
    # mummy appears separately while the first is going out of frame.
    if births[1]['f'] <= tracks[0][0][0] or births[2]['f'] <= tracks[1][0][0]:
        raise ValueError('ambiguous birth order')
    misses = []
    for i, (b, track) in enumerate(zip(births, tracks, strict=True)):
        if b['f'] > track[0][0]:
            return None
        # The mummy does not detect. No normal motion before 5 s;
        # a knight younger than 3 s is also stationary in this model.
        limit = 5000 if b['species'] == 108 else 3000
        if (track[-1][0]-b['f']+1)*33 > limit:
            raise ValueError('motion not covered by stationary test')
        yaw = radians(angle if i == 0 else 0)
        missed = 0
        for f, foot in track:
            x, _, z = [a-p for a, p in zip(b['xyz'], ticks[f-CUTS[0]], strict=True)]
            u, v = x*cos(yaw)-z*sin(yaw), x*sin(yaw)+z*cos(yaw)
            _, left, right, top, bottom = relative_box(dict(foot=foot, species=b['species']))
            if not (left <= u <= right and top <= v <= bottom):
                missed += 1
        misses.append(missed)
    return misses


def audit(data, tracks):
    links = data['links']
    out = []
    for t in data['trials']:
        missed = check(t, data['ticks'], tracks, 0)
        if missed is None:
            continue
        angles = [a for a in range(0, 46) if not any(check(t, data['ticks'], tracks, a))]
        lo, hi = t['clock']
        for link in links:
            if link['Z'] == t['Z']:
                elapsed = [s-b['f'] for s, b in zip(SIGNALS, t['births'], strict=True)]
                out.append(dict(**link, clock=t['clock'], births=t['births'], misses=missed,
                                yaw=angles, onset_minus_birth=elapsed,
                                exact33=any(lo <= c <= hi for c in range(0, 1000, 33)),
                                one50=any(lo <= c <= hi for c in range(50, 1000, 33))))
    return out


def prefix_counts(data, tracks):
    """Count clock cells per linked A,Z, not multiple copies of each lane.

    The reviewed tracks are distinct. A later birth cannot explain the
    earlier sighting, and the horizon contains at most three births.
    """
    result = []
    wanted = [s for _, _, s in REVIEW]
    for a, z in sorted({(link['A'], link['Z']) for link in data['links']}):
        cases = [r for r in data['trials'] if r['Z'] == z]
        if not cases or len(cases) != len({tuple(r['clock']) for r in cases}):
            raise ValueError('missing or duplicate hall trial')
        for trial in cases:
            births = trial['births']
            if len(births) > len(wanted) or any(b['f'] <= tracks[i][0][0]
                                                for i, b in enumerate(births[1:])):
                raise ValueError('birth order not forced by the sightings')
        counts = [len(cases)]
        for i, species in enumerate(wanted):
            cases = [r for r in cases if len(r['births']) > i and
                     r['births'][i]['f'] <= tracks[i][0][0] and r['births'][i]['species'] == species]
            counts.append(len(cases))
        result.append(dict(A=a, Z=z, counts=counts))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('forecast', 'video', 'bank', 'out'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    cv.setNumThreads(1)
    data = json.loads(args.forecast.read_text())
    if data['video'] != RUNS[KEY] or not args.video.stem.endswith('['+RUNS[KEY]+']'):
        p.error('unexpected recording')
    tracks, unassigned, later = observe(args.video, args.bank)
    rows = audit(data, tracks)
    print('reviewed, other', list(map(len, tracks)), [(f, h['species']) for f, h in unassigned])
    prefixes = prefix_counts(data, tracks)
    for item in prefixes:
        print('joint species prefixes', item)
    for margin in sorted({link['margin'] for link in data['links']}):
        subset = [r for r in rows if r['margin'] == margin]
        for key, test in [('species', lambda r: True), ('flat', lambda r: not any(r['misses'])),
                          ('yaw', lambda r: r['yaw']), ('yaw+33', lambda r: r['yaw'] and r['exact33']),
                          ('yaw+one50', lambda r: r['yaw'] and r['one50'])]:
            keep = [r for r in subset if test(r)]
            print(margin, key, len(keep), sorted({r['A'] for r in keep}))
    args.out.write_text(json.dumps(dict(tracks=tracks, unassigned=unassigned, later=later,
                                        rows=rows, prefixes=prefixes, certified=False)))


if __name__ == '__main__':
    main()

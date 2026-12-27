"""Offline, image-only birth windows in the same 30 Hz coordinates as hall ticks.

An onset is a hypothesis, never a new actor or a species label. Use only the
fragment's first box to seed the local search, not a predicted node or time.
"""
from itertools import combinations, product

import cv2 as cv
import numpy as np

from validation.birth_pulse import RAMP, scores


CHANNELS = ('B-G', 'B-R', 'R-G', 'R-B', 'white', 'white_detail')
RADIUS = 14


def planes(image):
    b, g, r = cv.split(cv.blur(image, (3, 3)).astype('f'))
    white = np.minimum(np.minimum(r, g), b)
    result = np.stack((b-g, b-r, r-g, r-b, white, white-cv.blur(white, (11, 11))))
    # Exclude the menu and player, not evidence of an absent enemy.
    result[:, :43, 202:] = -np.inf
    result[:, 75:125, 105:151] = -np.inf
    return result


def trace(images, first, box, channel):
    """Follow a local colour maximum back to weaker samples before detection."""
    x, y, w, h = box
    path = {}
    # The first detection may itself be translucent. Complete the waveform
    # only within this fragment and the caller's observation horizon.
    for direction in (-1, 1):
        cx, cy = x+w//2, y+h//2
        f = first
        while f in images:
            if not (RADIUS <= cx < 256-RADIUS and RADIUS <= cy < 192-RADIUS):
                break  # cannot distinguish inflow from birth at a clipped boundary
            left, top = cx-RADIUS, cy-RADIUS
            patch = images[f][channel, top:cy+RADIUS+1, left:cx+RADIUS+1]
            peak = patch.max()
            if not np.isfinite(peak):
                break
            yy, xx = np.where(patch >= peak-14)
            cx, cy = left+round(float(xx.mean())), top+round(float(yy.mean()))
            if f == first and not (x <= cx < x+w and y <= cy < y+h):
                return {}
            path[f] = (float(peak), cx, cy)
            f += direction
    return path


def onset(path):
    if len(path) < 16:
        return None
    start = min(path)
    values = np.array([path[f][0] for f in sorted(path)], dtype='f')
    # The original guard is for a fixed full-screen grid, not a moving ROI.
    # Keep the original 16-sample template and test against ANY abrupt step.
    score, waves = scores(values, guard=False, min_amplitude=35)
    i = int(score.argmax())
    if score[i] < .3:
        return None
    wave = waves[i]
    base, end = wave[:3].mean(), wave[12:].mean()
    norm = (wave-base)/(end-base)
    error = np.mean((norm-RAMP)**2)
    if error >= .8*np.mean(np.minimum(norm**2, (1-norm)**2)):
        return None
    # Require continued support from the end of the ramp to the observed box.
    if np.min(values[i+12:]) < base+.35*(end-base):
        return None
    t = start+i+3
    return dict(t=t, score=round(float(score[i]), 3), xy=path[t][1:],
                wave=wave.round().astype(int).tolist())


def measure(frames, origin, events):
    """frames[0] is hall entry, already cut at the inference horizon."""
    anchors, last = {}, {}
    for f, feet in sorted(events.items()):
        for foot in feet:
            anchors.setdefault(foot.track, (f, foot.xywh))
            last[foot.track] = f
    evidence = {}
    for track, (first, box) in anchors.items():
        stop = min(last[track], first+12)
        row = evidence[track] = dict(first=first, through=stop, signals={}, status='insufficient')
        if not box or stop-origin < 15:
            continue
        images = {f: planes(frames[f-origin]) for f in range(max(origin, first-48), stop+1)}
        for k, name in enumerate(CHANNELS):
            path = trace(images, first, box, k)
            hit = onset(path)
            if hit is not None:
                row['signals'][name] = hit
        hits = list(row['signals'].values())
        if len(hits) < 2:
            continue
        times = [hit['t'] for hit in hits]
        # Different colours of the same object should rise together, nearby.
        if (max(times)-min(times) > 3 or
                any(max(x)-min(x) > 2*RADIUS for x in zip(*(hit['xy'] for hit in hits)))):
            row['status'] = 'ambiguous'
            continue
        # Fit uncertainty +/-2 samples and an assumed 0..2 samples display lag.
        # Do not clip to DAG support or select the peak that fits a desired AT.
        row.update(status='candidate', window=(min(times)-4, min(first, max(times)+2)))
    # Never independently bind one spatial pulse to two different fragments.
    candidates = [row for row in evidence.values() if row['status'] == 'candidate']
    for left, right in combinations(candidates, 2):
        pairs = product(left['signals'].values(), right['signals'].values())
        if any(abs(a['t']-b['t']) <= 4 and all(abs(x-y) <= 2*RADIUS for x, y in zip(a['xy'], b['xy']))
               for a, b in pairs):
            left['status'] = right['status'] = 'shared'
    return evidence

"""Offline falsification probe: rank local colour ramps, not monsters or AT.

Input: headerless DS bottom screens (BGR24 256x192, 30 Hz). See docs/42-birth-pulse.md.
No solver, species templates, detection boxes, game state or training data.
"""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np


PLANES = ('B-G', 'B-R', 'R-G', '200-G')
# Approximate matched filter, not a clock conversion or a bound on alpha.
OFFSETS = np.arange(-3, 13)
RAMP = np.clip((OFFSETS*3.3+1)/31, 0, 1)


def envelope(frames):
    # Try extrema instead of following moving anatomical landmarks.
    kernel = np.ones((49, 49), np.uint8)
    result = []
    for frame in frames:
        b, g, r = cv.split(cv.blur(frame, (3, 3)).astype(np.float32))
        planes = cv.merge([b-g, b-r, r-g, 200-g])
        result.append(cv.dilate(planes, kernel)[::12, ::12].copy())
    return np.array(result)


def scores(s, guard=True, *, min_amplitude=60):
    w = np.lib.stride_tricks.sliding_window_view(s, 16, axis=0)
    base = w[..., :3].mean(-1)
    end = w[..., 12:].mean(-1)
    amplitude = end - base
    step = OFFSETS >= 5

    def rmse(template):
        e = w - base[..., None] - amplitude[..., None]*template.astype('f')
        return np.sqrt((e**2).mean(-1))

    err = rmse(RAMP)
    score = (rmse(step)-err)/(10+err)
    score[(amplitude < min_amplitude) | (end < 18)] = -1
    if guard:
        # A colour already present just outside the cell could simply scroll in.
        wide = np.array([cv.dilate(a, np.ones((7, 7), np.uint8)) for a in s])
        before = np.lib.stride_tricks.sliding_window_view(wide, 16, axis=0)[..., :4].max(-1)
        score[before > base + .26*amplitude] = -1
        score[..., 3][(end[..., 3] < 110) | (base[..., 3] > 80)] = -1
        # Clip margins for this offline test; no automatic transition recognition.
        score[:25] = -1
        score[-42:] = -1
    return score, w


def peaks(score, threshold):
    score = score.copy()
    while score.size:
        t, y, x, k = np.unravel_index(np.argmax(score), score.shape)
        value = float(score[t, y, x, k])
        if value < threshold:
            break
        yield t, y, x, k, value
        score[max(0, t-10):t+11, max(0, y-5):y+6, max(0, x-5):x+6] = -1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('clip', type=Path)
    p.add_argument('--no-guard', action='store_true')
    p.add_argument('--sheet', type=Path, help='local diagnostic crops; do not use as input')
    args = p.parse_args()
    cv.setNumThreads(1)
    frames = np.memmap(args.clip, np.uint8, 'r').reshape(-1, 192, 256, 3)
    score, w = scores(envelope(frames), not args.no_guard)
    crops = []
    for i, row, col, k, value in peaks(score, 1.1):
        t, x, y = i+3, col*12, row*12
        print(args.clip.name, t, x, y, PLANES[k], f'{value:.4f}', w[i, row, col, k].astype(int).tolist())
        if args.sheet:
            u, v = np.clip(x-44, 0, 168), np.clip(y-38, 0, 116)
            crops.append(np.hstack([frames[t+j, v:v+76, u:u+88] for j in (-2, 1, 3, 5, 7, 9, 12)]))
    if args.sheet and crops:
        if not cv.imwrite(str(args.sheet), np.vstack(crops)):
            raise OSError(args.sheet)


if __name__ == '__main__':
    main()

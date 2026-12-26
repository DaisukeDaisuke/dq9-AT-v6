"""Exploratory local RGB and purple evidence. Raw clips as in docs/42-birth-pulse.md."""
from itertools import groupby
from pathlib import Path
import sys

import cv2 as cv
import numpy as np


def ui(frame, arrow):
    y, x = np.indices(frame.shape[:2])
    mask = ((x >= 205) & (y < 42)) | ((abs(x-125) < 23) & (abs(y-95) < 26))
    if not arrow:
        return mask
    b, g, r = cv.split(frame.astype('f'))
    dx, dy = x-125, y-104
    d = np.hypot(dx, dy)
    keep = (b-r > 70) & (g-r > 35) & (d < 93) & (d > 10) & ~mask
    hist = np.histogram(np.arctan2(dy, dx)[keep], bins=120, range=(-np.pi, np.pi))[0]
    counts = sum(np.roll(hist, j) for j in range(-2, 3))
    if counts.max() >= 50:
        u = np.linspace(-np.pi, np.pi, 120, endpoint=False)[counts.argmax()] + np.pi/120
        mask |= ((abs(dx*np.sin(u)-dy*np.cos(u)) < 11) & (d < 100)
                 & (dx*np.cos(u)+dy*np.sin(u) > 0))
    return mask


def winners(frame):
    def ring(f):
        def total(n):
            return cv.boxFilter(f, -1, (n, n), normalize=False)
        return (total(59)-total(29))/(59**2-29**2)

    f = cv.blur(frame, (3, 3)).astype('f')
    ref = ring(f)
    gain = (f*ref).sum(-1, keepdims=True)/np.maximum((ref*ref).sum(-1, keepdims=True), 1)
    gray = cv.blur(cv.cvtColor(frame, cv.COLOR_BGR2GRAY).astype('f'), (3, 3))
    rgb = np.sqrt(((f-ref)**2).sum(-1))
    direction = np.sqrt(((f-gain*ref)**2).sum(-1))
    for arrow in (False, True):
        mask = ui(frame, arrow)
        for s in (rgb, direction, abs(gray-ring(gray))):
            _, score, _, xy = cv.minMaxLoc(cv.blur(np.where(mask, 0, s), (7, 7)))
            yield (*xy, score)


def purple(frame):
    b, g, _ = cv.split(cv.blur(frame, (3, 3)).astype(np.int16))
    hot = (b-g > 90) & ~ui(frame, False)
    if hot.sum() < 5:
        return False, False
    _, _, stats, centres = cv.connectedComponentsWithStats(hot.astype('uint8'))
    p = centres[1:][stats[1:, 4] >= 5]
    return True, any(np.linalg.norm(i-j) > 50 for i in p for j in p)


def runs(flags):
    for yes, it in groupby(range(len(flags)), flags.__getitem__):
        if yes:
            indices = list(it)
            yield indices[0], indices[-1]


def main(folder):
    # Only the evaluation loop reads hand-marked rectangles. No fitting.
    marks = Path(__file__).with_name('colour_witness.txt').read_text().splitlines()
    for zone in ('E', 'W'):
        hits = np.zeros(6, int)
        n = 0
        for line in marks:
            z, key, *boxes = line.split()
            if z != zone:
                continue
            file = folder / (('east-' if z == 'E' else '') + key + '.bin')
            video = np.memmap(file, np.uint8, 'r').reshape(-1, 192, 256, 3)
            for i, field in enumerate(boxes, 1):
                if field == '-':
                    continue
                n += 1
                rects = [tuple(map(int, a.split(':'))) for a in field.split(',')]
                for j, (x, y, _) in enumerate(winners(video[60*i])):
                    hits[j] += any(abs(x-u) <= w and abs(y-v) <= h for _, u, v, w, h in rects)
            if z == 'W':
                one, two = zip(*(purple(f) for f in video))
                print(key, 'colour', list(runs(one)), 'separated', list(runs(two)))
        print(zone, n, 'RGB/perpendicular/gray without and with arrow mask:', hits)


if __name__ == '__main__':
    main(Path(sys.argv[1]))

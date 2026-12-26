"""Streaming colour evidence. Each update uses only samples received so far.

No background image, geometry, AI weights or known AT. A fragment is NOT a birth.
"""
from dataclasses import dataclass
import math

import cv2 as cv
import numpy as np

from .palettes import GROUPS


def encode(frame):
    b, g, r = cv.split(frame.astype(np.uint16) >> 3)
    return b*1024 + g*32 + r


def smooth(hist, sigma):
    kernel = cv.getGaussianKernel(2*math.ceil(3*sigma)+1, sigma)
    cube = hist.reshape(32, 32, 32)
    for i in range(3):
        tmp = cv.sepFilter2D(np.moveaxis(cube, i, 1), -1, kernel, np.array([1.]))
        cube = np.moveaxis(tmp, 1, i)
    return cube.reshape(-1)


def dictionary(colours, samples):
    # One histogram of unlabelled calibration colours including enemies and UI.
    # This is a rarity reference, NOT a clean negative sample or map reconstruction.
    bg = np.zeros(32768, 'f')
    for frame in samples:
        bg += np.bincount(encode(frame).ravel(), minlength=len(bg))
    if not bg.sum():
        raise ValueError('No calibration frames')
    bg = smooth(bg, 1.25)
    bg = bg/bg.sum() + .03/len(bg)
    lut = {}
    for sid, pixels in colours.items():
        rgb = pixels.astype('f')
        mid = rgb.mean(1, keepdims=True)
        jitter = np.concatenate([((rgb-mid)*sat + mid)*gain + off
                                 for gain, off in ((.7, 0), (.9, 0), (1.05, 0), (.85, 33))
                                 for sat in (.72, 1.)])
        bins = encode(jitter.clip(0, 255).astype('uint8').reshape(-1, 1, 3))
        q = smooth(np.bincount(bins.ravel(), minlength=len(bg)).astype('f'), 1.8)
        lut[sid] = np.maximum(np.log((q/q.sum() + .015/len(bg))/bg) - 1.4, 0)
    return lut


Y, X = np.indices((192, 256))
DX, DY = X-125, Y-104
LENGTH = np.hypot(DX, DY)
ANGLES = np.rint(np.arctan2(DY, DX)*(90/np.pi)).astype(int) % 180
FIXED = ((X >= 202) & (Y < 43)) | ((abs(X-125) <= 21) & (abs(Y-93) <= 25))


def hide(b, g, r):
    pts = (b-r > 75) & (g-r > 32) & (LENGTH < 108) & (LENGTH > 12)
    hist = np.bincount(ANGLES[pts], minlength=180)
    h = sum(np.roll(hist, j) for j in range(-3, 4))
    if h.max() < 70:
        return FIXED.copy()
    u = h.argmax()*np.pi/90
    return FIXED | ((abs(DX*np.sin(u)-DY*np.cos(u)) < 12)
                    & (DX*np.cos(u)+DY*np.sin(u) > 0) & (LENGTH < 112))


def alerts(b, g, r):
    # Yellow core, red frame. A positive is a display hypothesis (not a species).
    red = ((r-g > 73) & (g < 105) & (r > 105) & (b < 90)).astype(np.uint8)
    yellow = (r > 195) & (g > 148) & (b < 92)
    _, _, stats, _ = cv.connectedComponentsWithStats(red)
    for x, y, w, h, area in stats[1:].tolist():
        if 5 <= w <= 17 and 12 <= h <= 36 and 1.5*w <= h <= 3.8*w and area > .23*w*h:
            core = yellow[y+2:y+h-2, x+2:x+w-2]
            if core.size and core.mean() > .48:
                yield x, y, w, h


@dataclass
class Spot:
    f: int
    x: int
    y: int
    votes: np.ndarray
    score: float
    pink: int
    dark: int
    violet: int


def detect(frame, f, tab, edges=True):
    b, g, r = cv.split(frame.astype(np.int16))
    mask = hide(b, g, r)
    signs = list(alerts(b, g, r))
    for x, y, w, h in signs:
        mask[max(0, y-2):y+2*h+2, max(0, x-2):x+w+2] = True
    v = tab[encode(frame)]
    v[mask] = 0

    def box(a):
        return cv.boxFilter(a, -1, (19, 19), normalize=False, borderType=cv.BORDER_CONSTANT)

    votes = box(v)
    confidence = votes.max(2)
    if edges:
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        hp = cv.absdiff(gray, cv.GaussianBlur(gray, (5, 5), 1.1))
        support = box(((hp > 22) & ~mask).astype('f'))
        confidence *= np.minimum(1, support/24)
        confidence[support < 14] = 0
    confidence[mask] = 0
    maxima = cv.dilate(confidence, np.ones((29, 29), np.uint8))
    ys, xs = np.where((confidence == maxima) & (maxima >= 196))
    spots = []
    for j in np.argsort(-maxima[ys, xs]):
        x, y = int(xs[j]), int(ys[j])
        if any((s.x-x)**2 + (s.y-y)**2 <= 43**2 for s in spots):
            continue
        roi = np.s_[max(0, y-15):y+16, max(0, x-15):x+16]
        pink = (r[roi]-g[roi] > 49) & (abs(b[roi]-g[roi]) < 14) & (g[roi] > 80)
        violet = (b[roi]-g[roi] > 74) & (r[roi]-g[roi] > 24)
        n = [int((colour & ~mask[roi]).sum()) for colour in (pink, g[roi] < 35, violet)]
        spots.append(Spot(f, x, y, votes[y, x].copy(), float(confidence[y, x]), *n))
        if len(spots) == 4:
            break
    return spots, signs


def decide(ids, history, pair=True):
    """Attach hypotheses, never a certified exclusion. Ambiguous evidence is a set."""
    votes = np.sum([s.votes for s in history], axis=0)
    top = ids[int(votes.argmax())]
    keep = {i for i, score in zip(ids, votes) if score >= .70*votes.max()}
    if pair and top == 10 and sum(s.violet >= 18 for s in history) < 2:
        return top, []  # weak colour: abstain, NOT impossible
    if pair and top in (51, 147):
        # Development-only cue: simultaneous red excess and B approximately G,
        # not separate channel maxima on different pixels. Require repetition.
        pink = sum(s.pink >= 55 for s in history)
        dark = sum(s.dark >= 15 for s in history)
        if pink*2 >= len(history) and dark == 0:
            keep.discard(147)
            keep.add(51)
        elif dark*2 >= len(history) and pink == 0 and 147 in keep:
            keep.discard(51)
        else:
            keep.update((51, 147))
    return top, sorted(keep)


class Observer:
    """Call with increasing frame indices from a 30 Hz clip at stride 3 (10 Hz).

    A local id is just a proposal for correspondence. Never add consumption per id.
    """
    def __init__(self, zone, tables, lut, edges=True):
        self.ids = sorted({sid for g in GROUPS[zone] for sid in tables[g]})
        self.tab = np.stack([lut[sid] for sid in self.ids], axis=1)
        self.edges = edges
        self.active = {}
        self.serial = 0
        self.last = -1

    def step(self, f, frame):
        if f <= self.last or frame.shape != (192, 256, 3) or frame.dtype != np.uint8:
            raise ValueError('Expected successive frame numbers, 256x192 BGR24')
        self.last = f
        spots, signs = detect(frame, f, self.tab, self.edges)
        self.active = {i: b for i, b in self.active.items() if f-b[-1].f <= 9}
        links = []
        for i, history in self.active.items():
            prev = history[-1]
            dt = f-prev.f
            for j, spot in enumerate(spots):
                dist = math.hypot(prev.x-spot.x, prev.y-spot.y)
                if dist < 25 + 4*dt:
                    links.append((dist+3*dt, i, j))
        match = {}
        for _, i, j in sorted(links):
            if j not in match and i not in match.values():
                match[j] = i
        results = []
        for j, s in enumerate(spots):
            if j not in match:
                self.serial += 1
                match[j] = self.serial
            key = match[j]
            history = [p for p in self.active.get(key, []) if f-p.f <= 21] + [s]
            self.active[key] = history
            top, raw = decide(self.ids, history, False)
            _, keep = decide(self.ids, history)
            # Compare the first informative observation per fragment, not a vote per frame.
            use = len(history) >= 4 and bool(keep)
            results.append(dict(id=key, x=s.x, y=s.y, n=len(history), top=top, raw=raw,
                                keep=keep, use=use, score=round(s.score, 2),
                                pink=s.pink, dark=s.dark, violet=s.violet,
                                parents=[i for _, i, jj in links if jj == j]))
        return dict(f=f, spots=results, signs=signs)

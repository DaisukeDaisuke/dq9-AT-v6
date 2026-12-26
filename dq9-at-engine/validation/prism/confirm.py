"""Positive colour evidence, separate from the palette rank. V2; not a proof."""
from collections import Counter

import cv2 as cv
import numpy as np

from .observer import hide


def pigments(b, g, r):
    """Per-pixel conjunctions (signed 8-bit channel differences in int16)."""
    return {
        'pink': (r-g > 49) & (abs(b-g) < 14) & (g > 80),
        'dark': g < 35,
        'purple': (b-g > 74) & (r-g > 24),
        'cyan': (b-r > 105) & (g-r > 36) & (b-g > 40),
        'red': (r-g > 112) & (r-b > 89) & (g < 90),
        'green': (g-r > 14) & (g-b > 39) & (g < 170),
        'brown': (r-g > 47) & (g-b > 11) & (b < 95) & (g < 121),
        'blue': (b-r > 44) & (g-r > 10) & (b-g >= 14),
        'gold': (r-g > 47) & (g-b > 39) & (b < 65) & (g >= 65),
    }


def support(b, g, r):
    n = {k: int(m.sum()) for k, m in pigments(b, g, r).items()}
    return supported_ids(n), n


def supported_ids(n):
    """The same V2 test, also usable on saved per-frame counts."""
    checks = {
        10: n['purple'] >= 24,
        22: n['cyan'] >= 10 or (n['blue'] >= 45 and n['dark'] < 10),
        51: n['pink'] >= 48 and n['dark'] < 12,
        78: n['red'] >= 24,
        88: n['blue'] >= 34 and n['gold'] >= 20 and n['dark'] < 12,
        147: n['red'] < 20 and ((n['brown'] >= 65 and n['dark'] >= 16)
                               or (n['brown'] >= 95 and n['green'] >= 25 and n['blue'] >= 18)),
    }
    return {k for k, yes in checks.items() if yes}


class Confirm:
    """Keep baseline outputs. Add a more selective proposal or abstain (empty)."""
    def __init__(self):
        self.recent = {}

    def step(self, frame, row):
        t = row['f']
        self.recent = {i: hist for i, hist in self.recent.items() if t-hist[-1][0] <= 18}
        if not row['spots']:
            return row
        b, g, r = cv.split(frame.astype(np.int16))
        mask = hide(b, g, r)
        for x, y, w, h in row['signs']:
            mask[max(0, y-2):y+2*h+2, max(0, x-2):x+w+2] = True
        for spot in row['spots']:
            x, y = spot['x'], spot['y']
            box = np.s_[max(0, y-15):y+16, max(0, x-15):x+16]
            valid = ~mask[box]
            seen, counts = support(*(a[box][valid] for a in (b, g, r)))
            history = self.recent.setdefault(spot['id'], [])
            history.append((t, seen))
            history[:] = [(f, ids) for f, ids in history if t-f <= 18]
            votes = Counter(s for _, ids in history for s in ids)
            # Withhold if the current palette and repeated local witness disagree.
            # IDs 145 and 256 have no specifically verified cue. Never let either
            # make a claim alone, or remove them from an already ambiguous set.
            agreed = {k for k in spot['raw'] if votes[k] >= 3}
            if spot['n'] < 4 or not agreed:
                agreed.clear()
            else:
                agreed.update({145, 256}.intersection(spot['raw']))
            spot.update(confirm=sorted(agreed), counts=counts)
        return row

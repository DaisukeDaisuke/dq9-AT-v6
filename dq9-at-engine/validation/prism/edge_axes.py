"""Choose numeric axes from the current and previous PRISM image, not AT votes."""
from dataclasses import replace

import cv2 as cv

from .dag_edge import BAND


# Match the same 19x19 footprint as the colour vote. The peak is not a foot.
RADIUS = 9
SEARCH = 36  # PRISM association radius at stride three is strictly below 37 px


def tracked_axis(now, before, match, limit, earlier=None):
    """Does the old position of this patch agree with the old colour peak?"""
    if abs(match-before) > RADIUS:
        return False
    if min(now, limit-now) >= BAND:
        # Do not immediately trust a peak coming around a clipped corner.
        return min(before, limit-before) >= BAND
    # A sudden outward jump followed by a rebound is not evidence of entry.
    inward = 1 if now < BAND else -1
    if earlier is not None and inward*(earlier-before) > RADIUS:
        return False
    # A peak pinned against the image boundary is not a numeric measurement.
    return min(now, limit-now) > RADIUS and min(inward*(now-before), inward*(now-match)) >= 3


class EdgeAxes:
    """One map's accepted fragments; never bridge a gap or use a later image."""
    def __init__(self, frames, spots):
        self.frames = frames
        self.spots = spots

    def previous(self, f, spot):
        matches = [s for s in self.spots.get(f, ())
                   if (s['id'], s['segment']) == (spot['id'], spot['segment'])]
        return matches[0] if len(matches) == 1 else None

    def measure(self, f, spot):
        old = self.previous(f-3, spot)
        if f < 3 or old is None:
            return dict(reason='no_previous')
        x, y = spot['x'], spot['y']
        r = RADIUS
        if min(x, 255-x, y, 191-y) < r:
            return dict(reason='cut_patch')
        patch = self.frames[f, y-r:y+r+1, x-r:x+r+1]
        if cv.meanStdDev(patch)[1].max() < 8:
            return dict(reason='flat')
        left, top = max(0, x-r-SEARCH), max(0, y-r-SEARCH)
        region = self.frames[f-3, top:y+r+SEARCH+1, left:x+r+SEARCH+1]
        scores = cv.matchTemplate(region, patch, cv.TM_CCOEFF_NORMED)
        _, best, _, (u, v) = cv.minMaxLoc(scores)
        # Suppress neighbours of the same maximum, not other matching parts.
        scores[max(0, v-4):v+5, max(0, u-4):u+5] = -1
        second = float(scores.max())
        px, py = left+u+r, top+v+r
        info = dict(match=[px, py], score=round(best, 4), runner_up=round(second, 4))
        if best < .8 or best-second < .1:
            return dict(info, reason='weak_or_ambiguous')
        earlier = self.previous(f-6, spot) or {}
        return dict(info, reason='matched', previous=[old['x'], old['y']],
                    x=tracked_axis(x, old['x'], px, 255, earlier.get('x')),
                    z=tracked_axis(y, old['y'], py, 191, earlier.get('y')))

    def select(self, f, spot, original, coarse):
        evidence = self.measure(f, spot)
        # Do not require a second detection for an axis whose entire anchor
        # interval is inside the image. Veto it if a confident match places
        # the part wholly outside the previous colour window on that axis.
        margin = (original.span[1]-original.span[0]) // 2

        def keep(axis, index, position, limit):
            if min(position, limit-position) >= max(BAND, margin):
                return (evidence['reason'] != 'matched' or
                        abs(evidence['match'][index]-evidence['previous'][index]) <= 2*RADIUS)
            return evidence.get(axis, False)

        x = keep('x', 0, spot['x'], 255)
        z = keep('z', 1, spot['y'], 191)
        xx = original.relative[:2] if x else coarse.relative[:2]
        zz = original.relative[2:] if z else coarse.relative[2:]
        # The X interval and its constraint on the shared camera go together.
        obs = replace(original, relative=xx+zz, span=original.span if x else ())
        mode = 'full' if x and z else 'x' if x else 'z' if z else 'coarse'
        return obs, mode, evidence

"""Conditional F05 position evidence; never change a species read or its deadline."""

from collections import defaultdict
from dataclasses import replace

import cv2 as cv
import numpy as np

from field import Unresolved
from field_slide import Edge, merge
from player.map_cues import touch
from .confirm import support
from .micro import FREE
from .observer import hide
from .seeded_passage import bits_of


def without(s, axis):
    """X includes the shared horizontal projection. Keep Z independent."""
    x = FREE[:2] if "x" in axis else s.relative[:2]
    z = FREE[2:] if "z" in axis else s.relative[2:]
    return replace(s, relative=x + z, span=() if "x" in axis else s.span)


def arrow_only(image, spots, origin=(128, 107)):
    """Which 31x31 pigment witnesses disappear without the fitted touch shaft?"""
    candidates = [s for s in spots if s["bound"] == [22]]
    if not candidates:
        return set()
    shaft = np.zeros(image.shape[:2], dtype=bool)
    if touch(image, shaft=shaft, origin=origin) is None:
        return set()
    channels = cv.split(image.astype(np.int16))
    valid = ~hide(*channels)
    result = set()
    for s in candidates:
        x, y = s["x"], s["y"]
        box = np.s_[max(0, y - 15) : y + 16, max(0, x - 15) : x + 16]
        if not (shaft[box] & valid[box]).any():
            continue
        before, _ = support(*(c[box][valid[box]] for c in channels))
        after, _ = support(*(c[box][valid[box] & ~shaft[box]] for c in channels))
        if 22 in before and 22 not in after:
            result.add((s["id"], s["segment"]))
    return result


class AxisRetry:
    """One conditional pass. Retry one axis of one track only on global failure.

    All viable explanations share the same left cut. Their edges, not just
    the marginal AT numbers, are retained for the next full measurement.
    """

    def __init__(self, frames, log, limit=24, *, origin=(128, 107)):
        self.origin = origin
        self.frames = frames
        self.log = log
        self.limit = limit

    def record(self, event):
        if len(self.log) >= self.limit:
            raise Unresolved("east_measurement_budget")
        self.log.append(event)

    def measure(self, f, spots, obs, options):
        if not spots:
            return options
        affected = arrow_only(self.frames[f], spots, self.origin)
        if not affected:
            return options
        tracks = {o.track for s, o in zip(spots, obs, strict=True) if (s["id"], s["segment"]) in affected}
        self.record(dict(f=f, reason="touch_shaft", tracks=sorted(tracks)))
        return {tuple(without(s, "xz") if s.track in tracks else s for s in case) for case in options}

    def retry(self, f, obs, options, advance, budget):
        if not obs:
            return {}
        event = dict(f=f, reason="empty_cut", alternatives=[])
        self.record(event)
        incoming = defaultdict(lambda: defaultdict(list))
        attempts = 0
        for o in obs:
            for axis in ("x", "z"):
                cases = {
                    tuple(without(s, axis) if s.track == o.track else s for s in case) for case in options
                }
                if cases == options:
                    continue
                attempts += len(cases)
                if attempts > budget:
                    raise Unresolved("observation_budget")
                rows = advance(cases)
                event["alternatives"].append(
                    dict(track=o.track, omit=axis, count=bits_of(rows).bit_count())
                )
                for lane, states in rows.items():
                    for state, parent in states.items():
                        incoming[lane][state].append(Edge(parent, parent.bits))
                    if len(incoming[lane]) > budget:
                        raise Unresolved("branch_budget")
        result = {
            lane: {state: merge(edges) for state, edges in states.items()}
            for lane, states in incoming.items()
        }
        event["count"] = bits_of(result).bit_count()
        return result

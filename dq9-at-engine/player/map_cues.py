"""Read an outdoor ROM-relative pin and touch direction at each captured sample.

No movement estimate, AT, enemy detections or supplied player coordinates.
Input screens are separate 256x192 BGR images.
"""
from dataclasses import dataclass
from math import atan2

import cv2 as cv
import numpy as np


@dataclass(frozen=True, slots=True)
class Cue:
    f: int
    pin: tuple | None  # signed pixel relative to the ROM world origin
    scroll: tuple | None
    angle: int | None


class PinReader:
    def __init__(self, assets, name):
        cfg = assets.configs[name]
        self.origin = cfg['origin']
        self.scale = cfg['scale']
        self.map = cv.cvtColor(assets.images[cfg['image']], cv.COLOR_RGB2GRAY)
        # Use the compact dark core and the brighter surround, independent
        # of the colour of the terrain. Even-sized icon, half-pixel centre.
        y, x = np.mgrid[:10, :10]-4.5
        radius = x*x+y*y
        self.kernel = np.where(radius < 9, 1., 0.).astype('f')
        self.kernel -= self.kernel.mean()

    def locate(self, top):
        gray = cv.cvtColor(top, cv.COLOR_BGR2GRAY)
        # Exclude the header, command panel and edge of a scrolling layer.
        crop = gray[26:158, 28:228]
        if min(self.map.shape[0]-crop.shape[0], self.map.shape[1]-crop.shape[1]) < 0:
            raise ValueError('unsupported map dimensions')
        _, score, _, (u, v) = cv.minMaxLoc(cv.matchTemplate(self.map, crop, cv.TM_CCOEFF_NORMED))
        if not score >= .78:
            return None, None
        dx, dz = u-28, v-26
        # Compare to the local ROM patch to reject permanently dark map art.
        # A moving pin can reach the left edge even though registration
        # uses an interior crop. Search the entire valid overlap.
        left, right = max(0, -dx), min(256, self.map.shape[1]-dx)
        top_y, bottom_y = max(18, -dz), min(170, self.map.shape[0]-dz)
        u, v = left+dx, top_y+dz
        dark = cv.subtract(self.map[v:bottom_y+dz, u:right+dx], gray[top_y:bottom_y, left:right])
        response = cv.filter2D(dark, cv.CV_32F, self.kernel)
        response[:6] = response[-6:] = 0
        response[:, :6] = response[:, -6:] = 0
        _, peak, _, (x, z) = cv.minMaxLoc(response)
        response[max(0,z-5):z+6, max(0,x-5):x+6] = 0
        if peak < 650 or response.max() > .8*peak:
            return None, (dx, dz)
        return (x+u-self.origin[0], z+v-self.origin[1]), (dx, dz)


def touch(bottom, *, shaft=None, origin=(128,107)):
    """Fit the cyan shaft; optionally mark just its accepted connected pixels."""
    ox, oz = origin
    left, top = max(0, ox-101), max(0, oz-95)
    b, g, r = cv.split(bottom[top:oz+83, left:ox+101].astype(np.int16))
    blue = ((b > 175) & (b-r > 104) & (g-r > 48) & (b-g > 20)).astype('uint8')
    count, labels, stats, _ = cv.connectedComponentsWithStats(blue)
    for i in sorted(range(1, count), key=lambda j: -stats[j, 4]):
        x, y, w, h, area = stats[i]
        if area < 32:
            break
        if max(w, h) < 10:
            continue
        rows, cols = np.nonzero(labels[y:y+h, x:x+w] == i)
        px, py = cols+x+left-ox, rows+y+top-oz
        points = np.column_stack((px, py)).astype('f')
        if np.min(np.sum(points**2, axis=1)) > 17**2:
            continue
        ax, az, cx, cz = cv.fitLine(points, cv.DIST_L2, 0, .01, .01).ravel()
        if np.std(points[:, 0]*az-points[:, 1]*ax) > 2.3:
            # Blue monsters sometimes join the same connected component.
            # Keep a supported shaft, not the long axis of their union.
            ax, az, cx, cz = cv.fitLine(points, cv.DIST_HUBER, 0, .01, .01).ravel()
            line = points[np.abs((points[:, 0]-cx)*az-(points[:, 1]-cz)*ax) < 3.2]
            if len(line) < 60 or abs(cx*az-cz*ax) > 16:
                continue
            points = line
            ax, az, _, _ = cv.fitLine(points, cv.DIST_L2, 0, .01, .01).ravel()
        s = points[:, 0]*ax+points[:, 1]*az
        if s.mean() < 0:
            ax, az, s = -ax, -az, -s
        if s.max() < 9 or s.min() < -20 or np.ptp(s) < 10:
            continue
        if np.max(np.diff(np.sort(s))) > 4:
            continue
        if shaft is not None:
            # A wing may touch the same component. Only flag the fitted line.
            line = np.abs((px-cx)*az-(py-cz)*ax) < 4
            shaft[py[line]+oz, px[line]+ox] = True
        return round(atan2(ax, az)*4096) % 0x6488
    return None


def read_cues(frames, indices, reader, *, origin=(128,107)):
    return [Cue(f, *reader.locate(frames[f, :, :256]), touch(frames[f, :, 256:], origin=origin))
            for f in indices]

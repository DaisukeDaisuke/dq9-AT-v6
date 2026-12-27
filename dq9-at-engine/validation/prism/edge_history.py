"""Optional delayed edge evidence. Image-only correspondence hypothesis.

Look back from a PRISM confirmation, never from a predicted species. A weak
colour alone does not create an actor. The result is a deadline, not a point
location or a count of births. Scope: a single continuous F05/F06 passage.
"""
import cv2 as cv
import numpy as np

from .confirm import pigments
from .observer import hide


class EdgeHistory:
    def __init__(self, frames, begin):
        self.frames = frames
        self.begin = begin

    @staticmethod
    def component(image, centre, species):
        b,g,r = cv.split(image.astype(np.int16))
        colours = pigments(b,g,r)
        # Low-contrast warm pixels can continue a pink patch in shadow, but
        # are not themselves a test for species 51. Do not use terrain gold.
        colours['warm'] = (r-g > 16) & (b-g > -7) & (r-b > 5)
        key = {10:'purple', 51:'warm', 88:'blue', 22:'cyan', 78:'red'}[species]
        mask = colours[key] & ~hide(b,g,r)
        merged = cv.morphologyEx(mask.astype(np.uint8), cv.MORPH_CLOSE, np.ones((3,3),np.uint8))
        _,_,stats,centres = cv.connectedComponentsWithStats(merged)
        plausible = []
        for (x,y,w,h,n), (u,v) in zip(stats[1:],centres[1:]):
            if n >= 24 and 4 <= w <= 44 and 4 <= h <= 44:
                if (u-centre[0])**2 + (v-centre[1])**2 <= 16**2:
                    plausible.append(((float(u),float(v)), min(x,y,256-x-w,192-y-h)))
        return plausible[0] if len(plausible)==1 else None

    def earlier(self, f, spot):
        if len(spot['bound'])!=1 or spot['bound'][0] not in (10,51,88,22,78):
            return None
        centre = spot['x'], spot['y']
        first = None
        for k in range(f, max(self.begin, f-45)-1, -3):
            match = self.component(self.frames[k], centre, spot['bound'][0])
            if match is None:
                break
            centre, distance = match
            if distance < 19 and k <= f-9:
                first = k
        return first

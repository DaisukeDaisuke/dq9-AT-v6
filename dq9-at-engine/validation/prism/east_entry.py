"""Identify the entrance, not the first visible world position."""

import cv2 as cv
import numpy as np

from field import Unresolved
from vision.titles import Titles


def landing(frames, first):
    """A transient cyan column down the centre, before the top map appears."""
    start = max(0, first - 75)
    b, g, r = np.moveaxis(frames[start:first, :88, 368:400].astype(np.int16), -1, 0)
    cyan = ((b > 120) & (b - r > 70) & (g - r > 65)).sum(axis=(1, 2))
    for i in range(1, len(cyan) - 10):
        if (
            cyan[i - 1] < 250
            and min(cyan[i : i + 3]) > 1500
            and cyan[i + 10] < 250
            and frames[start + i, :, :256].mean() < 12
        ):
            return start + i
    return None


def menu(frames, beam, font, destination):
    # A list item is not proof of selection. Require the landing effect and
    # independently confirmed F05, with a unique Zoom destination on that map.
    names = ("どこへ？", destination)
    templates = Titles(font, dict(enumerate(names))).templates
    for f in range(beam - 90, max(-1, beam - 300), -3):
        gray = cv.cvtColor(frames[f, :112, 256 + 142 : 256 + 220], cv.COLOR_BGR2GRAY).astype("f")
        if all(
            cv.matchTemplate(gray[y : y + 16], templates[name][0], cv.TM_CCOEFF_NORMED).max() > 0.86
            for name, y in zip(names, (8, 66))
        ):
            return f
    return None


def identify(survey, frames, first, town):
    entries = survey.assets.entries["F05"]
    beam = landing(frames, first)
    if beam is not None:
        zoom = [e for e in entries if e["source"] == "data/map/looladata.bin"]
        if len(zoom) != 1:
            raise Unresolved("ambiguous_zoom_destination")
        (entry,) = zoom
        choice = menu(frames, beam, survey.font, entry["name"])
        if choice is not None:
            return entry, dict(kind="zoom", menu=choice, landing=beam)
    elif town:
        (entry,) = (e for e in entries if e["source"] == "M03")
        return entry, dict(kind="walk")
    raise Unresolved("unconfirmed_east_entry")

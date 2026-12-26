"""Counterfactual per-table test of the ROM colour detector on revisit stills.

Each table gets the same images. No labels in the detector, no tracking, no
assumption that this table actually generated a visible monster.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np

from .audit import match
from .observer import detect, dictionary
from .palettes import GROUPS, read_colours, tables
from .review import refs
from .revisit import PASSES, passages
from .run import DEV, train_frames


def score(rom, enc, folder):
    db = tables(enc)
    pixels = read_colours(rom, set().union(*db.values()))
    marks = refs()
    cache = {}
    totals = defaultdict(Counter)
    for tag, zone, video in passages(folder):
        run = PASSES[tag[0]][0]
        if run not in cache:
            keys = tuple(k for k in DEV if k != run)
            cache[run] = dictionary(pixels, train_frames(folder, keys))
        for g in GROUPS[zone]:
            ids = sorted(set(db[g]))
            tab = np.stack([cache[run][i] for i in ids], axis=1)
            for f in range(15, len(video), 60):
                boxes = marks.get((tag, f), [])
                for edges in (False, True):
                    spots, _ = detect(video[f], f, tab, edges)
                    c = totals[g, edges]
                    if not boxes:
                        c['unmarked'] += 1
                        c['response'] += bool(spots)
                        continue
                    # Include even partial or out-of-table boxes in the spatial
                    # matching. Only afterwards select in-table targets to score.
                    matched = match([vars(s) for s in spots], boxes)
                    for i, (sid, *_) in enumerate(boxes):
                        if sid not in ids:
                            continue
                        c['eligible'] += 1
                        if i not in matched:
                            continue
                        c['localised'] += 1
                        votes = spots[matched.index(i)].votes
                        c['top'] += int(ids[votes.argmax()] == sid)
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('rom', 'enc', 'folder'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    cv.setNumThreads(1)
    for (g, edges), stats in sorted(score(args.rom, args.enc, args.folder).items()):
        print(g, 'edge' if edges else 'rgb', dict(stats))


if __name__ == '__main__':
    main()

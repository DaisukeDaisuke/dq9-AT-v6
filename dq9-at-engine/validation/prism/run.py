"""Reproduce calibration, discovery and holdout outputs; see README.md."""
import argparse
import json
from pathlib import Path
import time

import cv2 as cv
import numpy as np

from .observer import Observer, dictionary
from .palettes import read_colours, tables


DEV = {'SaCQ': 5337, 'Qi6': 5888, 'D-uw': 9044, 'xFM': 5169}
# Manual clip selection by TITLE ONLY, before lower-screen inspection. Units of 1/5s.
# E/W determine the union of all available ordinary tables, not a single group.
HOLD = {
    'A': ('E', 'SaCQ-5000', 26, 123),
    'B': ('E', 'Qi6-5545', 37, 123),
    'C': ('E', 'D-uw-8756', 43, 123),
    'D': ('E', 'xFM-4797', 26, 123),
    'E': ('E', 'Qi6-6818', 39, 75),
    'F': ('W', 'Qi6-6818', 123, 102),
    'G': ('W', 'D-uw-9658', 50, 5),
    'H': ('W', 'D-uw-9658', 65, 13),
}


def clip(folder, name):
    return np.memmap(folder/(name+'.bin'), 'uint8', 'r').reshape(-1, 192, 256, 3)


def train_frames(folder, keys):
    for zone in ('E', 'W'):
        for key in keys:
            yield from clip(folder, ('east-' if zone == 'E' else '')+key)[35:-40:10]


def windows(folder, hold):
    if hold:
        for tag, (zone, name, start, length) in HOLD.items():
            data = clip(folder/'blind', name)[6*start:6*(start+length)]
            if len(data) != length*6:
                raise ValueError(f'Short clip: {name}')
            yield tag, zone, data
    else:
        for zone in ('E', 'W'):
            for key in DEV:
                yield zone+key, zone, clip(folder, ('east-' if zone == 'E' else '')+key)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('rom', type=Path)
    p.add_argument('enc', type=Path)
    p.add_argument('folder', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--hold', action='store_true')
    p.add_argument('--no-edges', action='store_true')
    p.add_argument('--leave-run-out', action='store_true')
    args = p.parse_args()
    cv.setNumThreads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    db = tables(args.enc)
    pixels = read_colours(args.rom, set().union(*db.values()))
    cache = {}
    for tag, zone, data in windows(args.folder, args.hold):
        run = HOLD[tag][1].rsplit('-', 1)[0] if args.hold else tag[1:]
        keys = tuple(k for k in DEV if not args.leave_run_out or k != run)
        if keys not in cache:
            cache[keys] = dictionary(pixels, train_frames(args.folder, keys))
        obs = Observer(zone, db, cache[keys], edges=not args.no_edges)
        tic = time.perf_counter()
        with (args.out/(tag+'.jsonl')).open('w') as stream:
            for f in range(0, len(data), 3):
                print(json.dumps(obs.step(f, data[f]), separators=(',', ':')), file=stream)
        print(tag, zone, len(data)/30, round(time.perf_counter()-tic, 3))


if __name__ == '__main__':
    main()

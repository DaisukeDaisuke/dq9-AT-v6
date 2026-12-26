"""Second evaluation. Causal proposals on previously unused east/west passes."""
import argparse
import json
from pathlib import Path
import time

import cv2 as cv

from .binding import Binding
from .confirm import Confirm
from .observer import Observer, dictionary
from .palettes import read_colours, tables
from .run import DEV, clip, train_frames

# Clip start in source seconds, then the two title windows in 5 Hz samples.
PASSES = {
    'J': ('D-uw', 13551, 41, 75, 125, 103),
    'K': ('D-uw', 14421, 40, 74, 123, 103),
    'L': ('D-uw', 14865, 35, 76, 120, 102),
    'M': ('Qi6', 10837, 37, 74, 120, 102),
    'N': ('Qi6', 11695, 27, 76, 111, 103),
    'P': ('SaCQ', 10706, 28, 76, 112, 103),
    'Q': ('SaCQ', 6526, 26, 75, 110, 102),
    'R': ('xFM', 10862, 21, 76, 106, 102),
    'S': ('xFM', 10951, 23, 75, 107, 102),
    'T': ('xFM', 6819, 46, 74, 129, 103),
}


def passages(folder):
    for tag, (run, start, e, el, w, wl) in PASSES.items():
        data = clip(folder/'revisit', f'{run}-{start}')
        for zone, pos, length in [('E', e, el), ('W', w, wl)]:
            part = data[6*pos:6*(pos+length)]
            if len(part) != 6*length:
                raise ValueError(f'Short window: {tag}{zone}')
            yield tag+zone, zone, part


def bound_rows(path, tag):
    """Replay the causal link check on unmodified V2 output, without annotations."""
    length = PASSES[tag[0]][3 if tag.endswith('E') else 5]
    bind = Binding()
    with (path/(tag+'.jsonl')).open() as stream:
        for f, line in zip(range(0, 6*length, 3), stream, strict=True):
            row = json.loads(line)
            if row['f'] != f:
                raise ValueError(f'Unexpected frame number: {tag}, expected {f}')
            yield bind.step(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('rom', 'enc', 'folder', 'out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    db = tables(args.enc)
    pixels = read_colours(args.rom, set().union(*db.values()))
    cache = {}
    for tag, zone, data in passages(args.folder):
        run = PASSES[tag[0]][0]
        if run not in cache:
            keys = tuple(k for k in DEV if k != run)
            cache[run] = dictionary(pixels, train_frames(args.folder, keys))
        obs = Observer(zone, db, cache[run])
        test = Confirm()
        tic = time.perf_counter()
        with (args.out/(tag+'.jsonl')).open('w') as stream:
            for f in range(0, len(data), 3):
                row = test.step(data[f], obs.step(f, data[f]))
                print(json.dumps(row, separators=(',', ':')), file=stream)
        print(tag, len(data)/30, round(time.perf_counter()-tic, 3))


if __name__ == '__main__':
    main()

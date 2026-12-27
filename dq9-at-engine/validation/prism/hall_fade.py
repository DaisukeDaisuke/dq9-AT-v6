"""Estimate the first hall's fade levels from the lower screen, without enemy labels.

Only the phase modulo 33 matters to the number of opportunities under the
constant-33 continuation. A missing displayed step is a separate control.
"""
import argparse
from itertools import groupby
import json
from pathlib import Path
import subprocess

import numpy as np


# Whole-second anchors of the D04M01 -> D04M02 transitions in 40-real-route.
ANCHORS = {'SaCQBpX6PDA': 5375, 'Qi6UnPUTap8': 5926, '_xFMGe-sMAA': 5207,
           'D-uw5B9n3_8': 9083}


def observe(video, anchor):
    # Keep native frames, including one-frame steps lost by a 30 Hz cut.
    # All four sources are 60 or 60000/1001 fps. Indices are clip-local.
    cmd = ['ffmpeg', '-v', 'error', '-ss', str(anchor-2), '-threads', '3', '-i', str(video),
           '-t', '4', '-an', '-vf', 'crop=960:720:960:0,scale=256:192:flags=area',
           '-fps_mode', 'passthrough', '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-']
    frames = np.frombuffer(subprocess.check_output(cmd), np.uint8).reshape(-1, 192, 256, 3)
    if not 239 <= len(frames) <= 241:
        raise ValueError('unexpected frame rate')
    means = frames.mean(axis=(1, 2, 3))
    first = next(i for i in range(60, 180) if means[i] > 3 and max(means[i-20:i]) < 1)
    end = next(i for i in range(first, first+29) if means[i] >= .95*means[first+28])
    # Common RGB slope with intercept. Rounding is a hypothesis about the
    # captured register, not a calibrated inversion of the video transfer.
    ref = frames[end].astype(float)-means[end]
    slopes = [float(16*(ref*im).sum()/(ref*ref).sum()) for im in frames[first:end+1]]
    levels = [k for k, _ in groupby(map(round, slopes))]
    return dict(clip_start=anchor-2, first=first, end=end, means=means[first:end+1].tolist(),
                slopes=slopes, levels=levels)


def level(elapsed):
    # -16 -> 0 in int(15*16.667) ms. C++ truncates toward zero on apply.
    return 16+int(-16*max(0, 250-elapsed)/250)


def paths(levels, deltas=(33, 34, 50), *, missing=False):
    """Enumerate the six-step fade only. Each value is one distinct level.

    In the missing control allow exactly one unobserved intermediate
    step. Do not infer elapsed time from the count of repeated video frames.
    """
    rows = [(0, (), False)]
    for target in levels:
        following = []
        for elapsed, history, used in rows:
            prefixes = [()]
            if missing and history and not used:
                prefixes.extend((dt,) for dt in deltas if level(elapsed+dt) < target)
            for extra in prefixes:
                for dt in deltas:
                    total = elapsed+sum(extra)+dt
                    if level(total) == target:
                        following.append((total, history+extra+(dt,), used or bool(extra)))
        rows = following
    return sorted({history for _, history, used in rows if used == missing})


def opportunities(clock):
    return (3000-clock+32)//33 - (1000-clock+32)//33 + 1


def summarize(histories):
    # Queue head 3 still blocks generation on the update requesting the fade.
    # Assume no further blocking and true == effective. The displayed full
    # level does NOT imply control is already possible (e.g. 249 < 250).
    clocks = sorted({sum(ds[1:]) for ds in histories})
    return dict(paths=histories, clocks=clocks, counts=sorted({opportunities(c) for c in clocks}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('videos', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    result = {}
    for key, anchor in ANCHORS.items():
        video, = (v for v in args.videos.glob('*.mp4') if v.stem.endswith('['+key+']'))
        row = observe(video, anchor)
        levels = row['levels']
        row['base'] = summarize(paths(levels, (33, 50)))
        row['with34'] = summarize(paths(levels))
        row['one_hidden'] = summarize(paths(levels, (33, 50), missing=True))
        result[key] = row
        print(key, row['first'], row['end'], levels, {k: row[k]['clocks']
              for k in ('base', 'with34', 'one_hidden')})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()

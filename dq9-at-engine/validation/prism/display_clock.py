"""Optional eastern timing hypothesis from repeated 60 Hz screen images.

The ordinary cadence is left untouched outside sustained 3-frame runs.
A run does not identify an AT shift or certify a game update.
"""

from itertools import pairwise
import subprocess

import cv2 as cv
import numpy as np

from field import Unresolved


def schedule(changes, minimum=3):
    """changes[n] is mean absolute luma difference from picture n-1.

    Each 30 Hz observation f represents the pair (2f, 2f+1). After the
    initial edge of a run, assign exactly one 3-tick update to each pair
    containing an edge. No movement, draws or clock update on a duplicate.
    """
    edges = [i for i, d in enumerate(changes) if d >= 3]
    runs = []
    for a, b in pairwise(edges):
        if b - a == 3 and max(changes[a + 1 : b]) <= 0.25:
            if not runs or runs[-1][-1] != a:
                runs.append([a])
            runs[-1].append(b)
    result = {}
    for run in runs:
        if len(run) - 1 >= minimum:
            result.update(dict.fromkeys(range(run[0] // 2 + 1, run[-1] // 2 + 1), 0))
            result.update(dict.fromkeys((n // 2 for n in run[1:]), 3))
    return result


def read(video, start, first, last):
    # Decode from the same integer-second origin as auto_passage.decode.
    if first < 0 or last < first:
        raise Unresolved("invalid_east_clock_interval")
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        str(start),
        "-threads",
        "2",
        "-i",
        str(video),
        "-an",
        "-vf",
        "crop=iw/2:iw*3/8:iw/2:0,scale=256:192:flags=area,format=gray,fps=60,"
        f"trim=start_frame={2 * first}:end_frame={2 * last + 2}",
        "-f",
        "rawvideo",
        "-",
    ]
    data = subprocess.check_output(cmd)
    if len(data) != 2 * (last - first + 1) * 256 * 192:
        raise Unresolved("short_east_clock_clip")
    images = np.frombuffer(data, np.uint8).reshape(-1, 192, 256)
    changes = [0.0] + [cv.mean(cv.absdiff(a, b))[0] for a, b in pairwise(images)]
    return {first + f: k for f, k in schedule(changes).items()}

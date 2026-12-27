"""Retrospective field detections before three reviewed SaCQ metal battles.

The battle timestamps select clips, not spawn times. Ungated detections are
for diagnosing map failures only; neither list is an AT observation oracle.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
from time import monotonic

import cv2 as cv
import numpy as np

from live import Route
from monster_match import load_matcher
from rom.rom_assets import Assets
from run import resources
from shrine import Tape, species_mask
from vision.titles import load_font
from .route_video import RIGHT_EDGE
from .seeded_passage import RUNS, SEEDS


def review(video, end, route, matcher, allowed):
    begin = monotonic()
    start = end-30
    cmd = ['ffmpeg', '-v', 'error', '-threads', '1', '-ss', str(start), '-i', str(video),
           '-t', '30', '-an', '-vf', 'crop=1920:720:0:0,scale=512:192:flags=area,fps=5',
           '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-']
    frames = np.frombuffer(subprocess.check_output(cmd), np.uint8).reshape(150,192,512,3)
    maps = Counter()
    hits = []
    for i, frame in enumerate(frames):
        top, bottom = frame[:, :256], frame[:, 256:]
        name, _ = route.locate(top, bottom, right_edge=RIGHT_EDGE)
        maps[name or 'unknown'] += 1
        # The same title also occurs in the small room. Do not relax the
        # normal gate; retain the title-only result for a separate comparison.
        if not route.title or 'D04M02' not in route.title['keys']:
            continue
        for h in matcher.locate(bottom, allowed):
            if h['species'] == 3:
                hits.append(dict(pts=start+i/5, hall=name=='D04M02', foot=h['foot'], score=h['score']))
    return dict(start=start, reviewed_battle=end, maps=maps, metal=hits,
                seconds=round(monotonic()-begin, 3))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('rom', 'video', 'bank', 'out'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    video_id = RUNS['SaCQ']
    if not args.video.stem.endswith('['+video_id+']'):
        p.error('wrong recording for reviewed times')
    cv.setNumThreads(1)
    route = Route(Assets(args.rom), load_font(args.rom))
    matcher = load_matcher(args.bank)
    _, (group,) = resources(args.rom, [7402])[7402]
    allowed = [sp for sp,w in group['entries'] if w]
    rows = [review(args.video, t, route, matcher, allowed) for t in (5594,5668,5823)]
    # Illustration only: a window of B, not inferred entry or current AT.
    tape = Tape(SEEDS[video_id], 60000)
    mask = species_mask(tape, group, 3)
    result = dict(video=video_id, group=group, example_B=[1,60000],
                  compatible_B=(mask >> 1).bit_count(), rows=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()

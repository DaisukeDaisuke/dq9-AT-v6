"""Cheap whole-recording prefilter. A title hit is not a map entry or AT reset."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile
from time import monotonic

import cv2 as cv
import numpy as np

from rom.rom_assets import Assets
from vision.titles import Titles, load_font
from .route_video import RIGHT_EDGE


def bands(video, fps=None):
    # Keep the decoded PTS, not frame_number * nominal GOP length. Only the
    # 18-row title band leaves ffmpeg. Dense mode trades decoding for recall.
    cmd = ['ffmpeg', '-hide_banner', '-threads', '4']
    if fps is None:
        cmd += ['-skip_frame', 'nokey']
    vf = (f'fps={fps},' if fps is not None else '') + (
        'crop=iw/2:iw*3/8:0:0,scale=256:192:flags=area,crop=256:18:0:0,showinfo')
    cmd += ['-i', str(video), '-an', '-vf', vf, '-fps_mode', 'passthrough',
            '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-']
    with tempfile.TemporaryFile() as log, tempfile.TemporaryFile() as raw:
        subprocess.run(cmd, stdout=raw, stderr=log, check=True)
        log.seek(0)
        times = [float(m[1]) for line in log if (m := re.search(rb'\bpts_time:(\S+)',line))]
        if not times or raw.tell() != len(times)*18*256*3:
            raise ValueError('missing frame or timestamp')
        raw.seek(0)
        for pts in times:
            yield pts, np.frombuffer(raw.read(18*256*3),np.uint8).reshape(18,256,3)


def visits(samples, font, names, targets, gap):
    # The fast prefilter can only nominate. The full vocabulary must agree
    # (a town name may be part of a longer field name). Keep ambiguous keys.
    full = Titles(font, names)
    fast = full if targets == names.keys() else Titles(font, {k:names[k] for k in targets})
    if not fast.templates:
        raise ValueError('no readable map title for targets')
    rows = []
    count = 0
    for count,(pts,band) in enumerate(samples,1):
        if fast is not full and not next(fast.scores(band, right_edge=RIGHT_EDGE),None):
            continue
        match = full.read(band, right_edge=RIGHT_EDGE)
        if not match or not targets.intersection(match['keys']):
            continue
        if not rows or rows[-1]['keys'] != match['keys'] or pts-rows[-1]['last'] > gap:
            rows.append(dict(first=pts, title=match['title'], keys=match['keys'], hits=0))
        rows[-1].update(last=pts, hits=rows[-1]['hits']+1)
    return dict(samples=count, visits=rows)


def index(rom, video, targets, fps=None):
    t = monotonic()
    assets = Assets(rom)
    if targets is None:
        targets = list(assets.names)
    unknown = set(targets)-assets.names.keys()
    if unknown or not targets or (fps is not None and not 0 < fps <= 30):
        raise ValueError(f'invalid selection: {unknown}, fps={fps}')
    data = visits(bands(video,fps), load_font(rom), assets.names, set(targets),
                  13 if fps is None else 2/fps)
    return dict(video=video.name, bytes=video.stat().st_size, targets=sorted(set(targets)),
                fps=fps, seconds=round(monotonic()-t,3), **data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('rom','video','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--maps',nargs='+',help='optional ROM key filter; default: all titles')
    p.add_argument('--fps',type=float,help='sample at this rate instead of key pictures')
    args = p.parse_args()
    cv.setNumThreads(1)
    data = index(args.rom,args.video,args.maps,args.fps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    print(data['samples'],len(data['visits']),data['seconds'])


if __name__ == '__main__':
    main()

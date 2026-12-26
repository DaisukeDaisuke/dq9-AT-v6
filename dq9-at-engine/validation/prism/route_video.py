"""Seed-independent lower bounds on one reviewed recording. No AT tape.

Read the actual video and ROM. Verify the map titles at reviewed cuts; enemy
counts and the distinction between inside and outside are manual evidence.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from map_load import MapLoads
from vision.titles import Titles, load_font


RIGHT_EDGE = (242, 250)
VIDEO = 'SaCQBpX6PDA'
REVIEW = Path(__file__).with_name('SaCQ_route.txt')


def samples(video, end):
    # Same key picture numbering as the original survey. Do not infer PTS by
    # multiplying a picture number by the nominal six-second key interval.
    cmd = ['ffmpeg', '-hide_banner', '-skip_frame', 'nokey', '-threads', '4',
           '-i', str(video), '-t', str(end), '-an', '-vf',
           'crop=1920:720:0:0,scale=512:192:flags=area,showinfo',
           '-fps_mode', 'passthrough', '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-']
    with tempfile.TemporaryFile() as log:
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log) as proc:
            images = []
            while buf := proc.stdout.read(192*512*3):
                image = np.frombuffer(buf, np.uint8).reshape(192, 512, 3)
                images.append(image[:18, :256].copy())
            if proc.wait():
                raise RuntimeError('video decode failed')
        log.seek(0)
        pts = [float(x) for x in re.findall(rb'pts_time:(\S+)', log.read())]
    if len(pts) < len(images) or not images:
        raise ValueError('missing decoded timestamps')
    return list(zip(pts[:len(images)], images, strict=True))  # showinfo can see one extra frame


def measure(rom, frames, end, *, prefix=False):
    maps = MapLoads(rom)
    titles = Titles(load_font(rom), {r['key']: r['name'] for r in maps.maps.values()})
    matches = [titles.read(band, right_edge=RIGHT_EDGE) for _, band in frames]
    # Unreadable pictures never establish a new entry. Keep all keys for
    # duplicate map names, including those not used in the reviewed ledger.
    changes = []
    for i, match in enumerate(matches):
        if match and (not changes or changes[-1]['title'] != match['title']):
            changes.append(dict(keyframe=i, pts=frames[i][0], **match))
    last = -1
    prev = set()
    births = boxes = extra = 0
    rows = []
    for line in REVIEW.read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        number, label, count, reason = line.split(maxsplit=3)
        i = int(number)
        if i >= len(frames) or frames[i][0] >= end:
            if prefix:
                break
            raise ValueError(f'missing review sample {i}')
        pts, _ = frames[i]
        if i <= last:
            raise ValueError('non-increasing evidence')
        last = i
        if label == '-':
            prev = set()
            continue
        keys = label.split(',')
        match = matches[i]
        if not match or not set(keys) <= set(match['keys']) or prev.intersection(keys):
            raise ValueError((line, match))
        prev = set(keys)
        # The first Wollo load is already part of the initial AT. At other
        # entries take the minimum over possible maps BEFORE accumulating.
        if rows:
            loads = [maps.load(k) for k in keys]
            container = min(maps.maps[str(maps.zones[k])]['containers'] for k in keys)
            total = min(min(load.draws) for load in loads)
            boxes += container
            extra += total - container
        births += int(count)
        rows.append(dict(keyframe=i, pts=pts, maps=keys, title=match['title'], reason=reason,
                         simultaneous=int(count), births=births, birth_only=2*births,
                         with_containers=2*births+boxes, with_loads=2*births+boxes+extra))
    return dict(origin=VIDEO+'-new-game', before=end, certified=False, rows=rows,
                samples=len(frames), titles_read=sum(m is not None for m in matches),
                title_changes=changes)


def check_passages(rom, folder):
    """Short 5 Hz surveys: only the clip time is given, never a map ID."""
    from live import Route
    from rom.rom_assets import Assets
    from .run import DEV

    reader = Route(Assets(rom), load_font(rom))
    results = {}
    for run, west in DEV.items():
        video, = folder.glob('*'+run+'*.mp4')
        start = west-4
        cmd = ['ffmpeg', '-v', 'error', '-ss', str(start), '-threads', '2', '-i', str(video),
               '-an', '-t', '44', '-vf', 'crop=1920:720:0:0,scale=512:192:flags=area,fps=5',
               '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-']
        images = np.frombuffer(subprocess.check_output(cmd), np.uint8).reshape(220, 192, 512, 3)
        changes = []
        for i, frame in enumerate(images):
            key, _ = reader.locate(frame[:, :256], frame[:, 256:], right_edge=RIGHT_EDGE)
            if key not in (None, 'dark') and (not changes or changes[-1]['map'] != key):
                changes.append(dict(pts=start+i/5, map=key, title=reader.title['title']))
        results[run] = changes
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('rom', type=Path)
    p.add_argument('video', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--check-passages', action='store_true', help='also survey all four local recordings')
    args = p.parse_args()
    if f'[{VIDEO}]' not in args.video.name:
        p.error('review applies only to '+VIDEO)
    end = 10727.9  # west passage P, before the 15-sample pre-roll
    report = measure(args.rom, samples(args.video, end), end)
    if args.check_passages:
        report['passages'] = check_passages(args.rom, args.video.parent)
        print(report['passages'])
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    for i in (203, 881, 889, 1088, 1090, 1787):
        print(next(row for row in report['rows'] if row['keyframe'] == i))


if __name__ == '__main__':
    main()

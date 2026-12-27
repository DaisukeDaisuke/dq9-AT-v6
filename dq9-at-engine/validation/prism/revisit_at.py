"""Fixed offline west-only check on the pre-existing PRISM revisit cuts.

Not an unseen-video split or an AT accuracy test. No east prior, later
shrine observation, manual wing or prior solution is passed to the DAG.
"""
import argparse
import json
from pathlib import Path
import subprocess
from time import monotonic

import cv2 as cv
import numpy as np

from field import Unresolved
from field_slide import Slide, Support
from map_load import MapLoads
from player.map_cues import PinReader, read_cues
from player.movement import Motion
from reaction import load_behaviours
from run import resources
from shrine import Tape
from .first_walk import Survey
from .pin_passage import leg
from .revisit import PASSES
from .seeded_passage import RUNS, SEEDS


WINDOW = 60000


def decode(video, start):
    cmd = ['ffmpeg', '-v', 'error', '-ss', str(start), '-threads', '2', '-i', str(video),
           '-t', '46', '-an', '-vf', 'crop=1920:720:0:0,scale=512:192:flags=area,fps=30',
           '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-']
    data = subprocess.check_output(cmd)
    if len(data) != 46*30*192*512*3:
        raise Unresolved('short_decode')
    return np.frombuffer(data, np.uint8).reshape(-1, 192, 512, 3)


def check(row, survey, maps, rules, box, folder):
    key, start, *_ = PASSES[row['tag']]
    if key not in RUNS:
        raise Unresolved('no_supplied_seed')
    video_id = RUNS[key]
    video, = [p for p in folder.glob('*.mp4') if p.stem.endswith('['+video_id+']')]
    frames = decode(video, start)
    transitions, fields = survey.read(key, frames, read_player=False)
    row.update(video=video_id, start=start, transitions=transitions)
    names = [k for k, _ in transitions]
    if 'F06' not in names or names.index('F06') == 0 or names[names.index('F06')-1] != 'F05':
        raise Unresolved('no_east_to_west')
    samples = fields['F06']
    first = begin = samples[0].f
    end = first+540
    if samples[-1].f < end:
        raise Unresolved('short_west')
    while begin > max(0, first-10) and frames[begin-1, :, 256:].mean() > 95:
        begin -= 1
    cues = read_cues(frames, range(begin, end+1), PinReader(survey.assets, 'F06'))
    if not any(c.pin for c in cues):
        raise Unresolved('no_rom_pin')
    spots = {s.f: s.spots for s in samples if s.spots and s.f <= end}
    row.update(first=first, end=end, observed_frames=len(spots))
    if not spots:
        raise Unresolved('no_sights')
    entry, = (e for e in survey.assets.entries['F06'] if e['source'] == 'F05')
    model = Slide(Tape(SEEDS[video_id], WINDOW+20000), *maps, rules,
                  motion=Motion(survey.assets), budget=16384)
    t = monotonic()
    opts = argparse.Namespace(width=8, beam=48, anchor=48)
    _, report, _ = leg(opts, model, cues, spots, survey.assets, 'F06', entry,
                       Support((1 << WINDOW)-1), box)
    row.update(status=report['status'], solve_seconds=round(monotonic()-t, 3),
               cuts=[(c['f'], c['count'], len(c['lanes'])) for c in report['cuts']],
               current=report['cuts'][-1]['values'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('rom', 'enc', 'videos', 'dev', 'out'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    cv.setNumThreads(1)
    begin = monotonic()
    survey = Survey(args.rom, args.enc, args.dev)
    maps = resources(args.rom, [20006])[20006]
    rules = load_behaviours(args.rom)
    box = MapLoads(args.rom).walk_edges['F06>D04']['exit_box_q12']
    rows = []
    result = dict(window=[0, WINDOW-1], offline=True, certified=False, rows=rows,
                  setup_seconds=round(monotonic()-begin, 3))
    for tag in PASSES:
        row = dict(tag=tag)
        t = monotonic()
        try:
            check(row, survey, maps, rules, box, args.videos)
        except Unresolved as exc:
            row.update(status='UNRESOLVED', reason=str(exc))
        row['seconds'] = round(monotonic()-t, 3)
        rows.append(row)
        print(tag, row['status'], row.get('reason') or row['cuts'][-1], row['seconds'], flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()

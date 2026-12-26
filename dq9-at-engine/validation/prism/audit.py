"""Independent, offline scoring. Never imported by the observer."""
from collections import Counter, defaultdict
from itertools import product
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from .palettes import tables, GROUPS
from .run import HOLD, windows


def labels():
    result = {}
    for line in Path(__file__).with_name('reference.txt').read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        name, *boxes = line.split()
        tag, f = name[0], 30*int(name[1:])+15
        if (tag, f) in result or f >= 6*HOLD[tag][3]:
            raise ValueError(name)
        result[tag, f] = [tuple(map(int, box.split(':'))) for box in boxes]
    return result


def match(spots, refs):
    # Few detections: prefer the most one-to-one matches, then shortest distance.
    opts = []
    for s in spots:
        valid = [(-1, 0)]
        for i, (_, x, y, w, h) in enumerate(refs):
            dx, dy = abs(s['x']-x), abs(s['y']-y)
            if dx <= w+4 and dy <= h+4:
                valid.append((i, dx**2+dy**2))
        opts.append(valid)
    choices = []
    for combo in product(*opts):
        hits = [i for i, _ in combo if i >= 0]
        if len(set(hits)) == len(hits):
            choices.append((-len(hits), sum(d for _, d in combo), [i for i, _ in combo]))
    return min(choices)[2]


def load(path, tag):
    frames = [json.loads(row) for row in (path/(tag+'.jsonl')).read_text().splitlines()]
    if tag in HOLD and [s['f'] for s in frames] != list(range(0, HOLD[tag][3]*6, 3)):
        raise ValueError(tag)
    return frames


def sampled(path, used, verbose):
    ref = labels()
    summary = Counter()
    for tag in HOLD:
        totals = Counter()
        for row in load(path, tag):
            f = row['f']
            if f % 30 != 15:
                continue
            targets = ref.get((tag, f), [])
            spots = [s for s in row['spots'] if not used or s['use']]
            matches = match(spots, targets)
            totals['frames'] += 1
            totals['empty'] += not targets
            totals['on_empty'] += bool(spots) and not targets
            totals['known'] += sum(i[0] != 0 for i in targets)
            totals['partial'] += sum(i[0] == 0 for i in targets)
            totals['out'] += len(spots)
            for s, i in zip(spots, matches):
                if i < 0:
                    totals['extra'] += 1
                    if verbose:
                        print('extra', tag, f, s)
                elif not targets[i][0]:
                    totals['on_partial'] += 1
                else:
                    sid = targets[i][0]
                    totals['hit'] += 1
                    totals['top_correct'] += s['top'] == sid
                    totals['raw_contains'] += sid in s['raw']
                    totals['contains'] += sid in s['keep']
                    totals['singleton_correct'] += [sid] == s['keep']
                    if verbose and sid not in s['keep']:
                        print('not retained', tag, f, sid, s)
            if verbose:
                for j, rect in enumerate(targets):
                    if rect[0] and j not in matches:
                        print('miss', tag, f, rect[0])
        summary.update(totals)
        if verbose:
            print(tag, dict(totals))
    print('use' if used else 'spot', dict(summary))
    return summary


def fragments(path, tag):
    tr = defaultdict(list)
    for row in load(path, tag):
        for s in row['spots']:
            tr[s['id']].append((row['f'], s))
    for key, track in tr.items():
        at = next((j for j, (_, s) in enumerate(track) if s['use']), None)
        if at is not None:
            yield key, track, at


def sheet(path, folder, hold):
    for tag, _, video in windows(folder, hold):
        lines = []
        for key, segment, j in fragments(path, tag):
            out = []
            for p in [0, j, len(segment)//2, 3*len(segment)//4, -1]:
                f, s = segment[p]
                a = cv.copyMakeBorder(video[f], 52, 52, 52, 52, cv.BORDER_CONSTANT)
                tile = a[s['y']:s['y']+104, s['x']:s['x']+104].copy()
                cv.putText(tile, f'{tag}/{key} f{f}', (1, 101), 0, .36, (255, 255, 255))
                out.append(tile)
            lines.append(np.hstack(out))
        if lines:
            cv.imwrite(str(path/(tag+'.png')), np.vstack(lines))
        print(tag, len(lines))


def ranges(row, species):
    """Species guard on the 15-bit draw, NOT an absolute AT window."""
    raw = np.arange(32768)
    pos = np.trunc(len(row)*((raw-1)/32767.)).astype(int)
    selected = np.isin(np.asarray(row)[pos], list(species))
    flips = np.flatnonzero(np.diff(np.r_[False, selected, False]))
    return flips.reshape(-1, 2).tolist()


def audit_fragments(path, enc, reference):
    truth = {}
    for line in reference.read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        tag, *marks = line.split()
        for pair in marks:
            key, sid = map(int, pair.split(':'))
            truth[tag, key] = sid
    db = tables(enc)
    totals = Counter()
    for tag, (zone, *_) in HOLD.items():
        for key, track, j in fragments(path, tag):
            sid = truth.pop((tag, key))
            f, s = track[j]
            top, raw, keep = s['top'], s['raw'], s['keep']
            print(tag, key, f, sid, top, raw, keep, end=' ')
            if sid <= 0:
                totals['other'] += 1
                print('non-enemy or uncertain')
                continue
            totals['visible'] += 1
            totals['top'] += top == sid
            totals['raw_contains'] += sid in raw
            totals['contains'] += sid in keep
            totals['singleton_correct'] += keep == [sid]
            totals['narrowed'] += len(keep) < len(raw)
            totals['later_conflict'] += any(a['use'] and sid not in a['keep'] for _, a in track[j+1:])
            for g in GROUPS[zone]:
                if sid not in db[g]:
                    continue  # evaluation only, not a filter in the observer
                bounds = ranges(db[g], keep)
                print(f'{g}:{bounds}', end=' ')
                totals['pairs'] += 1
                for mode, chosen in [('top', [top]), ('raw', raw), ('keep', keep)]:
                    totals[mode+'_values'] += sum(h-l for l, h in ranges(db[g], chosen))
                    totals[mode+'_dropped'] += sid not in chosen
            print()
    if truth:
        raise ValueError(truth)
    print('fragment review', dict(totals))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('outputs', type=Path)
    p.add_argument('--sheet', type=Path, metavar='CLIPS')
    p.add_argument('--dev', action='store_true')
    p.add_argument('--verbose', action='store_true')
    p.add_argument('--review', type=Path, metavar='ENC_JSON')
    args = p.parse_args()
    if args.sheet:
        sheet(args.outputs, args.sheet, not args.dev)
        return
    for used in (False, True):
        sampled(args.outputs, used, args.verbose)
    if args.review:
        audit_fragments(args.outputs, args.review, Path(__file__).with_name('fragments.txt'))


if __name__ == '__main__':
    main()

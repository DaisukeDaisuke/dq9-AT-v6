"""Offline review of revisits. Does not feed labels to observer or pick the actual group."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np

from .audit import match, ranges
from .palettes import GROUPS, tables
from .revisit import PASSES, bound_rows, passages

TAGS = [k+z for k in PASSES for z in 'EW']


def refs():
    out = {}
    for line in Path(__file__).with_name('revisit_reference.txt').read_text().splitlines():
        if line and not line.startswith('#'):
            tag, i, *marks = line.split()
            f = 15+60*int(i)
            if (tag, f) in out or f >= 6*PASSES[tag[0]][3 if tag.endswith('E') else 5]:
                raise ValueError(line)
            out[tag, f] = [tuple(map(int, m.split(':'))) for m in marks]
    return out


def tracks(path, tag):
    hist = defaultdict(list)
    for row in bound_rows(path, tag):
        for s in row['spots']:
            hist[s['id']].append((row['f'], s))
    for key, tr in hist.items():
        before = [(f, s) for f, s in tr if s['use']]
        after = [(f, s) for f, s in tr if s['confirm']]
        if before or after:
            yield key, tr, before, after


def sheet(path, folder):
    for tag, _, v in passages(folder):
        lines = []
        for key, tr, before, after in tracks(path, tag):
            tiles = []
            for f, a in [(before or after)[0], (after or before)[0], tr[len(tr)//2], tr[-1]]:
                y, x = a['y'], a['x']
                padded = cv.copyMakeBorder(v[f], 48, 48, 48, 48, cv.BORDER_CONSTANT)
                tile = padded[y:y+96, x:x+96].copy()
                cv.putText(tile, f'{tag}/{key} {f}', (0, 92), 0, .36, (255, 255, 255))
                tiles.append(tile)
            lines.append(np.hstack(tiles))
        if lines:
            cv.imwrite(str(path/f'{tag}.png'), np.vstack(lines))
        print(tag, len(lines))


def sampled(path, mode, verbose=False):
    marks = refs()
    totals = Counter()
    by_class = defaultdict(Counter)
    for tag in TAGS:
        local = Counter()
        for row in bound_rows(path, tag):
            f = row['f']
            if f % 60 != 15:
                continue
            boxes = marks.get((tag, f), [])
            chosen = [s for s in row['spots'] if (s['use'] if mode == 'keep' else s[mode])]
            hits = match(chosen, boxes)
            local['frames'] += 1
            local['empty'] += not boxes
            local['on_empty'] += bool(chosen) and not boxes
            local['out'] += len(chosen)
            for i, (sid, *_) in enumerate(boxes):
                if not sid:
                    local['fragment'] += 1
                    continue
                local['known'] += 1
                by_class[sid]['known'] += 1
                if i in hits:
                    keep = chosen[hits.index(i)][mode]
                    local['hit'] += 1
                    by_class[sid]['hit'] += 1
                    local['contained'] += sid in keep
                    by_class[sid]['contained'] += sid in keep
                    local['exact'] += keep == [sid]
                    if verbose and sid not in keep:
                        print('excluded', tag, f, sid, keep)
            local['extra'] += hits.count(-1)
            local['partial'] += sum(i >= 0 and boxes[i][0] == 0 for i in hits)
            if verbose:
                for s, i in zip(chosen, hits):
                    if i < 0:
                        print('extra', tag, f, s['id'], s['x'], s['y'], s[mode])
        totals.update(local)
        if verbose:
            print(tag, mode, dict(local))
    print(mode, 'samples', dict(totals))
    print(mode, 'by species', {k: dict(v) for k, v in sorted(by_class.items())})
    return totals


def union_size(db, zone, candidates):
    # Diagnostic marginal only. An actual solver must intersect on each history.
    union = np.zeros(32768, dtype=bool)
    for g in GROUPS[zone]:
        for lo, hi in ranges(db[g], candidates):
            union[lo:hi] = True
    return int(union.sum())


def fragments(path, db, mode, verbose=False):
    labels = {}
    for line in Path(__file__).with_name('revisit_fragments.txt').read_text().splitlines():
        if line and not line.startswith('#'):
            tag, *pairs = line.split()
            for p in pairs:
                key, sid = map(int, p.split(':'))
                labels[tag, key] = sid
    totals = Counter()
    delays = []
    informative_delays = []
    for tag in TAGS:
        selected = []
        for k, tr, before, after in tracks(path, tag):
            initial = labels.pop((tag, k))
            # Two visible ID switches in the crop audit; score the actual image,
            # not what the tracking algorithm assumes about its local id.
            switch = {('PE', 6): 228, ('RE', 3): 234}.get((tag, k), float('inf'))
            chosen = before if mode == 'keep' else [(j, s) for j, s in after if s[mode]]
            totals['reviewed'] += 1
            if not chosen:
                totals['withheld_visible' if initial > 0 else 'withheld_other'] += 1
                if initial > 0:
                    totals['values_with_abstention'] += 32768
                continue
            f, spot = chosen[0]
            ids = spot[mode]
            ref = initial if f < switch else 78
            selected.append(f'{k}@{f}={ids}/{ref}')
            if ref <= 0:
                totals['other'] += 1
                continue
            totals['visible'] += 1
            totals['contained'] += ref in ids
            totals['exact'] += ids == [ref]
            bad = [(j, s[mode]) for j, s in chosen if (initial if j < switch else 78) not in s[mode]]
            totals['conflict_any'] += bool(bad)
            width = union_size(db, tag[1], ids)
            totals['union_values'] += width
            totals['values_with_abstention'] += width
            totals['all_raw'] += width == 32768
            totals['outputs'] += len(chosen)
            totals['conflicting_outputs'] += len(bad)
            if mode == 'bound':
                # Only count refinements in the initial segment, never re-label its first frame.
                for j, s in chosen:
                    if s['segment'] != f or not set(s[mode]) < set(ids):
                        continue
                    totals['later_subset'] += 1
                    if width == 32768 and union_size(db, tag[1], s[mode]) < width:
                        informative_delays.append((j-f)/30)
                    break
            delays.append((f-tr[0][0])/30)
            if verbose and bad:
                print('conflict', tag, k, ref, bad[:3])
        if verbose:
            print(tag, mode, *selected)
    if labels:
        raise ValueError(labels)
    print(mode, 'first per fragment', dict(totals), 'delay in clip seconds min/median/max',
          np.percentile(delays, [0, 50, 100]))
    if informative_delays:
        print('full to informative', len(informative_delays), 'additional seconds min/median/max',
              np.percentile(informative_delays, [0, 50, 100]))
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--sheet', type=Path)
    p.add_argument('--review', type=Path)
    p.add_argument('--verbose', action='store_true')
    args = p.parse_args()
    if args.sheet:
        sheet(args.out, args.sheet)
        return
    for mode in ('keep', 'confirm', 'bound'):
        sampled(args.out, mode, args.verbose)
        if args.review:
            fragments(args.out, tables(args.review), mode, args.verbose)


if __name__ == '__main__':
    main()

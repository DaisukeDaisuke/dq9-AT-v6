"""Summarize live JSONL without feeding future observations back to the engine."""
import argparse
from collections import Counter, defaultdict
from itertools import groupby
import json
from pathlib import Path

import numpy as np


def report(rows):
    print('samples',len(rows),'maps',Counter(r['map'] for r in rows))
    for name,group in groupby(rows,key=lambda r:r['map']):
        span = list(group)
        print('map',name,round(span[0]['pts'],3),round(span[-1]['pts'],3),len(span))
    for name in ('F05','F06','D04M02'):
        sub = [r for r in rows if r['map']==name]
        if not sub:
            continue
        print(name,'marker samples',sum(r['player_xz'] is not None for r in sub),'ms: median p95 max')
        for k in ('match_ms','work_ms'):
            print(k,np.percentile([r[k] for r in sub],[50,95,100]).round(2))
        if 'map_text' in sub[0]:
            print('titles',Counter(r['map_text']['title'] for r in sub if r['map_text']))
    tracks = defaultdict(list)
    for r in rows:
        for h in r['objects']:
            tracks[h['track']].append((r['pts'],h))
    print('track species samples first last first_box last_box peak')
    for k,track in tracks.items():
        t,h = track[0]
        u,last = track[-1]
        print(k,h['species'],len(track),round(t,3),round(u,3),h['xywh'],last['xywh'],
              max(o['score'] for _,o in track))
    for r in rows:
        if r.get('shrine_sightings'):
            present = [(h['track'],h['species']) for h in r['objects'] if h['track'] in r['shrine_sightings']]
            print('sighting',round(r['pts'],3),present,'player_xz',r['player_xz'])
        if r['at'] or r['shrine']:
            print(round(r['pts'],3),r['map'],r['at'] or r['shrine'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('log',type=Path)
    args = p.parse_args()
    with args.log.open(encoding='utf-8') as f:
        report([json.loads(line) for line in f])

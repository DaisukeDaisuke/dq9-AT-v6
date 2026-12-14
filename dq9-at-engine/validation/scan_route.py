"""Screen ROM field encounters for manual review. Never count tracks as births."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from live import Tracks
from monster_match import frames,load_matcher
from rom.rom_assets import nitro,script
from rta_birth_relation import read_groups
from vision.titles import Titles,load_font


# File seconds bracketing field titles found by six-second keyframe survey.
# Gaps are explicitly uncredited, not assumptions of zero consumption.
WINDOWS = [(1195,1268),(1430,1465),(1545,1720),(1874,1890),(2194,2232),
           (2300,2330),(2584,2770),(2872,2905),(3465,3545),(3555,3605),
           (4282,4307),(4371,4432)]


def setup(rom):
    data = rom.read_bytes()
    fs = nitro(data)
    enc = data[slice(*fs['data/prm/encfld.bin'])]
    maps = data[slice(*fs['data/map/maplist9.bin'])]
    names = {v[4]:v[2] for op,v in script(maps) if op==103 and v[0]}
    table = defaultdict(set)
    for op,v in script(maps):
        if op==103 and v[0] in (20001,20002,20003,20004,20005,20006,20038,7102,7103,7104,7301,7302,7303,7304,7305):
            table[v[2]].update(s for g in read_groups(enc,v[0]) for s,w in g['entries'] if w)
    return Titles(load_font(rom),names),table


def scan(rom,video,bank,out,windows):
    out.mkdir(exist_ok=True,parents=True)
    titles,table = setup(rom)
    matcher = load_matcher(bank)
    tracks = Tracks(.5)
    previous = None
    for start,end in windows:
        last = -1
        tracks.active.clear()
        for t,(top,image) in frames(video,start,end-start):
            if t-last<.2-1e-6:
                continue
            last = t
            title = (titles.read(top) or {}).get('title')
            if title!=previous:
                tracks.active.clear()
                previous = title
            hits = matcher.locate(image,table[title]) if title in table else []
            tracks.assign(t,hits)
            if title in table:
                path = out/f'{round(t*60)}.png'
                if not cv2.imwrite(str(path),image):
                    raise OSError(path)
            print(json.dumps(dict(pts=t,title=title,objects=hits),ensure_ascii=False),flush=True)


def contact(folder,interval):
    """Review every interval, including detectors' negative frames."""
    tiles = []
    for path in sorted(folder.glob('[0-9]*.png'),key=lambda p:int(p.stem)):
        frame = int(path.stem)
        if frame%interval:
            continue
        tile = cv2.resize(cv2.imread(str(path)),(160,120),interpolation=cv2.INTER_AREA)
        cv2.putText(tile,str(round(frame/60,1)),(1,116),0,.4,(255,255,255))
        tiles.append(tile)
    for i in range(0,len(tiles),48):
        batch = tiles[i:i+48]
        while len(batch)%6:
            batch.append(np.zeros_like(batch[0]))
        sheet = np.vstack([np.hstack(batch[j:j+6]) for j in range(0,len(batch),6)])
        cv2.imwrite(str(folder/f'review{i//48}.png'),sheet)


def gallery(log,folder,minimum):
    tracks = defaultdict(list)
    for line in log.read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        for hit in row['objects']:
            tracks[hit['track']].append((row['pts'],hit))
    tiles = []
    for k,track in tracks.items():
        if len(track)<minimum:
            continue
        t,hit = max(track,key=lambda r:r[1]['score'])
        x,y,w,h = hit['xywh']
        frame = cv2.imread(str(folder/f'{round(t*60)}.png'))
        cv2.rectangle(frame,(x-2,y-2),(x+w+1,y+h+1),(0,255,255),1)
        label = f"{k}: {t:.1f} id={hit['species']} n={len(track)}"
        print(label,hit['xywh'],round(track[0][0],2),round(track[-1][0],2))
        tile = cv2.copyMakeBorder(frame,18,0,0,0,cv2.BORDER_CONSTANT)
        cv2.putText(tile,label,(1,14),0,.49,(255,255,255))
        tiles.append(tile)
    for i in range(0,len(tiles),20):
        batch = tiles[i:i+20]
        while len(batch)%4:
            batch.append(np.zeros_like(batch[0]))
        sheet = np.vstack([np.hstack(batch[j:j+4]) for j in range(0,len(batch),4)])
        cv2.imwrite(str(folder/f'sheet{i//20}.png'),sheet)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--gallery',type=Path,metavar='JSONL')
    p.add_argument('--contact',type=int,metavar='FRAME_INTERVAL')
    p.add_argument('--minimum',type=int,default=2)
    p.add_argument('--rom',type=Path)
    p.add_argument('--video')
    p.add_argument('--bank')
    p.add_argument('--window',nargs=2,type=float,action='append')
    args = p.parse_args()
    if args.contact:
        contact(args.folder,args.contact)
    elif args.gallery:
        gallery(args.gallery,args.folder,args.minimum)
    elif args.rom and args.video and args.bank:
        scan(args.rom,args.video,args.bank,args.folder,args.window or WINDOWS)
    else:
        p.error('provide --gallery or --rom --video --bank')

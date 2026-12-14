"""Inspect one or more source seconds; saved previews are disposable, not templates.

Run from the engine as python -m validation.inspect_rom VIDEO BANK --rom ROM 4767 4774.5
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from live import Route, encounter_species
from run import resources
from monster_match import load_matcher, screens
from rom.rom_assets import Assets
from vision.rom_match import level, proposals
from vision.titles import load_font


def inspect(route, matcher, allowed, image, count):
    top,lower = screens(image)
    name,_ = route.locate(top,lower)
    print(name,route.title)
    preview = np.hstack((top,lower))
    if name not in allowed:
        return preview
    hits = matcher.locate(lower,allowed[name])
    for hit in hits:
        print('accepted',hit)
        x,y,w,h = hit['xywh']
        cv2.rectangle(preview,(256+x,y),(255+x+w,y+h-1),(0,255,255),1)
    lower = level(lower)
    boxes = list(dict.fromkeys(proposals(lower)))
    if boxes:
        idx,scores,parts = matcher.compare(lower,boxes,allowed[name])
        print('score view xywh edge texture hue size_penalty')
        for j in np.argsort(-scores.max(axis=0))[:count]:
            i = scores[:,j].argmax()
            print(round(float(scores[i,j]),4),matcher.keys[idx[i]],boxes[j],
                  *(round(float(a[i,j]),3) for a in parts))
    return preview


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('video')
    p.add_argument('bank')
    p.add_argument('seconds',nargs='+',type=float)
    p.add_argument('--rom',required=True,type=Path)
    p.add_argument('--top',type=int,default=5)
    p.add_argument('--preview',type=Path)
    args = p.parse_args()
    matcher = load_matcher(args.bank)
    route = Route(Assets(args.rom),load_font(args.rom))
    maps = resources(args.rom,[20005,20006,7402])
    allowed = encounter_species(maps)
    cap = cv2.VideoCapture(args.video)
    previews = []
    try:
        for t in args.seconds:
            if not cap.set(cv2.CAP_PROP_POS_MSEC,1000*t):
                raise ValueError('need seekable footage')
            ok,image = cap.read()
            if not ok:
                raise ValueError(f'missing frame: {t}')
            print('pts',cap.get(cv2.CAP_PROP_POS_MSEC)/1000)
            previews.append(inspect(route,matcher,allowed,image,args.top))
    finally:
        cap.release()
    if args.preview and not cv2.imwrite(str(args.preview),np.vstack(previews)):
        raise OSError(args.preview)


if __name__ == '__main__':
    main()

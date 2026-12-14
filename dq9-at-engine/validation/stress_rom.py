"""Paired, deterministic additional shadow/fog stress on the manual samples.

Use a seekable recording. Map registration is done once, on the unmodified
upper screen. The lower screen is transformed before proposals and matching.
"""
from collections import Counter
import argparse
from pathlib import Path

import cv2
import numpy as np

from live import Route, encounter_species
from monster_match import load_matcher, screens
from rom.rom_assets import Assets
from run import resources
from validation.check_shrine import BOXES as SHRINE, NEGATIVE
from validation.check_templates import BOXES as FIELD, iou
from vision.titles import load_font


def conditions(image):
    yield 'original',image
    x = np.arange(256,dtype=np.float32)
    gain = .65 + .1*np.cos(x/35)
    yield 'shade',np.rint(image*gain[None,:,None]).astype(np.uint8)
    yield 'fog',np.rint(image*.65 + np.array([154,136,115])*.35).astype(np.uint8)


def check(video,matcher,route,allowed,details=False):
    cap = cv2.VideoCapture(video)
    stats = Counter()
    field = {t:(10,*box) for t,box in FIELD.items()}
    try:
        for zone,labels,negative in [('F06',field,(4727,4728,4731,4732,4736,4737,4738)),
                                     ('D04M02',SHRINE,NEGATIVE)]:
            for t in sorted([*labels,*negative]):
                if not cap.set(cv2.CAP_PROP_POS_MSEC,1000*t):
                    raise ValueError('recording must be seekable')
                ok,frame = cap.read()
                if not ok or abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-t)>.02:
                    raise ValueError(f'cannot seek to {t}')
                top,image = screens(frame)
                name,_ = route.locate(top,image)
                for style,lower in conditions(image):
                    hits = matcher.locate(lower,allowed[name]) if name in allowed else []
                    positives = [h for h in hits if h['species'] is not None]
                    if t in labels:
                        sid,*box = labels[t]
                        found = next((h for h in positives if h['species']==sid and iou(h['xywh'],box)>=.3),None)
                        stats[zone,style,'tp' if found else 'fn'] += 1
                        if found:
                            positives.remove(found)
                        elif details:
                            print('miss',style,t,sid)
                    if details and positives:
                        print('extra',style,t,positives)
                    stats[zone,style,'fp'] += len(positives)
                    stats[zone,style,'unknown'] += len(hits)-sum(h['species'] is not None for h in hits)
    finally:
        cap.release()
    return stats


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('video')
    p.add_argument('bank')
    p.add_argument('--rom',required=True,type=Path)
    p.add_argument('--details',action='store_true')
    args = p.parse_args()
    route = Route(Assets(args.rom),load_font(args.rom))
    allowed = encounter_species(resources(args.rom,[20005,20006,7402]))
    stats = check(args.video,load_matcher(args.bank),route,allowed,args.details)
    for zone,style in sorted({k[:2] for k in stats}):
        print(zone,style,{k:stats[zone,style,k] for k in ('tp','fn','fp','unknown')})

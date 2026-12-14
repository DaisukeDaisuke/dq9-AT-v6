"""Standalone 256x192 monster locator. Dependency: numpy + opencv, no AT or ROM."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np


def screens(image):
    h, w = image.shape[:2]
    if 3*w == 8*h:
        pass
    elif 9*w == 16*h:  # two DS screens above the stream overlay
        image = image[:3*w//8]
    else:
        raise ValueError('expected side-by-side DS or 16:9 stream with DS at top')
    pair = cv2.resize(image, (512, 192), interpolation=cv2.INTER_AREA)
    return pair[:, :256], pair[:, 256:]


def build(video, spec, dest):
    cap = cv2.VideoCapture(str(video))
    patches = {}
    try:
        for i, item in enumerate(json.loads(Path(spec).read_text(encoding='utf-8'))):
            if not cap.set(cv2.CAP_PROP_POS_MSEC, item['time']*1000):
                raise ValueError('reference must be seekable')
            ok, image = cap.read()
            if not ok:
                raise ValueError('reference frame unavailable')
            x,y,w,h = item['xywh']
            if min(x,y) < 0 or min(w,h) < 8 or x+w > 256 or y+h > 192:
                raise ValueError('invalid template bounds')
            patches[f"{item['species']}_{i}"] = screens(image)[1][y:y+h,x:x+w].copy()
    finally:
        cap.release()
    if not patches:
        raise ValueError('empty template bank')
    np.savez_compressed(dest, **patches)


def features(bgr):
    # Opponent channels suppress the moving green field; retain the cap, flame,
    # pink body or blue wings. These are NOT general monster segmentation rules.
    b,g,r = cv2.split(bgr)
    return cv2.merge((cv2.subtract(b,g), cv2.subtract(r,g)))


class Matcher:
    def __init__(self, patches, scales=(.72,1.,1.24), threshold=.76):
        self.templates = []
        self.threshold = threshold
        for key, patch in patches.items():
            species = int(key.split('_')[0])
            for s in scales:
                w,h = (max(4,round(n*s/2)) for n in patch.shape[1::-1])
                f = features(cv2.resize(patch, (w,h), interpolation=cv2.INTER_AREA))
                channel = int(np.argmax(f.sum(axis=(0,1))))
                anchor = f[:,:,channel].copy()
                if anchor.max() < 20:
                    continue
                self.templates.append((species, channel, anchor, f.astype(np.float32),
                                       cv2.norm(f, cv2.NORM_L2)))
        if not self.templates:
            raise ValueError('no usable templates')

    def locate(self, lower, allowed=None):
        if lower.shape != (192,256,3):
            raise ValueError('expected one DS screen, 256x192 BGR')
        feat = features(cv2.resize(lower,(128,96),interpolation=cv2.INTER_AREA))
        planes = cv2.split(feat)
        candidates = []
        for species, channel, anchor, template, norm in self.templates:
            if allowed is not None and species not in allowed:
                continue
            h,w = anchor.shape
            scores = cv2.matchTemplate(planes[channel], anchor, cv2.TM_CCORR_NORMED)
            for _ in range(4):
                _, score, _, (x,y) = cv2.minMaxLoc(scores)
                if score < self.threshold - .08:
                    break
                scores[max(0,y-h//2):y+h//2+1,max(0,x-w//2):x+w//2+1] = 0
                crop = feat[y:y+h,x:x+w]
                # Two-colour agreement penalizes both missing and excess foreground.
                error = cv2.norm(crop.astype(np.float32),template,cv2.NORM_L2)
                similarity = 1 - error**2 / (norm**2 + cv2.norm(crop,cv2.NORM_L2)**2)
                if similarity >= self.threshold:
                    if species == 51:
                        # The party's brown hair also gives R>G; require pink.
                        patch = lower[2*y:2*(y+h),2*x:2*(x+w)]
                        pink = (patch[:,:,0]>90) & (cv2.subtract(patch[:,:,2],patch[:,:,1])>35)
                        if pink.mean() < .07:
                            continue
                    candidates.append((similarity,species,2*x,2*y,2*w,2*h))
        keep = []
        for score,species,x,y,w,h in sorted(candidates, reverse=True):
            for hit in keep:
                u,v,a,b = hit['xywh']
                overlap = max(0,min(x+w,u+a)-max(x,u))*max(0,min(y+h,v+b)-max(y,v))
                if overlap > .32*min(a*b,w*h):
                    if species != hit['species'] and score >= hit['score']-.06:
                        hit['species'] = None
                    break
            else:
                keep.append(dict(xywh=[x,y,w,h], foot=[x+w//2,y+h],
                                 species=species, score=round(score,4)))
        return keep


def load_matcher(path, threshold=None):
    with np.load(path) as bank:
        options = {} if threshold is None else {'threshold':threshold}
        if 'views' in bank:
            from vision.rom_match import RomMatcher
            return RomMatcher(bank,**options)
        return Matcher(bank,**options)


def frames(source, start=0., seconds=None, paced=False):
    """Camera index, stream URL, recorded video, or '-' for 512x192 bgr24 stdin."""
    camera = source.isdecimal()
    cap = None if source == '-' else cv2.VideoCapture(int(source) if camera else source)
    is_file = not camera and source != '-' and Path(source).is_file()
    try:
        if cap is not None and not cap.isOpened():
            raise OSError('cannot open input')
        if start and (not is_file or not cap.set(cv2.CAP_PROP_POS_MSEC, start*1000)):
            raise ValueError('--start requires a seekable recording')
        if camera:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        begin = time.monotonic()
        while True:
            if cap is None:
                raw = sys.stdin.buffer.read(512*192*3)
                if not raw:
                    break
                if len(raw) != 512*192*3:
                    raise EOFError('partial bgr24 frame')
                image = np.frombuffer(raw,np.uint8).reshape(192,512,3)
            else:
                ok,image = cap.read()
                if not ok:
                    break
            pts = cap.get(cv2.CAP_PROP_POS_MSEC)/1000 if is_file else time.monotonic()-begin
            if seconds is not None and pts >= start+seconds:
                break
            if is_file and paced:
                time.sleep(max(0., begin+pts-start-time.monotonic()))
            yield pts, screens(image)
    finally:
        if cap is not None:
            cap.release()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source')
    p.add_argument('bank')
    p.add_argument('--start',type=float,default=0.)
    p.add_argument('--seconds',type=float)
    p.add_argument('--paced',action='store_true')
    p.add_argument('--threshold',type=float,help='default: .65 ROM bank, .76 crop bank')
    return p


if __name__ == '__main__':
    p = parser()
    p.add_argument('--build',type=Path,metavar='TEMPLATE_SPEC')
    args = p.parse_args()
    if args.build:
        build(args.source,args.build,args.bank)
    else:
        matcher = load_matcher(args.bank,args.threshold)
        for pts, (_,bottom) in frames(args.source,args.start,args.seconds,args.paced):
            t = time.perf_counter()
            hits = matcher.locate(bottom)
            print(json.dumps(dict(pts=pts,objects=hits,match_ms=round((time.perf_counter()-t)*1000,3))), flush=True)

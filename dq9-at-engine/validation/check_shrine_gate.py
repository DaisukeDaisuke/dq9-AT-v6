"""Diagnostic only: isolate route registration from D04M02 matching on new frames.

No AT query, no tracker. Compare default, wider map search, and matching with
manually supplied map. The last two are NOT production observations.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import live
from monster_match import frames, load_matcher
from vision.rom_match import level, proposals
from rom.rom_assets import Assets
from run import resources
from validation.check_approach_boxes import POST, check
from validation.check_templates import iou
from vision.titles import load_font


def audit(rom, video, bank, log):
    assets = Assets(rom)
    font = load_font(rom)
    default = live.Route(assets,font)
    wider_pad = (160,160)
    with patch.object(live,'SHRINE_PAD',wider_pad):
        wider = live.Route(assets,font)
    allowed = live.encounter_species(resources(rom,[7402]))['D04M02']
    matcher = load_matcher(bank)
    positive = {start+j:(sp,box) for sp,start,boxes in POST for j,box in enumerate(boxes)}
    gates, stages = Counter(), Counter()
    samples = {'default':[], 'wider':[], 'given':[]}
    # 70 pre-labelled times. Compare to the full live log at identical PTS.
    for i,(t,(top,bottom)) in enumerate(frames(str(video),4832,70)):
        if i%60 != 20:
            continue
        k = i//60
        ref = log[k*15+5]
        if abs(t-ref['pts'])>1e-6:
            raise ValueError('sample time mismatch')
        name,_ = default.locate(top,bottom)
        with patch.object(live,'SHRINE_PAD',wider_pad):
            extended,_ = wider.locate(top,bottom)
        objects = matcher.locate(bottom,allowed)
        if k in positive:
            gates[bool(default.title),name,extended] += 1
            sp,box = positive[k]
            x,y,w,h = box
            cropped = x==0 or y==0 or x+w==256 or y+h==192
            # Geometric ceiling before score/competition. The enhanced pass
            # only returns small grey candidates, not other species.
            candidates = list(proposals(bottom))
            if matcher.small_gray[matcher.species==sp].all():
                candidates.extend(proposals(level(bottom)))
            proposed = any(iou(p,box)>=.3 for p in candidates)
            hit = any(h['species']==sp and iou(h['xywh'],box)>=.3 for h in objects)
            assert not hit or proposed
            stages[cropped, 'hit' if hit else 'rejected' if proposed else 'no box'] += 1
        for key,zone in [('default',name),('wider',extended),('given','D04M02')]:
            hits = objects if zone=='D04M02' else []
            if key=='default':
                if name!=ref['map'] or [(h['xywh'],h['species']) for h in hits] != [
                        (h['xywh'],h['species']) for h in ref['objects']]:
                    raise AssertionError(f'live mismatch at {t}')
            samples[key].append(dict(pts=t,objects=[dict(h,track=None) for h in hits]))
    print('positive frames (title, default, wider)',gates)
    print('given map (touches edge, stage)',stages)
    for name,rows in samples.items():
        scores = check(rows,post=True)
        print(name,'TP',dict(scores['tp']),'FN',dict(scores['fn']),'extra',scores['extra'],
              'unknown',scores['unknown'],'detected runs',scores['detected_runs'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('rom','video','bank','log'):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    with args.log.open() as f:
        audit(args.rom,args.video,args.bank,list(map(json.loads,f)))

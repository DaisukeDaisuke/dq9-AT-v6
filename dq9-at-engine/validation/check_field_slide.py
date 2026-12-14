"""Offline differential replay of all active cuts, including rejected paths.

Decode arrows again and read only detector/marker records. Compare the whole
joint relation to the slower explicit-offset kernel, not just AT counts.
"""
import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

from consumers import ordinary_profiles
from field import Model
from field_slide import Slide, read_offsets
from live import Online
from monster_match import frames
from player.approach import direction, route
from player.movement import Motion
from reaction import load_behaviours
from rom.rom_assets import Assets
from run import resources


def expand(rows, model):
    """Restore entry-relative read positions; erase ONLY validated pins."""
    result = defaultdict(int)
    for f,node in rows.items():
        births = tuple(a.born for a in f.actors)
        for (y,*ages),mask in read_offsets(node,births,include_entry=True).items():
            actors = []
            for a,d in zip(f.actors,ages):
                if a.seen and not a.tracks:
                    if mask & ~(model.species[a.group,a.seen]<<d):
                        raise AssertionError('invalid implicit behaviour read')
                    a = replace(a,seen=0)
                actors.append(replace(a,b=y-d))
            result[replace(f,y=y,actors=tuple(actors))] |= mask
    return dict(result)


class CheckedSlide(Slide):
    checks = 0

    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        # Offline reference only. Do not raise the live solver's budget.
        self.explicit = Model(*args,**dict(kw,budget=100000))

    def join(self, parents, ticks, xyz, sightings):
        rows,prior = super().join(parents,ticks,xyz,sightings)
        expected,_ = self.explicit.join(expand(parents,self),ticks,xyz,sightings)
        if expected!=expand(rows,self):
            raise AssertionError(('joint Y/B/AT mismatch',ticks[-1].pts if ticks else None,sightings))
        CheckedSlide.checks += 1
        return rows,prior


def audit(rom,video,config,records):
    assets = Assets(rom)
    session = Online(resources(rom,[20005,20006,7402]),config,load_behaviours(rom),
                     motion=Motion(assets),entries=route(rom,assets),
                     profiles=ordinary_profiles(rom,config['clocked']['sweep']['spring']))
    start = records[0]['pts']
    source = frames(str(video),start,records[-1]['pts']-start+1)
    last = None
    try:
        for record in records:
            now,name = record['pts'],record['map']
            if name=='D04':
                break
            for pts,(_,bottom) in source:
                session.clocked.cue(pts,direction(bottom))
                if pts>=now-1e-6:
                    if abs(pts-now)>1e-6:
                        raise ValueError('unequal video sample times')
                    break
            else:
                raise ValueError('short video')
            report = session.observe(name,now,record['player_xz'],record['objects'])
            if session.blocked:
                raise AssertionError((now,report))
            if report:
                last = now
                print(round(now,3),'joins',CheckedSlide.checks,'Z',report['entry_supported'],
                      'A',report['count'],'states',report['branches'],flush=True)
    finally:
        source.close()
    if last is None or session.zone!='F06' or not CheckedSlide.checks:
        raise ValueError('missing F06 comparison')
    print('equal through',last,'joins',CheckedSlide.checks)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('rom','video','scenario','records'):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    with args.records.open() as stream, patch('approach.Slide',CheckedSlide):
        audit(args.rom,args.video,json.loads(args.scenario.read_text()),list(map(json.loads,stream)))

"""Verify saved AT updates, then ablate simultaneous boxes at the SAME times.

Does not rerun detection, choose a winning hypothesis or change track timing.
"""
import argparse
import json
from pathlib import Path

from consumers import pickup_schedule
from live import Online
from reaction import load_behaviours
from run import resources


def replay(rom, config, rows):
    maps = resources(rom,[20005,20006,7402])
    rules = load_behaviours(rom)
    events = pickup_schedule(rom,config['pickup']) if 'pickup' in config else ()
    sessions = [Online(maps,config,rules,events) for _ in range(2)]
    print('pts boxes full_status full_count single_status single_count intersection')
    for row in rows:
        pts = row['pts']
        args = row['map'],pts,row['player_xz']
        # Normalize tuple boxes to their JSON representation.
        full = json.loads(json.dumps(sessions[0].observe(*args,row['objects'])))
        saved = row['at']
        if (full is None)!=(saved is None) or (full and any(saved[k]!=v for k,v in full.items())):
            raise AssertionError(f'AT replay mismatch at {pts}')
        # Isolate information from concurrent boxes, not the effect of
        # selecting another frame. Re-trigger exactly once on the same frame.
        visible = [o for o in row['objects'] if o['samples']>=2 and o['species'] is not None]
        single = []
        if full and visible:
            best = max(visible,key=lambda o:o['score'])
            single = [dict(best,new_configuration=True)]
        reduced = sessions[1].observe(*args,single)
        if full:
            common = (sessions[0].bits & sessions[1].bits).bit_count() if (
                full['status']=='conditional' and reduced and reduced['status']=='conditional') else None
            print(round(pts,3),len(visible),full['status'],full.get('count'),
                  (reduced or {}).get('status'),(reduced or {}).get('count'),common)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('rom','scenario','log'):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    with args.log.open(encoding='utf-8') as f:
        replay(args.rom,json.loads(args.scenario.read_text(encoding='utf-8')),map(json.loads,f))

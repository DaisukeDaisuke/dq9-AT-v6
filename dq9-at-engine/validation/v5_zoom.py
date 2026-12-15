"""Separate spell, wing, old-zone activity, and landing loads in the v5 oracle."""
import argparse
from collections import Counter
import json
from pathlib import Path

from map_load import Atlas
from validation.v5_loads import events, GENERATION, STAGE, tape


# Both menu paths call SetZoneEntry at the same LR. Distinguish the earlier
# SpendMP call from item consumption, not by time or by landing coordinates.
MENU = {(0x02049170,0x021668f0):'zoom', (0x0215bbac,0x021668ac):'wing'}
SET = (0x0200fb58,0x021669ac)


def inspect(root):
    db = Atlas()
    draws,index = tape(root)
    choice = pending = start = end = None
    for c in events(root,'calls'):
        site = c['target'],c['lr']
        if site in MENU:
            choice = dict(method=MENU[site],source=c['zone'],action_frame=c['frame'],
                          action=index[c['at']])
        elif site == SET:
            if pending or not choice:
                raise ValueError('unpaired warp')
            dest, = [i for i,d in db.zoom.items()
                     if d['zone']==c['zone'] and d['xyz_q12']==c['landing']]
            pending = dict(**choice, destination=int(dest), key=db.zoom[dest]['key'],
                           set_frame=c['frame'],selected=index[c['at']])
            choice = None
        elif pending and site == STAGE and c['stage']==0:
            if c['zone'] != db.zoom[str(pending['destination'])]['zone'] or start:
                raise ValueError('unexpected landing zone')
            start = c
        elif start and site == STAGE and c['stage']==9:
            end = c
        elif end and site == GENERATION and c['zone']==start['zone']:
            a,b = pending['action'],pending['selected']
            x,y,z = (index[r['at']] for r in (start,end,c))
            if not a<=b<=x<=y<=z:
                raise ValueError('out of order warp trace')
            predicted = db.zoom_load(pending['destination'])
            yield dict(**pending, load_frame=start['frame'], end_frame=end['frame'],
                       generation_frame=c['frame'], menu_draws=b-a,
                       departure_draws=x-b, departure_lr=Counter(f'0x{lr:08x}' for lr in draws[b:x]),
                       landing_draws=y-x, post_load_draws=z-y, total=z-a,
                       static_landing=predicted.draws, fits=y-x in predicted.draws)
            pending = start = end = None
    if pending or choice:
        raise ValueError('incomplete warp')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    rows = list(inspect(p.parse_args().root))
    print(json.dumps(rows,indent=2))
    if not rows or not all(r['fits'] for r in rows):
        raise SystemExit('missing or inconsistent Zoom trace')

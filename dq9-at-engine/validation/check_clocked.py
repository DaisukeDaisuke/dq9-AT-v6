"""Replay only raw video cues and detector outputs, with an extra empty cut each second."""
import argparse
import json
from pathlib import Path

from consumers import ordinary_profiles
from live import Online
from monster_match import frames
from player.approach import direction, route
from player.movement import Motion
from reaction import load_behaviours
from rom.rom_assets import Assets
from run import resources, union
from shrine import numbers


def snapshot(session):
    return [(l.walk.path,l.walk.index,l.walk.xyz,l.walk.home,l.sweep,l.rows)
            for l in session.clocked.lanes]


def audit(rom, video, config, records):
    assets = Assets(rom)
    maps = resources(rom,[20005,20006,7402])
    rules = load_behaviours(rom)
    extra = dict(motion=Motion(assets),entries=route(rom,assets),
                 profiles=ordinary_profiles(rom,config['clocked']['sweep']['spring']))
    normal,split = [Online(maps,config,rules,**extra) for _ in range(2)]
    # Offline comparison only: stop at the last cut being compared. A later
    # empty solve would test a longer (potentially over-budget) horizon.
    last_cut = max(i for i,r in enumerate(records) if r['map'] in ('F05','F06')
                   and any(o.get('new_configuration') for o in r['objects']))
    start = records[0]['pts']
    source = frames(str(video),start,records[-1]['pts']-start+1)
    cuts = checks = 0
    last = start
    for index,record in enumerate(records):
        name,now = record['map'],record['pts']
        if name=='D04':
            break
        for pts,(_,bottom) in source:
            goal = direction(bottom)
            for session in (normal,split):
                session.clocked.cue(pts,goal)
            if pts>=now-1e-6:
                if abs(pts-now)>1e-6:
                    raise ValueError('unequal video sample times')
                break
        else:
            raise ValueError('short video')
        if index>last_cut:
            # Separate countercheck on subsequent frames, never fed back into
            # the counts at the last configuration. Stop at a contradiction.
            split.clocked.cfg = dict(split.clocked.cfg,continuations=True)
            report = split.observe(name,now,record['player_xz'],record['objects'])
            if report:
                print('later',round(now,3),report['status'],report.get('count'))
                if split.blocked:
                    break
            continue
        a,b = [s.observe(name,now,record['player_xz'],record['objects']) for s in (normal,split)]
        if a or b:
            if not a or not b or a['status']!='conditional' or b['status']!='conditional':
                raise ValueError((now,a,b))
            if normal.bits!=split.bits or snapshot(normal)!=snapshot(split):
                raise AssertionError(f'changed physical support at {now}')
            checks += 1
            reads = [union(int(r['current_hex'],16)>>r['d'][i] for r in a['reads'])
                     for i in range(len(a['tracks']))]
            print(round(now,3),'A',a['count'],'B',[(list(numbers(m)) if m.bit_count()<=12 else m.bit_count())
                                                  for m in reads],flush=True)
        elif name in ('F05','F06') and now-last>=1 and split.clocked.sample:
            split.clocked.solve([])
            cuts += 1
            last = now
    source.close()
    if not checks or not cuts:
        raise AssertionError('no clocked evidence to compare')
    print('equal cuts',checks,'extra boundaries',cuts)
    print('surviving paths',sorted({(l.walk.path.yaw_offset,l.walk.path.phase,l.walk.path.start_ms,
                                     l.walk.path.profile,l.sweep.window_start) for l in normal.clocked.lanes}))
    print('active leases',sorted({tuple((normal.clocked.model.nodes[a.birth]['id'],
                                         normal.clocked.model.nodes[a.held]['id'],a.b,a.born)
                                        for a in f.actors) for l in normal.clocked.lanes for f in l.rows})[:2])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('rom','video','scenario','records'):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    with args.records.open() as stream:
        audit(args.rom,args.video,json.loads(args.scenario.read_text()),list(map(json.loads,stream)))

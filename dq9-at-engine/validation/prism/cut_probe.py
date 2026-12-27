"""Bounded sensitivity checks after an entire pin observation failed.

Never commit these diagnostic branches as solutions. The sweep is a specified
possible phase, not an estimate from video PTS. No retries cross a map load.
"""
from dataclasses import replace

from consumers import Sweep
from field import Pose, holds
from player.pin_motion import advance
from run import union
from .micro import FREE
from .seeded_passage import update


def schedule(model, path, seq, lag, profiles):
    """One shared elapsed time changes the player, spawn, sweep and actors."""
    # Conditional pass 30 only: index 0 just visited before this short cut.
    # No initial pass or special slots in this experiment.
    sweep = Sweep(profiles,seconds=0,index=1,sweep=30,window_start=30) if profiles else None
    p = path.poses[seq[0].pts-path.start]
    before = seq[0].before
    for t in seq:
        dt, ticks = (50,3) if t.pts == lag else (33,2)
        p = advance(p,path.commands[t.pts-path.start],model.motion.table,ticks)
        xyz = (p.x,t.xyz[1],p.z)
        home = holds(model.nodes,xyz,before.home,'global')
        facing = model.target_facing(p.yaw)
        yield replace(t,xyz=xyz,home=home,facing=facing,before=before,ticks=ticks,
                      true_ms=dt,effective_ms=dt,pickup=sweep.tick(dt) if sweep else (0,))
        before = Pose(xyz,facing,home)


def probe(model, paths, lanes, previous, failed, parents, options, profiles, exit_box):
    """Last observed segment only. The left cut already has a successful birth,
    so changing the clock now cannot invalidate empty-entry clock cells."""
    if previous < 0 or not 1 <= failed-previous <= 6:
        return dict(status='outside_probe_window')
    cases = {'without_position':(None,None)}
    for lag in [None,*range(previous+1,failed+1)]:
        for sweep in (False,True):
            if sweep or lag is not None:
                cases[f'{lag or "normal"}:{"pass30" if sweep else "quiet"}'] = (lag,sweep)
    masks = dict.fromkeys(cases,0)
    work = 0
    for i,rows in parents.items():
        path = paths[i]
        seq = [t for f,t in lanes[i].items() if previous < f <= failed]
        if len(seq) != failed-previous or not all(t.generate for t in seq):
            return dict(status='outside_active_field')
        for label,(lag,sweep) in cases.items():
            work += len(seq)*len(rows)
            if work > 32768:
                return dict(status='probe_budget')
            if label == 'without_position':
                ticks = seq
                demands = [tuple(replace(s,relative=FREE,span=()) for s in option) for option in options]
            else:
                ticks = list(schedule(model,path,seq,lag,profiles if sweep else None))
                demands = options
                if any(all(lo <= x <= hi for (lo,hi),x in zip(exit_box,t.xyz,strict=True))
                       for t in ticks[:-1]):
                    continue
            children = update(model,rows,ticks,demands)
            masks[label] |= union(n.bits for n in children.values())
    return dict(status='local_only',previous=previous,failed=failed,work=work,
                counts={k:m.bit_count() for k,m in masks.items()})

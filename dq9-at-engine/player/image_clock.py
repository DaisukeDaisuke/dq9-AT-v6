"""A normal-field cadence hypothesis, from the existing image observations.

No internal timer or AT counter. A 3F gap bracketed by stable 2F moving
draws proposes one 50ms update and a phase shift. It is not proof of an
update (identical pictures can hide updates); keep the original path too.
Dark/transition epochs are cut upstream, never inferred from this rule.
"""
import argparse
import json
from pathlib import Path


def gaps(observations):
    changed = [i+1 for i, o in enumerate(observations)
               if o["changed_pixels"] > 500]
    out = []
    for j in range(2, len(changed)-3):
        t = changed[j-2:j+4]
        if [b-a for a,b in zip(t,t[1:])] != [2,2,3,2,2]:
            continue
        if not all(observations[f-1].get("map") and observations[f-1].get("arrow") for f in t):
            continue
        out.append((t[2], t[3]))
    return out


def schedule(observations, end, active, phase):
    if not 1 <= active <= end <= len(observations) or phase not in (0,1):
        raise ValueError("invalid epoch hypothesis")
    accepted = []
    for left,right in gaps(observations):
        if left < active or right > end or (left-1)%2 != phase:
            continue
        accepted.append((left,right))
        phase ^= 1
    phase ^= len(accepted)%2
    delays = {left+1: right-1 for left,right in accepted}
    frames = [(0,0) for _ in range(end)]
    f = active + ((phase-active)%2)
    while f <= end:
        dt = 33
        if f in delays:
            f = delays[f]
            dt = 50
        frames[f-1] = (dt,0)
        if f+1 <= end:
            frames[f] = (0,dt)
        f += 2
    # An original phase can have its first movement before the first spawn.
    if active%2 != phase:
        frames[active-1] = (0,33)
    return frames, accepted


def attach(path_lines, observations, active, phase):
    rows = [line.split() for line in path_lines]
    if any(len(r) != 8 or int(r[0]) != i+1 for i,r in enumerate(rows)):
        raise ValueError("expected contiguous external pose path")
    timing, accepted = schedule(observations,len(rows),active,phase)
    return ["\t".join(r+["image_clock",str(s),str(m)])
            for r,(s,m) in zip(rows,timing)], accepted


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("player",type=Path)
    p.add_argument("path",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--active",type=int,required=True)
    p.add_argument("--phase",type=int,choices=(0,1),required=True)
    a = p.parse_args()
    obs=json.loads(a.player.read_text(encoding="utf-8"))["observations"]
    lines, accepted=attach(a.path.read_text(encoding="utf-8").splitlines(),obs,a.active,a.phase)
    with a.out.open("x",encoding="utf-8") as f:
        f.write("\n".join(lines)+"\n")
    print(json.dumps({"hypothesis": "3F visible cadence", "gaps": accepted, "certified": False}))
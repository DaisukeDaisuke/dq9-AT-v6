"""Check exact poses and interval coverage against src/rom_geometry.hpp."""
from pathlib import Path
import random
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from player.attempt_geometry import Q, distance_bounds, normalized, projection, scores


def check(binary):
    rng = random.Random(733)
    cases = []
    for x in (0, 0x3800, 0x5000, 0xa000):
        for dx in (-1, 0, 1):
            cases.append(((x+dx,0,0),(20*Q,0,0),0))
    for _ in range(4096):
        p = tuple(rng.randint(-12*Q,12*Q) for _ in range(3))
        q = tuple(rng.randint(-20,20)*Q for _ in range(3))
        cases.append((p,q,rng.randrange(0x6488)))
    data = ''.join(' '.join(map(str, (*p,*q,yaw)))+'\n' for p,q,yaw in cases)
    rows = subprocess.check_output([binary], input=data, text=True).splitlines()
    assert len(rows) == len(cases)
    for (p,q,_), row in zip(cases,rows):
        fx,fz,score,valid,*out = map(int,row.split())
        for margin in (0, 512):
            box = [(v-rng.randint(0,margin),v+rng.randint(0,margin)) for v in p]
            unit = normalized([(v-b,v-a) for (a,b),v in zip(box,q)])
            lo,hi = scores(unit,((fx,fx),(fz,fz)))
            assert lo <= score <= hi
            area,failed = projection(box,(0,0,0),q,distance_bounds(box,q))
            if not valid:
                assert failed
            else:
                assert area and all(a <= v <= b for (a,b),v in zip(area,out)), (box,q,area,out)
            if not margin:
                assert lo == hi and failed != valid
                if valid:
                    assert all(a == b for a,b in area), (box,q,area,out)
    print('ROM attempt geometry:',len(cases),'point + enclosure pairs')


if __name__ == '__main__':
    check(sys.argv[1])

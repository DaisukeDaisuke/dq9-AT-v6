"""Image-derived path diagnostic. No emulator input or truth access.

Construct an additional whole-path heading hypothesis from smoothed XZ
displacements. The original path remains a candidate. Thresholds are
heuristic, not a certified heading interval or a physical reachability proof.
"""
import argparse
import math
from pathlib import Path


def derive(lines):
    rows = [line.split() for line in lines]
    if any(len(r) != 8 for r in rows):
        raise ValueError("expected image-only path without guest schedule")
    if any(int(r[0]) != i+1 for i, r in enumerate(rows)):
        raise ValueError("expected contiguous image path")
    if len({r[1] for r in rows}) != 1:
        raise ValueError("expected single field lifetime hypothesis")
    xy = [(int(r[4]), int(r[6])) for r in rows]
    changed = 0
    for i in range(6, len(rows)-6):
        v1 = tuple(a-b for a,b in zip(xy[i],xy[i-6]))
        v2 = tuple(a-b for a,b in zip(xy[i+6],xy[i]))
        if min(math.hypot(*v1), math.hypot(*v2)) < 6*.05*4096:
            continue
        a1, a2 = math.atan2(*v1), math.atan2(*v2)
        if abs(math.remainder(a1-a2, math.tau)) > .1:
            continue
        angle = math.atan2(*(a+b for a,b in zip(v1,v2)))
        yaw = int(rows[i][3])
        if abs(math.remainder(angle-yaw/4096, math.tau)) > .25:
            continue
        new = round(angle*4096) % 25736
        changed += new != yaw
        rows[i][3] = str(new)
    return ["\t".join(r) for r in rows], changed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.path.resolve() == a.out.resolve():
        p.error("preserve the original hypothesis")
    lines, changed = derive(a.path.read_text(encoding="utf-8").splitlines())
    with a.out.open("x", encoding="utf-8") as f:
        f.write("\n".join(lines)+"\n")
    print(f"additional hypothesis: {changed} changed headings")


if __name__ == "__main__":
    main()

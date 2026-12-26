"""Inspect ROM proposals, runner-up scores and the separate hall map gate."""

import json
import sys
from itertools import groupby

import cv2 as c
import numpy as np
from dataset import ENGINE, data

if __name__ == "__main__":
    sys.path.insert(0, str(ENGINE))
    from vision.rom_match import RomMatcher, proposals

    c.setNumThreads(1)
    m = RomMatcher(np.load("route.npz"))
    for k in (11, 12, 9, 10):
        rows = []
        for r, b in zip(*data(k)):
            if r["map"] != "F06":
                continue
            boxes = list(dict.fromkeys(proposals(b)))
            hits = []
            if boxes:
                idx, sc, com = m.compare(b, boxes, {256, 10, 145, 51, 147, 88})
                sg = m.species[idx]
                sp = np.array(
                    [sc[sg == i].max(axis=0) for i in [88, 10, 51, 145, 147, 256]]
                )
                q = sp[0]
                other = sp[1:].max(axis=0)
                hits = [
                    (
                        box,
                        float(q[j]),
                        float(other[j]),
                        [
                            float(v[np.argmax(np.where(sg == 88, sc[:, j], -999)), j])
                            for v in com
                        ],
                    )
                    for j, box in enumerate(boxes)
                ]
            rows.append((r["pts"], hits))
        with open(f"sc{k}.json", "w") as out:
            json.dump(rows, out)
        for n, z in groupby(rows, lambda x: int(x[0])):
            ss = []
            co = []
            for t, hits in z:
                sc = [v for box, v, u, _ in hits if v > u + 0.04]
                ss.append(max(sc, default=0))
                co.append(max([v for box, v, u, _ in hits], default=0))
            print(
                n,
                f"{max(co):.2f} {max(ss):.2f}",
                [
                    (f"{th:.2f}", sum(s >= th for s in ss))
                    for th in (0.4, 0.45, 0.5, 0.55, 0.60)
                ],
            )
    im = []
    for r, b in zip(*data(111)):
        if (
            min(
                [
                    abs(r["pts"] - z)
                    for z in (
                        5214,
                        5214.067,
                        5214.133,
                        5214.2,
                        5219.2,
                        5227.6,
                        5228,
                        5229,
                    )
                ]
            )
            < 0.01
        ):
            a = b.copy()
            c.putText(a, f"{r['pts']:.2f}", (0, 190), 0, 0.46, (255, 255, 255))
            im.append(a)
        if 5226 < r["pts"] < 5229.7:
            obs = m.locate(b, {3, 83, 108, 31})
            if obs:
                print(r["pts"], obs)
    c.imwrite("hall.png", np.vstack([np.hstack(im[:4]), np.hstack(im[4:])]))

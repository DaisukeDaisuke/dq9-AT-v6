"""Exploratory connected components, separate from the patch baseline in score.py."""

from itertools import groupby

import cv2 as c
import numpy as np
from dataset import data


def blue(b):
    plane = c.inRange(c.cvtColor(b, c.COLOR_BGR2HSV), (99, 70, 45), (116, 255, 175))
    dil = c.dilate(plane, np.ones((7, 7), np.uint8))
    _, labels, stats, _ = c.connectedComponentsWithStats(dil)
    for i, (x, y, w, h, a) in enumerate(stats[1:].tolist(), 1):
        if w < 18 or h < 13 or a < 90:
            continue
        yy, xx = np.where(
            (labels[y : y + h, x : x + w] == i) & (plane[y : y + h, x : x + w] != 0)
        )
        n = len(xx)
        if n < 35:
            continue
        cx = round(x + xx.mean())
        cy = round(y + yy.mean())
        yield [cx, cy, w, h, n]


if __name__ == "__main__":
    for k in [11, 12, 9]:
        d = []
        for r, b in zip(*data(k)):
            if r["map"] != "F06":
                continue
            hits = list(blue(b))
            d.append((r["pts"], hits))
        for t, arr in groupby(d, lambda r: int(r[0])):
            boxes = [(u, *a) for u, aa in arr for a in aa]
            if boxes:
                print(
                    t,
                    len(boxes),
                    max(z[5] for z in boxes),
                    [(x, y, n) for _, x, y, w, h, n in boxes[::5]],
                )

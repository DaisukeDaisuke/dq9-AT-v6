"""Diagnostic only: propagate ROM matches through the same-species double sighting."""

import csv
from itertools import permutations

import cv2 as cv
import numpy as np
from dataset import data
from score import local_center, peaks


def candidates(z, i):
    scores = z["rom_bg4"][list(z["layers"]).index(15)]
    s = scores[(z["keys"] == [11, i]).all(1)][0]
    best = sorted(peaks(s, 0), key=lambda j: -s[j])[:2]
    if len(best) != 2:
        raise ValueError("Expected two candidate peaks for this diagnostic")
    return np.float32([local_center(s, j) for j in best])


def main():
    z = np.load("retrieval-maps.npz")
    rows, frames = data(11)
    start, end = 413, 420
    p = candidates(z, start)
    target = candidates(z, end)
    valid = np.ones(2, dtype=bool)
    with open("flow.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["row", "pts", "initial_rank", "x", "y", "roundtrip_error", "valid_so_far"]
        )
        for i in range(start, end + 1):
            error = np.zeros(2)
            if i > start:
                a, b = [
                    cv.cvtColor(image, cv.COLOR_BGR2GRAY)
                    for image in frames[i - 1 : i + 1]
                ]
                q, ok, _ = cv.calcOpticalFlowPyrLK(a, b, p, None)
                back, reverse, _ = cv.calcOpticalFlowPyrLK(b, a, q, None)
                error = np.linalg.norm(back - p, axis=1)
                valid &= (
                    (ok.ravel() > 0)
                    & (reverse.ravel() > 0)
                    & (error <= 2)
                    & ((q >= 0) & (q < [256, 192])).all(1)
                )
                p = q
            for rank in range(2):
                writer.writerow(
                    [
                        i,
                        round(rows[i]["pts"], 5),
                        rank + 1,
                        *p[rank].round(3),
                        round(float(error[rank]), 3),
                        int(valid[rank]),
                    ]
                )
    dist = np.linalg.norm(p[:, None] - target[None, :], axis=-1)
    print("predictions", p, "new peaks", target, "distances", dist, "valid", valid)
    if valid.all():
        order = min(
            permutations(range(2)),
            key=lambda js: sum(dist[i, j] for i, j in enumerate(js)),
        )
        print("minimum-distance pairing by new rank (1-based)", [j + 1 for j in order])
    else:
        print("lost flow: do not force pairing")


if __name__ == "__main__":
    main()

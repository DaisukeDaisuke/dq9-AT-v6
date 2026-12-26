"""Apply the original evaluation labels only after matching. No fitted head."""

import csv

import numpy as np
from dataset import FRAGMENT, TEST, XY
from score import local_center, peaks


def report(layer, label, keys, maps):
    dev = np.isin(keys[:, 0], list(TEST))
    maxima = maps.max(-1)
    points = np.asarray([TEST.get(k, {}).get(i, (-1, -1)) for k, i in keys])
    pos = points[:, 0] >= 0
    ranks = pos[dev][np.argsort(-maxima[dev])]
    ap = (np.cumsum(ranks) / np.arange(1, len(ranks) + 1))[ranks].mean()
    errs = []
    for pt, score in zip(points[pos], maps[pos]):
        j = score.argmax()
        c = local_center(score, j)
        errs.append(np.linalg.norm(np.array([XY[j], c]) - pt, axis=1))
    e = np.array(errs)
    frag = (keys == FRAGMENT).all(1)
    pair = maps[(keys == [11, 420]).all(1)][0]
    ids = sorted(peaks(pair, 0), key=lambda j: -pair[j])[:2]
    return [
        layer,
        label,
        round(float(ap), 5),
        sum(ranks[:14]),
        *np.sum(e <= 20, axis=0),
        *np.median(e, axis=0).round(3),
        *e.max(axis=0).round(3),
        maxima[pos].min(),
        maxima[dev & ~pos].max(),
        maxima[frag].item(),
        maxima[(keys[:, 0] == 10) & ~frag].max(),
        ";".join(map(str, ids)),
    ]


def main():
    matches = np.load("retrieval-maps.npz")
    with open("retrieval.csv", "w", newline="") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(
            [
                "layer",
                "method",
                "AP",
                "top14",
                "peak_within20",
                "center_within20",
                "peak_median",
                "center_median",
                "peak_max",
                "center_max",
                "min_pos",
                "max_neg",
                "fragment",
                "max_neg_clip10",
                "double_peaks",
            ]
        )
        for n, layer in enumerate(matches["layers"]):
            for label in matches.files:
                if label not in ("keys", "layers"):
                    out.writerow(
                        report(layer, label, matches["keys"], matches[label][n])
                    )


if __name__ == "__main__":
    main()

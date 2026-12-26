"""Fit each layer on the same training patches. Save full maps, not just argmax."""

import argparse
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from dataset import IGNORE, SAMPLES, TEST, TRAIN, XY, data


def getdata(root):
    meta = []
    features = []
    blue = []
    for k in (11, 9, 12):
        _, frames = data(k)
        for i in SAMPLES[k]:
            if k == 11 and i in IGNORE:
                continue
            pos = (TRAIN if k == 11 else TEST[k]).get(i, (-999, -999))
            meta.append((k, i, *pos))
            features.append(np.load(root / f"{k}-{i}.npy"))
            im = cv.resize(frames[i], (252, 196), interpolation=cv.INTER_LANCZOS4)
            pix = cv.inRange(
                cv.cvtColor(im, cv.COLOR_BGR2HSV), (99, 70, 45), (116, 255, 175)
            )
            blue.append(pix.reshape(14, 14, 18, 14).mean((1, 3)).ravel() / 255)
    return np.array(meta), np.stack(features), np.array(blue)


def normalize(x, mu):
    x = x.astype("f") - mu
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-8)


def fit(train, points):
    dist = np.linalg.norm(XY[None] - points[:, None, :], axis=2)
    y = (dist <= 13).astype(np.float32)
    keep = (dist <= 13) | (dist > 45)
    if (len(y), y.sum(), keep.sum()) != (34, 28, 8297):
        raise ValueError("Unexpected training labels")
    x = train[keep].astype("f")
    mu = x.mean(axis=0)
    a = normalize(x, mu)
    w = np.linalg.solve(a.T @ a + np.eye(a.shape[-1], dtype="f"), a.T @ y[keep])
    return mu, w


def peaks(s, threshold=0.17):
    grid = s.reshape(14, 18)
    return np.flatnonzero(
        (grid == cv.dilate(grid, np.ones((5, 5), "uint8"))) & (grid >= threshold)
    )


def local_center(score, peak):
    # Post-hoc diagnostic. A different refinement for each peak, not one global center.
    y, x = divmod(int(peak), 18)
    r, c = np.indices((14, 18))
    keep = ((abs(r - y) <= 2) & (abs(c - x) <= 2)).ravel() & (
        score >= 0.5 * score[peak]
    )
    if score[peak] <= 0:
        return XY[peak]
    return np.average(XY[keep], axis=0, weights=score[keep])


def measure(scores, meta, label, writer):
    positive = meta[:, 2] >= 0
    m = scores.max(1)
    q = positive[np.argsort(-m)]
    ap = (np.cumsum(q) / np.arange(1, len(q) + 1))[q].mean()
    errs = []
    for s, (k, i, x, y) in zip(scores[positive], meta[positive]):
        j = s.argmax()
        peak = XY[j]
        center = local_center(s, j)
        errors = np.linalg.norm(np.array([peak, center]) - [x, y], axis=1)
        errs.append(errors)
        writer.writerow(
            [
                label,
                k,
                i,
                x,
                y,
                *np.round(peak, 3),
                *np.round(center, 3),
                *errors.round(3),
                float(s[j]),
            ]
        )
    errs = np.array(errs)
    print(
        f"{label}: AP={ap:.3f} top14={q[:14].sum()} minpos={m[positive].min():.5f} maxneg={m[~positive].max():.5f} peak/center: median={np.median(errs, 0).round(2)}, <=20={(errs <= 20).sum(0)}, max={errs.max(0).round(2)}"
    )


def evaluate(root):
    layers = json.loads((root / "layers.json").read_text())
    meta, features, blue = getdata(root)
    t = meta[:, 0] == 11
    scores = []
    with (root / "errors.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "layer",
                "clip",
                "row",
                "label_x",
                "label_y",
                "peak_x",
                "peak_y",
                "center_x",
                "center_y",
                "peak_error",
                "center_error",
                "max_score",
            ]
        )
        measure(blue[~t], meta[~t], "blue", writer)
        for j, layer in enumerate(layers):
            mu, w = fit(features[t, j], meta[t, 2:])
            np.savez(root / f"head{layer}.npz", mu=mu, w=w)
            s = normalize(features[~t, j], mu) @ w
            scores.append(s)
            measure(s, meta[~t], layer, writer)
    np.savez(
        root / "scores.npz", meta=meta[~t], scores=scores, blue=blue[~t], layers=layers
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--depth", type=int, choices=[10, 15], default=15)
    evaluate(Path(f"features{p.parse_args().depth}"))

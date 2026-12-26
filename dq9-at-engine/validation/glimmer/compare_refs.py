"""Swap reference images, not weights. Foreground point examples are optional controls."""

import argparse
import json

import numpy as np
from dataset import XY
from retrieve import ROOT, descriptors


def nearest(query, refs):
    return np.stack([(frame @ refs.T).max(-1) for frame in query])


def by_reference(keys, query, sim, species, points):
    target = sim[:, :, list(species).index(88)]
    other = sim[:, :, species != 88].max(-1)
    yield "cosine", target
    yield "margin", target - other
    ref_clip = query[keys[:, 0] == 11]
    for n in (1, 2, 4):
        # The earliest F06 observations of the reference video, not clean game renders.
        background = nearest(query, ref_clip[:n].reshape(-1, query.shape[-1]))
        yield f"rom_bg{n}", target - background
        yield f"rom_rivals_bg{n}", target - np.maximum(background, other)
    if points:
        from dataset import TRAIN

        for indices in ([375], list(TRAIN)):
            images = query[(keys[:, 0] == 11) & np.isin(keys[:, 1], indices)]
            xy = np.array([TRAIN[i] for i in indices])
            dist = np.linalg.norm(XY[None] - xy[:, None], axis=2)
            pos = nearest(query, images[dist <= 13])
            neg = nearest(query, images[dist > 45])
            yield f"example{len(indices)}", pos
            yield f"example{len(indices)}_bg", pos - neg


def compare(points):
    gallery = np.load("rom-matches.npz")
    keys = gallery["keys"]
    layers = json.loads((ROOT / "layers.json").read_text())
    outputs = {}
    for layer, sim in zip(gallery["layers"], gallery["scores"]):
        li = layers.index(layer)
        query = descriptors(
            np.stack(
                [np.load(ROOT / f"{k}-{i}.npy", mmap_mode="r")[li] for k, i in keys]
            )
        )
        for name, scores in by_reference(keys, query, sim, gallery["species"], points):
            outputs.setdefault(name, []).append(scores)
    np.savez("retrieval-maps.npz", keys=keys, layers=gallery["layers"], **outputs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--examples",
        action="store_true",
        help="also compare one and ten manual video point references",
    )
    compare(p.parse_args().examples)

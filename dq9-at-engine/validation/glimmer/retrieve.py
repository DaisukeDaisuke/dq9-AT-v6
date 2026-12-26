"""Training-free local feature matching against a ROM gallery, no fitted head."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path("features15")
SPECIES = (10, 51, 88, 145, 147, 256)  # all F06 species, no selection by clip
LAYERS = (10, 15)


def tiles(bank):
    # One example per species on each synthetic image. Rotate slots so a fixed
    # screen position is not associated with a particular species.
    idx = {key: i for i, key in enumerate(bank["views"])}
    bgra = bank["bgra"]
    bounds = bank["bounds"]
    for pose in ("stand0", "run0"):
        for scale in (0.85, 1.25, 1.6):
            for j in range(24):
                image = np.full((196, 252, 3), [76, 176, 188], np.uint8)
                masks = np.zeros((6, 196, 252), np.float32)
                for a, sid in enumerate(SPECIES):
                    key = f"{sid}_{pose}_{j // 2 * 30}_{30 + 15 * (j % 2)}"
                    i = idx[key]
                    tex = bgra[i]
                    x, y, w, h = cv.boundingRect(tex[:, :, 3].copy())
                    crop = tex[y : y + h, x : x + w].astype(np.float32)
                    crop[:, :, 3] /= 255
                    crop[:, :, :3] *= crop[:, :, 3:4]
                    size = np.clip(np.rint(bounds[i, 2:] * scale), 1, [82, 96]).astype(
                        int
                    )
                    w, h = size
                    fg = cv.resize(crop, (w, h), interpolation=cv.INTER_AREA)
                    row, col = divmod((a + j) % 6, 3)
                    u = 84 * col + (84 - w) // 2
                    v = 98 * row + (98 - h) // 2
                    piece = image[v : v + h, u : u + w]
                    piece[:] = np.clip(
                        fg[:, :, :3] + piece * (1 - fg[:, :, 3:4]), 0, 255
                    )
                    masks[a, v : v + h, u : u + w] = fg[:, :, 3]
                yield (
                    image,
                    masks.reshape(6, 14, 14, 18, 14).mean((2, 4)).reshape(6, 252),
                )


def descriptors(x):
    # Each screen is normalized independently. No video statistics in the gallery.
    x = x.astype(np.float32)
    x -= x.mean(axis=-2, keepdims=True)
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-8)


def gallery(device):
    from run import forward, load, patchify

    model = load(15, device)
    output = {}

    def tenth(_, inputs, out):
        output[10] = out.cpu().numpy()

    model.layers[9].register_forward_hook(tenth)
    refs = []
    species = []
    with np.load("route.npz") as bank:
        for image, cov in tiles(bank):
            rgb = np.stack([image[:, :, ::-1]] * 2).astype("f") / 127.5 - 1
            output[15] = forward(model, patchify(rgb)).cpu().numpy()
            keep = cov.max(0) >= 0.35
            features = descriptors(
                np.stack([output[layer] for layer in LAYERS]).astype("e")
            )
            refs.append(features[:, keep])
            species.extend(np.array(SPECIES)[cov.argmax(0)[keep]])
    np.savez("rom-gallery.npz", features=np.concatenate(refs, axis=1), species=species)
    print("ROM reference patch counts", np.unique(species, return_counts=True))


def match():
    from dataset import SAMPLES

    layers = json.loads((ROOT / "layers.json").read_text())
    keys = [(k, i) for k in SAMPLES for i in SAMPLES[k]]
    bank = np.load("rom-gallery.npz")
    results = []
    for n, layer in enumerate(LAYERS):
        li = layers.index(layer)
        query = descriptors(
            np.stack(
                [np.load(ROOT / f"{k}-{i}.npy", mmap_mode="r")[li] for k, i in keys]
            )
        )
        nn = []
        for sid in SPECIES:
            ref = bank["features"][n, bank["species"] == sid]
            nn.append(
                np.concatenate(
                    [
                        (x.reshape(-1, 1536) @ ref.T).max(-1).reshape(len(x), 252)
                        for x in np.array_split(query, 20)
                    ]
                )
            )
        results.append(np.stack(nn, axis=-1))
    np.savez(
        "rom-matches.npz", keys=keys, layers=LAYERS, species=SPECIES, scores=results
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--reuse-gallery", action="store_true")
    args = p.parse_args()
    if not args.reuse_gallery:
        gallery(args.device)
    match()

"""Keep the learned pair heads, test duplicating only the later frame on all dev rows."""

import argparse
import csv
from pathlib import Path

import numpy as np
from dataset import SAMPLES, TEST, XY, data
from run import forward, load, patchify, resize
from score import local_center, normalize


def control(device):
    root = Path("features15")
    model = load(15, device)
    heads = {layer: np.load(root / f"head{layer}.npz") for layer in (10, 15)}
    features = {}

    def tenth(module, inputs, out):
        features[10] = out.cpu().numpy()

    model.layers[9].register_forward_hook(tenth)
    dev = np.load(root / "scores.npz")
    output = []
    for k in TEST:
        _, frames = data(k)
        for i in SAMPLES[k]:
            pair = resize(frames[[i, i]])
            features[15] = forward(model, patchify(pair)).cpu().numpy()
            for layer, h in heads.items():
                later = normalize(features[layer].astype(np.float16), h["mu"]) @ h["w"]
                row = np.flatnonzero((dev["meta"][:, :2] == [k, i]).all(1))[0]
                normal = dev["scores"][list(dev["layers"]).index(layer), row]
                for mode, s in [("pair", normal), ("later_twice", later)]:
                    j = int(s.argmax())
                    errors = ["", ""]
                    if i in TEST[k]:
                        errors = np.linalg.norm(
                            np.array([XY[j], local_center(s, j)]) - TEST[k][i], axis=1
                        ).round(4)
                    output.append([layer, k, i, mode, float(s[j]), j, *errors])
    with (root / "control.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "head",
                "clip",
                "row",
                "mode",
                "max_score",
                "winner",
                "peak_error",
                "center_error",
            ]
        )
        writer.writerows(output)
    for layer in heads:
        for mode in ("pair", "later_twice"):
            rows = [r for r in output if r[0] == layer and r[3] == mode]
            pos = [r for r in rows if r[6] != ""]
            neg = [r for r in rows if r[6] == ""]
            errors = np.array([r[6:] for r in pos])
            print(
                layer,
                mode,
                "positive >=.17",
                sum(r[4] >= 0.17 for r in pos),
                "negative >=.17",
                sum(r[4] >= 0.17 for r in neg),
                "peak/center: median",
                np.median(errors, 0),
                "within20",
                (errors <= 20).sum(0),
                "max",
                errors.max(0),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    control(p.parse_args().device)

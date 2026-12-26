"""Fixed heads: fourth video and a double sighting excluded from training."""

import argparse
import json
from pathlib import Path

import numpy as np
from dataset import FRAGMENT, SAMPLES, XY
from score import local_center, normalize, peaks


def evaluate(root):
    samples = [(10, i) for i in SAMPLES[10]] + [(11, 420)]
    extra = np.stack([np.load(root / f"{k}-{i}.npy") for k, i in samples])
    layers = json.loads((root / "layers.json").read_text())
    outputs = []
    for j, layer in enumerate(layers):
        head = np.load(root / f"head{layer}.npz")
        s = normalize(extra[:, j], head["mu"]) @ head["w"]
        outputs.append(s)
        frag = samples.index(FRAGMENT)
        absent = np.delete(s[:-1], frag, axis=0)
        print(
            layer,
            "max negative",
            absent.max(),
            "fragment",
            s[frag].max(),
            "double",
            [
                (
                    XY[i].round(1).tolist(),
                    round(float(s[-1, i]), 4),
                    local_center(s[-1], i).round(1).tolist(),
                )
                for i in peaks(s[-1])
            ],
        )
    np.savez(root / "extra.npz", meta=samples, scores=outputs, layers=layers)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--depth", type=int, choices=[10, 15], default=15)
    evaluate(Path(f"features{p.parse_args().depth}"))

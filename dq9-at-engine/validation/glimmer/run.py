"""Frozen vision prefix, no text model. Run scripts from the same scratch directory."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from dataset import SAMPLES, data
from safetensors.torch import load_file
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerVisionConfig,
    MuseGlimmerVisionModel,
)


def load(depth=15, device="cpu"):
    cv2.setNumThreads(1)
    torch.set_num_threads(8)
    cfg = json.loads(Path("glimmer-config.json").read_text())["vision_config"]
    cfg["num_hidden_layers"] = depth
    cfg["layer_types"] = cfg["layer_types"][:depth]
    config = MuseGlimmerVisionConfig(**cfg)
    with torch.device("meta"):
        model = MuseGlimmerVisionModel(config)
    model.ln_post = torch.nn.Identity()
    model.pixel_shuffle = lambda x, *args, **kwargs: x
    model.load_state_dict(
        load_file(f"first{depth}.safetensors"), strict=True, assign=True
    )
    model.rotary_emb = type(model.rotary_emb)(config)
    return model.to(device=device, dtype=torch.float32).eval()


def resize(pair):
    return (
        np.stack(
            [
                cv2.resize(a, (252, 196), interpolation=cv2.INTER_LANCZOS4)[:, :, ::-1]
                for a in pair
            ]
        ).astype(np.float32)
        / 127.5
        - 1
    )


def patchify(images):
    return (
        torch.from_numpy(images)
        .view(2, 14, 14, 18, 14, 3)
        .permute(1, 3, 0, 5, 2, 4)
        .reshape(252, 1176)
    )


@torch.inference_mode()
def forward(model, tokens):
    device = next(model.parameters()).device
    return model(
        pixel_values=tokens.to(device),
        grid_thw=torch.tensor([[1, 14, 18]], device=device),
    ).last_hidden_state


def extract(depth, device):
    layers = [i for i in (2, 4, 8, 10, 15) if i <= depth]
    model = load(depth, device)
    store = {}
    for i in layers:

        def hook(module, inputs, output, i=i):
            store[i] = output.detach().cpu().numpy().copy()

        model.layers[i - 1].register_forward_hook(hook)
    root = Path(f"features{depth}")
    root.mkdir(exist_ok=True)
    times = []
    for k, indices in SAMPLES.items():
        _, frames = data(k)
        for i in indices:
            start = time.perf_counter()
            out = forward(model, patchify(resize(frames[i - 1 : i + 1])))
            # This grid is one window: hooks must already be in raster order.
            np.testing.assert_array_equal(out.cpu().numpy(), store[depth])
            emb = np.stack([store[layer] for layer in layers]).astype(np.float16)
            times.append(time.perf_counter() - start)
            np.save(root / f"{k}-{i}.npy", emb)
        print(k, len(indices), flush=True)
    np.save(root / "times.npy", times)
    (root / "layers.json").write_text(json.dumps(layers))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--depth", type=int, choices=[10, 15], default=15)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    extract(args.depth, args.device)

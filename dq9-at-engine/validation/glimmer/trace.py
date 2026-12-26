"""Trace dev row 457: two-frame layout, residual stream, head, patch substitutions."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from dataset import TEST, XY, data
from run import forward, load, patchify, resize
from score import local_center, normalize

A = 12 * 18 + 2  # maximum response
B = 13 * 18 + 4  # grid cell containing the reference point
ROOT = Path("features15")
HEADS = (10, 15)


def capture(model, tokens, full):
    seen = {}
    handles = []

    def watch(module, name):
        def hook(_, args, out):
            seen[name] = out.detach().cpu().numpy().copy()

        handles.append(module.register_forward_hook(hook))

    if full:
        watch(model.ln_pre, "input")
    for n, block in enumerate(model.layers, 1):
        if full:
            watch(block.attn, f"A{n}")
            watch(block.mlp, f"M{n}")
        if full or n in HEADS:
            watch(block, n)
    try:
        out = forward(model, tokens).cpu().numpy()
    finally:
        for h in handles:
            h.remove()
    np.testing.assert_array_equal(out, seen[15])
    if full:
        # Compare the unmapped first-layer input/order against the block residuals.
        x = seen["input"]
        for n in range(1, 16):
            x = x + seen[f"A{n}"] + seen[f"M{n}"]
            np.testing.assert_allclose(x, seen[n], atol=1e-5, rtol=1e-5)
    return seen


def decomposition(seen, layer, mu, w, writer):
    # Exact additive decomposition of the observed score. Keep the final denominator
    # fixed per token. This is not a separate inference with the block removed.
    idx = [A, B]
    final = seen[layer][idx].astype(np.float16).astype(float)
    denominator = np.linalg.norm(final - mu, axis=1)
    parts = [("ln_pre - mean", seen["input"][idx].astype(float) - mu)]
    for n in range(1, layer + 1):
        for tag in ("A", "M"):
            parts.append((tag + str(n), seen[tag + str(n)][idx].astype(float)))
    parts.append(("rounding", final - mu - sum(x for _, x in parts)))
    total = np.zeros(2)
    for name, delta in parts:
        value = (delta @ w) / denominator
        total += value
        writer.writerow([layer, name, *value, value[0] - value[1], total[0] - total[1]])
    np.testing.assert_allclose(total, normalize(final, mu) @ w, atol=1e-6)


def variants(images):
    yield "baseline", images
    yield "earlier_twice", images[[0, 0]]
    yield "later_twice", images[[1, 1]]
    yield "reversed", images[[1, 0]]
    for name, idx in [("A", A), ("B", B)]:
        r, c = divmod(idx, 18)
        y, x = r * 14, c * 14
        for slot in ("earlier", "later", "both"):
            changed = images.copy()
            f = {"earlier": 0, "later": 1, "both": slice(None)}[slot]
            # Replace exactly this patch with grass from 3 rows above, same image.
            changed[f, y : y + 14, x : x + 14] = images[f, y - 42 : y - 28, x : x + 14]
            yield f"replace_{name}_{slot}", changed


def draw(images, s):
    panels = []
    for im in images:
        crop = np.rint((im[140:, :112, ::-1] + 1) * 127.5).astype(np.uint8)
        panel = cv2.resize(crop, None, fx=5, fy=5, interpolation=cv2.INTER_NEAREST)
        for tag, p, color in [("A", A, (25, 240, 255)), ("B", B, (0, 255, 100))]:
            r, c = divmod(p, 18)
            x, y = c * 70, (r - 10) * 70
            cv2.rectangle(panel, (x, y), (x + 69, y + 69), color, 2)
            cv2.putText(panel, tag, (x + 2, y - 5), 0, 0.6, color, 2)
        panels.append(panel)
    heat = np.zeros_like(panel)
    for r in range(10, 14):
        for c in range(8):
            v = float(s[r * 18 + c])
            x, y = c * 70, (r - 10) * 70
            heat[y : y + 70, x : x + 70] = (50, 40 + int(600 * max(0, v)), 20)
            cv2.putText(
                heat,
                f"{v:.3f}",
                (x + 2, y + 40),
                0,
                0.52,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
    cv2.imwrite("trace457.png", np.vstack([*panels, heat]))


def trace(device):
    rows, frames = data(9)
    images = resize(frames[456:458])
    model = load(15, device)
    print(
        "PTS",
        rows[456]["pts"],
        rows[457]["pts"],
        "reference",
        TEST[9][457],
        "A/B",
        XY[[A, B]],
    )
    heads = {layer: np.load(ROOT / f"head{layer}.npz") for layer in HEADS}
    with (
        (ROOT / "residual.csv").open("w", newline="") as f,
        (ROOT / "interventions.csv").open("w", newline="") as g,
    ):
        residual = csv.writer(f, lineterminator="\n")
        experiments = csv.writer(g, lineterminator="\n")
        residual.writerow(["head", "source", "A", "B", "delta", "cumulative_delta"])
        experiments.writerow(
            [
                "head",
                "variant",
                "A",
                "B",
                "delta",
                "winner",
                "peak_error",
                "center_error",
            ]
        )
        for name, pair in variants(images):
            tokens = patchify(pair)
            # Independent direct crop check of every temporal patch before projection.
            for r in range(14):
                for c in range(18):
                    np.testing.assert_array_equal(
                        tokens[r * 18 + c].numpy().reshape(2, 3, 14, 14),
                        pair[:, 14 * r : 14 * r + 14, 14 * c : 14 * c + 14].transpose(
                            0, 3, 1, 2
                        ),
                    )
            baseline = name == "baseline"
            seen = capture(model, tokens, baseline)
            for layer, h in heads.items():
                mu, w = h["mu"], h["w"]
                s = normalize(seen[layer].astype(np.float16), mu) @ w
                if baseline:
                    saved = np.load(ROOT / "scores.npz")
                    ref = saved["scores"][
                        list(saved["layers"]).index(layer),
                        np.flatnonzero((saved["meta"][:, :2] == [9, 457]).all(1))[0],
                    ]
                    np.testing.assert_allclose(s, ref, atol=1e-6)
                    decomposition(seen, layer, mu, w, residual)
                    if layer == 15:
                        draw(pair, s)
                j = int(s.argmax())
                errors = np.linalg.norm(
                    np.array([XY[j], local_center(s, j)]) - TEST[9][457], axis=1
                )
                experiments.writerow([layer, name, s[A], s[B], s[A] - s[B], j, *errors])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    trace(p.parse_args().device)

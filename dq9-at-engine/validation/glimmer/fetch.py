"""Only download the pinned Glimmer vision prefix. Run in a scratch directory."""

import argparse
import concurrent.futures
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

REV = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
ROOT = f"https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/resolve/{REV}/"
SHARD = ROOT + "model-00012-of-00012.safetensors"
SIZE = 5247940376
PREFIX = "model.vision_tower."
STEP = 32 * 1024**2


def download(path, url, span=None):
    cmd = [
        "curl",
        "-fsSL",
        "--retry",
        "2",
        "--max-time",
        "120",
        "-D",
        "-",
        "-o",
        str(path),
    ]
    if span:
        a, b = span
        cmd += ["--range", f"{a}-{b - 1}", "--max-filesize", str(b - a)]
    headers = subprocess.check_output(cmd + [url]).lower().splitlines()
    if span and (
        f"content-range: bytes {a}-{b - 1}/{SIZE}".encode() not in headers
        or path.stat().st_size != b - a
    ):
        raise ValueError(f"Bad HTTP range {span}")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def plan(raw, depth):
    start = 8 + int.from_bytes(raw[:8], "little")
    head = json.loads(raw[8:start])
    selected = []
    for name, tensor in head.items():
        if not name.startswith(PREFIX):
            continue
        key = name.removeprefix(PREFIX)
        if key.startswith(("patch_embedder.", "ln_pre.")) or (
            key.startswith("layers.") and int(key.split(".")[1]) < depth
        ):
            selected.append((tensor["data_offsets"], key, tensor))
    ranges, meta, offset = [], {}, 0
    for (a, b), key, tensor in sorted(selected):
        if ranges and ranges[-1][1] == start + a:
            ranges[-1][1] = start + b
        else:
            ranges.append([start + a, start + b])
        meta[key] = dict(tensor, data_offsets=[offset, offset + b - a])
        offset += b - a
    if len(meta) != 16 * depth + 4 or offset != 6764544 + 73970176 * depth:
        raise ValueError("Unexpected vision tensor inventory")
    return meta, ranges


def fetch(work, depth):
    cfg, head = work / "config.json", work / "header"
    download(cfg, ROOT + "config.json")
    download(head, SHARD, (0, 196608))
    if (
        digest(cfg)
        != "31b40c168a3f00c9ad4c4c480733b3329a11223fdd50b95d286350b3098cb30e"
        or digest(head)
        != "c43be0b3998425b36e2ff642075ddddcbd6276625f8f996d3f11a3d8e90f46ef"
    ):
        raise ValueError("Unexpected config or header")
    meta, ranges = plan(head.read_bytes(), depth)
    print(len(meta), "tensors,", sum(b - a for a, b in ranges), "bytes", flush=True)
    chunks = [(p, min(p + STEP, b)) for a, b in ranges for p in range(a, b, STEP)]

    def part(span):
        path = work / str(span[0])
        download(path, SHARD, span)
        return path

    h = json.dumps(meta, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    dest = work / f"first{depth}.safetensors"
    with concurrent.futures.ThreadPoolExecutor(4) as pool, dest.open("wb") as out:
        out.write(len(h).to_bytes(8, "little") + h)
        for path in pool.map(part, chunks):
            with path.open("rb") as src:
                shutil.copyfileobj(src, out)
            path.unlink()
    expected = {
        10: "07fa788d75a38ce2820c777cfbba0ecb22a57e53e6e2a3b0d776d3df515631ed",
        15: "2f47acd79659b48455cad83f62252be36b7ab647840c2d3c87530f807fda621a",
    }
    if digest(dest) != expected[depth]:
        raise ValueError("Wrong prefix SHA-256; refusing to install weights")
    print(dest.name, expected[depth])
    cfg.replace("glimmer-config.json")
    dest.replace(dest.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--depth", type=int, choices=[10, 15], default=15)
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        fetch(Path(tmp), p.parse_args().depth)

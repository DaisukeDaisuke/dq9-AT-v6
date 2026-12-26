"""Run the existing ROM detector and cache precisely the frames of its 15 Hz log."""

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
from dataset import CLIPS, ENGINE, data


def source(directory, k):
    vid = CLIPS[k][0]
    paths = list(directory.glob(f"*{vid}*.mp4"))
    if len(paths) != 1:
        raise ValueError(f"Need one MP4 containing {vid} in filename, got {paths}")
    return paths[0].resolve()


def cache(rom, directory):
    sys.path.insert(0, str(ENGINE))
    from monster_match import frames

    def invoke(script, *args, out=None):
        subprocess.run(
            [sys.executable, "-B", ENGINE / script, *args], stdout=out, check=True
        )

    bank = Path("route.npz").resolve()
    invoke("rom/renderer/bank.py", rom, bank)
    for k, (_, start, duration) in CLIPS.items():
        path = source(directory, k)
        log = Path(f"v{k}.jsonl")
        with log.open("w") as out:
            invoke(
                "live.py",
                path,
                bank,
                "--rom",
                rom,
                "--start",
                str(start),
                "--seconds",
                str(duration),
                out=out,
            )
        last = -1
        images = []
        times = []
        for t, (_, bottom) in frames(str(path), start, duration):
            if t - last < 1 / 15 - 1e-6:
                continue
            last = t
            times.append(t)
            images.append(bottom)
        file = Path(f"v{k}.npy")
        np.save(file, np.stack(images))
        rows, _ = data(k)
        np.testing.assert_allclose(times, [r["pts"] for r in rows], atol=1e-6, rtol=0)
        with file.open("rb") as stream:
            print(file, hashlib.file_digest(stream, "sha256").hexdigest(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rom", type=Path)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    cache(args.rom.resolve(), args.directory)

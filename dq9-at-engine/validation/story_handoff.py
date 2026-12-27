"""Independent story v1/v5 join and fully rendered segment checks. Oracle only."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from .v5_zones import check, records


def join(exe, rom, movie, dst, archive, ref, out):
    # The movie checksum exception and seed metadata belong to v1 only.
    for first, cmd in [
        (260001, [movie, "--allow-crc-mismatch", "--seed", "194290", "--restore", dst]),
        (0, [archive / "movie/v5.dsm"]),
    ]:
        commands = ["render 1", "step 1"] if first else []
        commands += [f"memory {0x02000000 + i * 65536:#x} 65536" for i in range(64)]
        result = subprocess.run(
            [exe, rom, *cmd],
            cwd=out,
            input="\n".join(commands + ["quit", ""]),
            text=True,
            capture_output=True,
            check=True,
        )
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        if not all(r["ok"] for r in rows):
            raise ValueError("join replay failed")
        state = rows[len(commands) - 64]
        if state["frame"] != first or any(state[k] != ref[k] for k in ("at", "btLow", "btHigh")):
            raise ValueError(f"wrong join state: {first}")
        ram = b"".join(bytes.fromhex(r["hex"]) for r in rows if "hex" in r)
        digest = hashlib.sha256(ram).hexdigest()
        if len(ram) != 4194304 or digest != ref["ramSha256"]:
            raise ValueError(f"RAM mismatch: {first}")
        print("join", first, digest, flush=True)


def section(exe, rom, archive, out, refs, start, replay):
    folder = out / f"v5-{start}"
    dst = archive / refs[start]["archiveFile"]
    if hashlib.sha256(dst.read_bytes()).hexdigest() != refs[start]["sha256"]:
        raise ValueError("wrong checkpoint")
    if replay:
        folder.mkdir()
        commands = ["render 1", "sample-every 1"] + ["step 600 ."] * 5 + ["quit", ""]
        with (folder / "protocol.jsonl").open("w") as log, (folder / "native.log").open("w") as err:
            subprocess.run(
                [
                    exe,
                    rom,
                    archive / "movie/v5.dsm",
                    "--restore",
                    dst,
                    "--samples",
                    "samples.jsonl",
                    "--trace",
                    "rng.jsonl",
                    "--encounters",
                    "calls.jsonl",
                ],
                cwd=folder,
                check=True,
                text=True,
                input="\n".join(commands),
                stdout=log,
                stderr=err,
            )
    replies = list(records(folder / "protocol.jsonl"))
    if len(replies) != 9 or not all(r["ok"] for r in replies):
        raise ValueError("incomplete segment")
    check(replies[0], refs[start], refs[start])
    check(replies[-2], refs[start + 3000], refs[start])
    for f, row in zip(range(start + 1, start + 3001), records(folder / "samples.jsonl"), strict=True):
        if not (
            row["state"]["frame"] == row["state"]["renderedFrame"] == row["actors"]["frame"] == f
            and (folder / f"frame-{f:06d}.ppm").stat().st_size == 294927
        ):
            raise ValueError(f"bad capture {f}")
        yield row


def export_video(folder):
    """Image-only input to PRISM, starting at v5 frame 87001. No oracle data."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-n",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-video_size",
        "256x384",
        "-pixel_format",
        "rgb24",
        "-framerate",
        "60",
        "-i",
        "pipe:0",
        "-an",
        "-vf",
        "split=2[t][b];[t]crop=256:192:0:0[top];[b]crop=256:192:0:192[bottom];[top][bottom]hstack",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "4",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "14",
        "-movflags",
        "+faststart",
        folder / "route-v5.mp4",
    ]
    header = b"P6\n256 384\n255\n"
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        with proc.stdin as stream:
            for start in range(87000, 102000, 3000):
                for f in range(start + 1, start + 3001):
                    data = (folder / f"v5-{start}/frame-{f:06d}.ppm").read_bytes()
                    if not data.startswith(header) or len(data) != 294927:
                        raise ValueError(f"bad PPM at {f}")
                    stream.write(data[len(header) :])
        if proc.wait():
            raise RuntimeError("video encoding failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("exe", "rom", "movie", "dst", "archive", "out"):
        parser.add_argument(name, type=lambda s: Path(s).resolve())
    parser.add_argument(
        "--replay", action="store_true", help="capture into new directories instead of checking"
    )
    parser.add_argument(
        "--export-video", action="store_true", help="also create route-v5.mp4 from verified images"
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    refs = {r["frame"]: r for r in records(args.archive / "verification.jsonl")}
    join(args.exe, args.rom, args.movie, args.dst, args.archive, refs[0], args.out)
    seen = set()
    for start in range(87000, 102000, 3000):
        for row in section(args.exe, args.rom, args.archive, args.out, refs, start, args.replay):
            for a in row["actors"]["monsters"]:
                if a["wandering"] and a["species"] == 3 and a["instance"] not in seen:
                    print(
                        "metal slot",
                        row["state"]["frame"],
                        a["instance"],
                        a["spawnTable"],
                        row["state"]["atDraws"],
                    )
                    seen.add(a["instance"])
        print(
            "verified",
            start,
            start + 3000,
            "encounter calls",
            [r["frame"] for r in records(args.out / f"v5-{start}/calls.jsonl")],
            flush=True,
        )
    if args.export_video:
        export_video(args.out)


if __name__ == "__main__":
    main()

"""Asynchronous-friendly native movie client for the supplied story v1 pairs.

The zone and draw logs are for validation only, not solver input. Run one
process per independent checkpoint with its own fresh output directory.
"""

import argparse
import json
from pathlib import Path
import subprocess
import time


def scan(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cmd = [
        args.exe.resolve(),
        args.rom.resolve(),
        args.movie.resolve(),
        "--seed",
        "194290",
        "--restore",
        args.restore.resolve(),
        "--trace",
        "writes.jsonl",
        "--samples",
        "samples.jsonl",
        "--encounters",
        "encounters.jsonl",
    ]
    if args.allow_crc_mismatch:
        cmd.append("--allow-crc-mismatch")
    with (out / "native.log").open("w") as err, (out / "protocol.jsonl").open("w") as log:
        proc = subprocess.Popen(
            cmd, cwd=out, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1
        )

        def command(text=None):
            if text:
                print(text, file=proc.stdin, flush=True)
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("unexpected runner exit; see native.log")
            print(line.rstrip(), file=log, flush=True)
            row = json.loads(line)
            if row.get("ok") is False:
                raise RuntimeError(row)
            return row

        try:
            state = command()
            end = args.end or state["total"]
            if not state["frame"] < end <= state["total"]:
                raise ValueError("invalid frame range")
            command("render 0")
            command("sample-every 15")
            begin = time.monotonic()
            previous = None
            while True:
                f = state["frame"]
                zone = int.from_bytes(bytes.fromhex(command("memory 0x020f37d0 2")["hex"]), "little")
                if previous != zone or f % 1000 == 0 or f == end:
                    print(
                        json.dumps(dict(**state, zone=zone, elapsed=round(time.monotonic() - begin, 2))),
                        flush=True,
                    )
                if state["renderedFrame"] == f and (previous != zone or f % 3000 == 0 or f == end):
                    command(f"screenshot frame-{f}.ppm")
                if f == end:
                    break
                previous = zone
                target = min(end, f + 60, (f // 1000 + 1) * 1000)
                state = command(f"step {target - f}")
                if state["frame"] != target:
                    raise RuntimeError(state)
                if target % 5000 == 0 or target == end:
                    command(f"save story-{target}.dst")
            command("quit")
            if proc.wait(timeout=10):
                raise RuntimeError("runner failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("exe", "rom", "movie", "restore", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--end", type=int)
    parser.add_argument("--allow-crc-mismatch", action="store_true")
    scan(parser.parse_args())

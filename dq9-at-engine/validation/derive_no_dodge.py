"""Validation only: derive a movie with neutral inputs after a chosen frame.

Copy an earlier checkpoint only after verifying the original movie CRC and
identical input prefix. Rebind the copy's metadata to the new movie CRC.
Never alter the original movie or checkpoint. No guest state is edited.
"""
import argparse
from pathlib import Path
import shutil
import zlib


def derive(movie, dst, out, start, stop):
    movie, dst, out = map(Path, (movie, dst, out))
    data = movie.read_bytes()
    data.decode("utf-8")  # reject non-UTF-8 movie
    meta = Path(str(dst)+".meta").read_text(encoding="utf-8").split()
    if meta[0] != "DQ9MOVIE2" or int(meta[1]) != zlib.crc32(data):
        raise ValueError("original checkpoint/movie mismatch")
    if not int(meta[3]) < start < stop:
        raise ValueError("input replacement must be strictly after checkpoint")
    lines = data.splitlines(keepends=True)
    n = 0
    for i, line in enumerate(lines):
        if not line.startswith(b"|"):
            continue
        if start <= n < stop:
            ending = b"\r\n" if line.endswith(b"\r\n") else b"\n"
            lines[i] = b"|0|.............000 000 0 000|" + ending
        n += 1
    if stop > n:
        raise ValueError("replacement outside movie")
    altered = b"".join(lines)
    out.mkdir(parents=True, exist_ok=False)
    (out/"diagnostic.dsm").write_bytes(altered)
    shutil.copyfile(dst, out/"origin.dst")
    meta[1] = str(zlib.crc32(altered))
    (out/"origin.dst.meta").write_text(" ".join(meta)+"\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("movie", "dst", "out"):
        p.add_argument(k)
    p.add_argument("--start", required=True, type=int)
    p.add_argument("--stop", required=True, type=int)
    a = p.parse_args()
    derive(a.movie, a.dst, a.out, a.start, a.stop)

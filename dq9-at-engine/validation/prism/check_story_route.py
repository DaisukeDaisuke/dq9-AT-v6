"""Post hoc check for the 60 fps v5 87001..102000 export. Never imported by inference."""

import argparse
import json
from pathlib import Path

from validation.v5_zones import records


def compare(report, replay, v1_at_start):
    # These are current AT membership tests, NOT proof of one joint history.
    (row,) = report["passages"]
    start = row["window"][0]
    if report["seed"] != 194290 or report["scan"]["video"] != "route-v5.mp4":
        raise ValueError("expected the story-v5 60 Hz export and the v1 seed")
    offset = v1_at_start["atDraws"]
    if v1_at_start["frame"] != 260000 or v1_at_start["atResets"] or v1_at_start["partialAfterSeed"]:
        raise ValueError("unverified v1 boundary")
    tape = [report["seed"]]
    counts = {}
    for base in range(87000, 102000, 3000):
        samples = records(replay / f"v5-{base}/samples.jsonl")
        for f, sample in zip(range(base + 1, base + 3001), samples, strict=True):
            state = sample["state"]
            a = offset + state["atDraws"]
            while len(tape) <= a:
                tape.append((tape[-1] * 0x41C64E6D + 0x3039) & 0xFFFFFFFF)
            if (
                state["frame"] != f
                or state["at"] != tape[a]
                or state["atResets"]
                or state["partialAfterSeed"]
            ):
                raise ValueError(f"inconsistent replay at {f}")
            counts[f] = a
    for name in ("F05", "F06"):
        if name not in row:
            continue
        leg = row[name]
        for (f, count), mask in zip(leg["cuts"], leg["cut_support"], strict=True):
            # With ffmpeg fps=30 on this 60 Hz input each pair supplies its
            # second frame. The first is included as a separate time control.
            end = 87002 + 60 * start + 2 * f
            bits = int(mask, 16)
            if bits.bit_count() != count:
                raise ValueError("cut mask count mismatch")

            def mark(frame):
                a = counts[frame]
                return dict(frame=frame, A=a, present=bool(bits & (1 << a)))

            yield dict(map=name, f=f, count=count, earlier=mark(end - 1), current=mark(end))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("report", "replay", "v1_log"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    (boundary,) = (s for s in records(args.v1_log) if s["frame"] == 260000)
    for row in compare(json.loads(args.report.read_text()), args.replay, boundary):
        print(json.dumps(row))

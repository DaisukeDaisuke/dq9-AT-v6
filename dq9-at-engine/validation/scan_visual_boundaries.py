"""Observation-only boundary audit: ROM + native screenshots, never RAM/movie.

Black runs and mini-map changes are visual evidence, not proof of field reset.
Unknown/missing mini-map observations are not a reset or a paused engine.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rom.rom_assets import Assets
from player.minimap_vision import MapAdapter
from player.observations import read_frames


def scan(rom, frames, stride=6):
    if stride < 1:
        raise ValueError("stride must be positive")
    adapter = MapAdapter(Assets(rom))
    black_runs, samples, changes = [], [], []
    start = None
    last = None
    count = 0
    for f, im in enumerate(read_frames(frames), 1):
        count = f
        black = bool(im.max() <= 4)
        if black and start is None:
            start = f
        if not black and start is not None:
            black_runs.append([start, f - 1])
            start = None
        if (f - 1) % stride or black:
            continue
        m = adapter.observe(im[:192])
        if not m:
            continue
        item = dict(frame=f, map_candidates=sorted(set(m["map_candidates"])),
                    map_names=m["map_names"], score=m["score"])
        samples.append(item)
        if last is not None and set(last["map_candidates"]).isdisjoint(item["map_candidates"]):
            changes.append(dict(last_previous=last["frame"], first_new=f,
                                previous=last["map_candidates"],
                                new=item["map_candidates"],
                                status="visual_transition_candidate_only"))
        last = item
    if start is not None:
        black_runs.append([start, count])
    return dict(frames=count, stride=stride, black_runs=black_runs,
                map_samples=samples, map_changes=changes,
                certified_reset=False,
                note="Visual evidence only; no game update, empty-node, or reset certification.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rom")
    p.add_argument("frames")
    p.add_argument("output", type=Path)
    p.add_argument("--stride", type=int, default=6)
    a = p.parse_args()
    r = scan(a.rom, a.frames, a.stride)
    a.output.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in r.items() if k != "map_samples"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
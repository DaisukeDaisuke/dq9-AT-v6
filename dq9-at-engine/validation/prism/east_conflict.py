"""Diagnose the first empty eastern cut on a frozen hybrid passage.

Only the last demands are varied. Counts are distinct AT at that cut, not
solutions of the remaining movie. No changes to the recorded inference.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import cv2 as cv

from field_slide import Slide, Support
from map_load import MapLoads
from player.movement import Motion
from reaction import load_behaviours
from run import resources, union
from shrine import Tape
from .auto_passage import confirm, decode, recording
from .dag_edge import bind_forecast
from .east_entry import identify
from .edge_axes import EdgeAxes
from .first_walk import Survey
from .micro import FREE
from .pin_passage import field_inputs, leg
from .seeded_passage import bits_of, update


def relax(s, mode):
    x, z = s.relative[:2], s.relative[2:]
    if mode == "new_track":
        return replace(s, track=s.track + 1000000)
    if mode in ("no_x_box", "no_x", "no_position"):
        x = FREE[:2]
    if mode in ("no_z", "no_position"):
        z = FREE[2:]
    span = () if mode in ("no_span", "no_x", "no_position") else s.span
    return replace(s, relative=x + z, span=span)


def audit(model, parents, segments, options, forecast, obs, pixels, previous, frame):
    def count(mode, target=None):
        tests = {
            tuple(
                relax(s, mode) if target in (s.track, None) else s
                for s in case
                if not (mode == "drop" and target in (s.track, None))
            )
            for case in options
        }
        masks = []
        for lane, states in parents.items():
            ticks = segments[lane]
            if forecast is None:
                result = update(model, states, ticks, tests)
            else:
                result = bind_forecast(model, forecast[lane], ticks[-1].xyz, tests)
            masks.extend(n.bits for n in result.values())
        return union(masks).bit_count()

    if count("strict"):
        raise AssertionError("failed cut not reproduced")
    details = []
    for o, p in zip(obs, pixels, strict=True):
        modes = ["no_x_box", "no_span", "no_x", "no_z", "no_position", "drop"]
        if p["segment"] < frame:
            modes.append("new_track")
        counts = {mode: count(mode, o.track) for mode in modes}
        details.append(
            dict(
                track=o.track,
                first=p["segment"],
                species=o.species,
                pixel=(p["x"], p["y"]),
                span=o.span,
                box=o.relative,
                counts=counts,
            )
        )
    return dict(
        previous=previous,
        failed=frame,
        prior_count=bits_of(parents).bit_count(),
        no_position=count("no_position"),
        no_observation=count("drop"),
        details=details,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rom", "enc", "dev", "video", "report", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.width, args.beam, args.anchor = 8, 48, 48
    reference = json.loads(args.report.read_text())
    key, seed = recording(args.video, reference['seed'])
    args.party_size = reference.get('party_size', 1)
    origin = reference.get('touch_origin', (128,107))
    if (
        not reference.get("hybrid_edge")
        or reference.get("edge_history")
        or reference.get("east_first")
        or reference["seed"] != seed
        or seed is None
        or reference["scan"]["video"] != args.video.name
        or reference["scan"]["bytes"] != args.video.stat().st_size
    ):
        parser.error("expected the matching full hybrid recording")
    cv.setNumThreads(1)
    survey = Survey(args.rom, args.enc, args.dev)
    atlas = MapLoads(args.rom)
    lo, hi = reference["window"]
    model = Slide(
        Tape(seed, hi + 20001),
        *resources(args.rom, [20005])[20005],
        load_behaviours(args.rom),
        motion=Motion(survey.assets),
        budget=16384,
    )
    root = Support(((1 << (hi + 1 - lo)) - 1) << lo)
    with args.out.open("x") as result:
        for row in reference["passages"]:
            if row.get("failed") != "F05":
                continue
            start, stop, anchor = row["window"]
            frames = decode(args.video, start, stop)
            route, fields = survey.read(key, frames, read_player=False, selected=("F05",))
            west, town = confirm(route, start, anchor)
            entry, evidence = identify(survey, frames, dict(route)["F05"], town)
            cues, spots = field_inputs(survey, frames, fields, west + 540, landing=evidence.get("landing"),
                                       origin=origin)['F05']
            if args.party_size > 1:
                from .party_spots import measured
                spots = measured(spots, row['F05']['possible_companions'])
            axes = EdgeAxes(frames[:, :, 256:], spots)
            failure = {}

            def diagnose(rows, segments, options, forecast, f, previous, obs):
                failure.update(audit(model, rows, segments, options, forecast, obs, spots[f], previous, f))

            rows, fit, _ = leg(
                args,
                model,
                cues,
                spots,
                survey.assets,
                "F05",
                entry,
                root,
                atlas.walk_edges["F05>F06"]["exit_box_q12"],
                dag_edge=True,
                axes=axes,
                on_conflict=diagnose,
                cadence={int(f):k for f,k in row['entry'].get('cadence',{}).items()},
            )
            if rows or not failure or [[c["f"], c["count"]] for c in fit["cuts"]] != row["F05"]["cuts"]:
                raise AssertionError(f"changed baseline {start}")
            print(json.dumps(dict(start=start, **failure)), file=result, flush=True)
            print(start, failure, flush=True)


if __name__ == "__main__":
    main()

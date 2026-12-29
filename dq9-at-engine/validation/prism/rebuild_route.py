"""Rebuild the offline comparison from local inputs, without a private scratch tree."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from .run import DEV
from .seeded_passage import RUNS


def calibrate(videos, out):
    for key, ident in {**RUNS, "D-uw": "D-uw5B9n3_8"}.items():
        (video,) = [p for p in videos.glob("*.mp4") if p.stem.endswith("[" + ident + "]")]
        for prefix, start, seconds in [("east-", DEV[key] - 17, 17), ("", DEV[key], 22)]:
            dest = out / (prefix + key + ".bin")
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-y",
                    "-v",
                    "error",
                    "-threads",
                    "2",
                    "-ss",
                    str(start),
                    "-i",
                    str(video),
                    "-t",
                    str(seconds),
                    "-an",
                    "-vf",
                    "crop=960:720:960:0,scale=256:192:flags=area,fps=30",
                    "-pix_fmt",
                    "bgr24",
                    "-f",
                    "rawvideo",
                    str(dest),
                ],
                check=True,
            )
            if dest.stat().st_size != seconds * 30 * 192 * 256 * 3:
                raise ValueError(f"short calibration clip: {dest}")


def hall_result(passage):
    # New reports keep the first-per-species control at the top level for
    # compatibility. Never count it as a success if continued tracking fails.
    hall = passage.get('hall', {})
    return hall.get('tracked', hall)


def report(out):
    totals = dict(
        passages=0,
        old_supported=0,
        old_count=0,
        linked=0,
        matched=0,
        old_matched_count=0,
        linked_matched_count=0,
        hall_supported=0,
        west_before_hall=0,
        west_after_hall=0,
        axis_retries=0,
        retry_west_supported=0,
        retry_hall_supported=0,
        controls=0,
        control_west_supported=0,
        control_hall_supported=0,
    )
    for key in RUNS:
        old, new = (json.loads((out / f"{key}-{mode}.json").read_text()) for mode in ("town", "route"))
        if (old["scan"], old["seed"], old["window"]) != (new["scan"], new["seed"], new["window"]):
            raise ValueError("different recording, seed or search width")
        for b, p in zip(old["passages"], new["passages"], strict=True):
            if b["window"] != p["window"] or b.get("recognized") != p.get("recognized"):
                raise ValueError("unmatched windows")
            totals["passages"] += 1
            if b["status"] == "SUPPORTED":
                totals["old_supported"] += 1
                totals["old_count"] += b["count"]
            if p["status"] == "SUPPORTED":
                if p["origin"] != "F05" or "F05" not in p["retrospective"]:
                    raise ValueError("missing east history")
                totals["linked"] += 1
                if b["status"] == "SUPPORTED":
                    if b["F06"]["through"] != p["F06"]["through"]:
                        raise ValueError("different west cut")
                    totals["matched"] += 1
                    totals["old_matched_count"] += b["count"]
                    totals["linked_matched_count"] += p["count"]
            hall = hall_result(p)
            if hall.get("status") == "SUPPORTED":
                last = hall["cuts"][-1]
                after = last["retrospective"]["west_cut"]["count"]
                totals["hall_supported"] += 1
                totals["west_before_hall"] += p["count"]
                totals["west_after_hall"] += after
                result = f"west_after={after} hall_at_{last['through']}={last['count']}"
            else:
                result = hall.get("reason", hall.get("status", "not reached"))
            print(
                key,
                p["window"][0],
                b.get("count", "-"),
                p.get("count", "-"),
                p.get("failed", p.get("reason", "")),
                result,
            )
            if "axis_retry" in p:
                trial = p['axis_retry']
                later = hall_result(trial)
                totals['axis_retries'] += 1
                totals['retry_west_supported'] += trial['status'] == 'SUPPORTED'
                totals['retry_hall_supported'] += later.get('status') == 'SUPPORTED'
                print('  conditional:', trial.get('count',trial['status']), later.get('status','not reached'))
            if "first_position_control" in p:
                control = p["first_position_control"]
                later = hall_result(control)
                totals["controls"] += 1
                totals["control_west_supported"] += control["status"] == "SUPPORTED"
                totals["control_hall_supported"] += later.get("status") == "SUPPORTED"
                print(
                    "  control:", control.get("count", control["status"]), later.get("status", "not reached")
                )
    print(json.dumps(totals, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rom", "enc", "videos", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--bank", type=Path, help="reuse the ROM template bank instead of rendering it")
    args = parser.parse_args()
    out = args.out
    if not args.report_only:
        out.mkdir(exist_ok=True, parents=True)
        calibrate(args.videos, out)
        bank = args.bank or out / "route.npz"
        if not args.bank:
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "rom/renderer/bank.py",
                    args.rom,
                    bank,
                    "--zones",
                    *map(
                        str,
                        [
                            20001,
                            20002,
                            20003,
                            20004,
                            20005,
                            20006,
                            20038,
                            *range(7101, 7106),
                            *range(7301, 7308),
                            7402,
                        ],
                    ),
                ],
                check=True,
            )
        for key, ident in RUNS.items():
            (video,) = [p for p in args.videos.glob("*.mp4") if p.stem.endswith("[" + ident + "]")]
            index = out / f"{key}-index.json"
            cmd = [sys.executable, "-B", "-m"]
            subprocess.run(
                [
                    *cmd,
                    "validation.prism.map_index",
                    args.rom,
                    video,
                    index,
                    "--maps",
                    "F05",
                    "F06",
                    "D04",
                    "D04M01",
                    "D04M02",
                ],
                check=True,
            )
            for mode, extra in [("town", ["--town-only"]), ("route", ["--hall-bank", bank])]:
                subprocess.run(
                    [
                        *cmd,
                        "validation.prism.auto_passage",
                        args.rom,
                        args.enc,
                        out,
                        video,
                        out / f"{key}-{mode}.json",
                        "--index",
                        index,
                        *extra,
                    ],
                    check=True,
                )
    report(out)


if __name__ == "__main__":
    main()

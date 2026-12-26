"""Contact sheet of the original stream. Use --bottom for the right-hand DS image."""

import argparse

import cv2 as cv
import numpy as np


def sheet(args):
    cap = cv.VideoCapture(args.video, cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 3])
    images = []
    try:
        for j in range(args.count):
            t = args.start + args.step * j
            cap.set(cv.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"no frame at {t}")
            crop = frame[:720, 960:1920] if args.bottom else frame[:720]
            im = cv.resize(
                crop,
                (256, 192) if args.bottom else (416, 156),
                interpolation=cv.INTER_AREA,
            )
            im = cv.copyMakeBorder(im, 0, 18, 0, 0, cv.BORDER_CONSTANT)
            cv.putText(
                im, f"{t:g}", (5, len(im) - 3), 0, 0.47, (255, 255, 255), 1, cv.LINE_AA
            )
            images.append(im)
    finally:
        cap.release()
    while len(images) % args.cols:
        images.append(np.zeros_like(images[-1]))
    rows = [
        np.hstack(images[k : k + args.cols]) for k in range(0, len(images), args.cols)
    ]
    cv.imwrite(args.output, np.vstack(rows), [cv.IMWRITE_JPEG_QUALITY, 94])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video")
    p.add_argument("start", type=float)
    p.add_argument("step", type=float)
    p.add_argument("count", type=int)
    p.add_argument("cols", type=int)
    p.add_argument("--bottom", action="store_true")
    p.add_argument("--output", default="sheet.jpg")
    a = p.parse_args()
    if min(a.count, a.cols) < 1:
        p.error("positive count and cols required")
    sheet(a)

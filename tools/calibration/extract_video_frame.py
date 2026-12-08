"""Save a frame near a given video timestamp as a PNG."""

import argparse
import math
from pathlib import Path

import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("seconds", type=float, help="Seconds from the start of the video")
    parser.add_argument("output", type=Path, help="Output PNG path")
    args = parser.parse_args()

    milliseconds = args.seconds * 1000
    if not math.isfinite(milliseconds) or milliseconds < 0:
        parser.error("The timestamp must be a finite, non-negative number.")
    if args.output.suffix.lower() != ".png":
        parser.error("The output filename must end in .png.")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    capture = cv2.VideoCapture(str(args.video))
    try:
        if not capture.isOpened():
            parser.exit(1, f"Could not open video: {args.video}\n")
        if milliseconds and not capture.set(cv2.CAP_PROP_POS_MSEC, milliseconds):
            parser.exit(1, "Could not seek to the requested timestamp.\n")
        ok, frame = capture.read()
        if not ok:
            parser.exit(1, f"Could not read a frame near {args.seconds:g} seconds.\n")
    finally:
        capture.release()

    if not cv2.imwrite(str(args.output), frame):
        parser.exit(1, f"Could not write image: {args.output}\n")
    height, width = frame.shape[:2]
    print(f"Saved {args.output} ({width} x {height} pixels)")


if __name__ == "__main__":
    main()

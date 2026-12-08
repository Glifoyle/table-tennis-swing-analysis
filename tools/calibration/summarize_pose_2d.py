"""Report landmark coverage and gaps from the dual-view 2D pilot CSVs."""

import argparse
import csv
from itertools import groupby
import math
from pathlib import Path


ARM_POINTS = ("right_shoulder", "right_elbow", "right_wrist")


def summarize(path, start, end, threshold):
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or []
        points = [name.removesuffix("_confidence") for name in fields if name.endswith("_confidence")]
        if not points or not {"pair_time_s", "source_time_s", "track_id"}.issubset(fields):
            raise ValueError(f"Expected a dual-view 2D keypoint CSV: {path}")
        rows = [row for row in reader if start <= float(row["pair_time_s"]) <= end]
    if not rows:
        raise ValueError(f"No frames in the requested interval: {path}")

    total = len(rows)
    tracked = sum(bool(row["track_id"]) for row in rows)
    coverage = {
        point: [
            bool(row["track_id"]) and float(row[f"{point}_confidence"] or 0) >= threshold
            for row in rows
        ]
        for point in points
    }
    print(f"\n=== {path.name} ===")
    print(f"Original video: {rows[0]['source_time_s']}–{rows[-1]['source_time_s']} s")
    print(f"Frames: {total} | Target tracked: {tracked}/{total} | Confidence threshold: {threshold:g}")
    print(f"{'keypoint':<20} {'valid':>7} {'all%':>8} {'max_gap':>9}")
    if all(point in coverage for point in ARM_POINTS):
        coverage["right_arm_all_three"] = [all(flags) for flags in zip(*(coverage[p] for p in ARM_POINTS))]
    for point, flags in coverage.items():
        valid = sum(flags)
        max_gap = max((sum(1 for _ in group) for detected, group in groupby(flags) if not detected), default=0)
        print(f"{point:<20} {valid:7d} {100 * valid / total:8.2f} {max_gap:9d}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="+")
    parser.add_argument("--start", type=float, default=0, help="Start on the shared preview timeline, in seconds")
    parser.add_argument("--end", type=float, help="End on the shared preview timeline, in seconds")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    if not math.isfinite(args.start) or args.start < 0:
        parser.error("--start must be a finite, nonnegative time.")
    if args.end is not None and (not math.isfinite(args.end) or args.end < args.start):
        parser.error("--end must be finite and at or after --start.")
    if not 0 < args.threshold <= 1:
        parser.error("--threshold must be greater than 0 and at most 1.")
    end = args.end if args.end is not None else math.inf
    try:
        for path in args.csv:
            summarize(path, args.start, end, args.threshold)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import savgol_filter


POINTS = [
    "right_wrist",
    "right_elbow",
    "right_shoulder",
    "left_shoulder",
    "right_hip",
    "left_hip",
    "right_knee",
    "left_knee",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Smooth pose keypoint CSV with interpolation + Savitzky-Golay.")
    parser.add_argument("--input", default="analysis_outputs/raw_keypoints.csv", help="Raw keypoint CSV path.")
    parser.add_argument("--output", default="analysis_outputs/filtered_keypoints.csv", help="Filtered CSV path.")
    parser.add_argument("--plot", default="analysis_outputs/keypoints_before_after.png", help="Comparison plot path.")
    parser.add_argument("--max-gap", type=int, default=5, help="Interpolate gaps up to this many frames.")
    parser.add_argument("--window", type=int, default=13, help="Savitzky-Golay window length, must be odd.")
    parser.add_argument("--polyorder", type=int, default=2, help="Savitzky-Golay polynomial order.")
    return parser.parse_args()


def to_float(value):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return np.nan
    return parsed if math.isfinite(parsed) else np.nan


def to_int(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        return reader.fieldnames or [], rows


def write_csv(path, fieldnames, rows):
    Path(path).parent.mkdir(exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_float(value):
    if not math.isfinite(float(value)):
        return "nan"
    return f"{float(value):.6f}"


def interpolate_short_gaps(values, valid_mask, max_gap):
    values = values.astype(float).copy()
    values[~valid_mask] = np.nan

    n = len(values)
    i = 0
    while i < n:
        if math.isfinite(values[i]):
            i += 1
            continue

        start = i
        while i < n and not math.isfinite(values[i]):
            i += 1
        end = i
        gap_len = end - start

        left = start - 1
        right = end
        if gap_len <= max_gap and left >= 0 and right < n:
            if math.isfinite(values[left]) and math.isfinite(values[right]):
                values[start:end] = np.linspace(values[left], values[right], gap_len + 2)[1:-1]

    return values


def odd_window_at_most(window, segment_len, polyorder):
    window = min(window, segment_len)
    if window % 2 == 0:
        window -= 1
    if window <= polyorder:
        return None
    return window


def smooth_finite_segments(values, window, polyorder):
    smoothed = values.copy()
    n = len(values)
    i = 0
    while i < n:
        if not math.isfinite(values[i]):
            i += 1
            continue

        start = i
        while i < n and math.isfinite(values[i]):
            i += 1
        end = i
        segment = values[start:end]
        segment_window = odd_window_at_most(window, len(segment), polyorder)
        if segment_window is not None:
            smoothed[start:end] = savgol_filter(segment, window_length=segment_window, polyorder=polyorder)

    return smoothed


def valid_mask_for(rows, point):
    if point == "center":
        return np.array([to_int(row.get("center_valid")) == 1 for row in rows], dtype=bool)
    return np.array([to_int(row.get(f"{point}_valid")) == 1 for row in rows], dtype=bool)


def coord_values(rows, column):
    return np.array([to_float(row.get(column)) for row in rows], dtype=float)


def process_columns(rows, max_gap, window, polyorder):
    output_rows = [dict(row) for row in rows]
    filtered_values = {}

    point_names = POINTS + ["center"]
    for point in point_names:
        mask = valid_mask_for(rows, point)
        for axis in ("x", "y"):
            column = f"{point}_{axis}"
            values = coord_values(rows, column)
            interpolated = interpolate_short_gaps(values, mask, max_gap)
            smoothed = smooth_finite_segments(interpolated, window, polyorder)
            filtered_values[column] = smoothed
            for row, value in zip(output_rows, smoothed):
                row[column] = format_float(value)

    return output_rows, filtered_values


def plot_before_after(rows, filtered_values, plot_path):
    Path(plot_path).parent.mkdir(exist_ok=True)
    frame_idx = np.array([to_float(row.get("frame_idx")) for row in rows], dtype=float)
    signals = [
        ("right_wrist_x", "Right wrist X"),
        ("right_wrist_y", "Right wrist Y"),
        ("right_elbow_x", "Right elbow X"),
        ("right_elbow_y", "Right elbow Y"),
        ("center_x", "Center X"),
        ("center_y", "Center Y"),
    ]

    fig, axes = plt.subplots(len(signals), 1, figsize=(12, 14), sharex=True)
    for ax, (column, title) in zip(axes, signals):
        raw = coord_values(rows, column)
        filtered = filtered_values[column]
        ax.plot(frame_idx, raw, ".", color="#999999", markersize=3, label="raw")
        ax.plot(frame_idx, filtered, "-", color="#1f77b4", linewidth=1.5, label="filtered")
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right")

    axes[-1].set_xlabel("Frame")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)


def main():
    args = parse_args()
    fieldnames, rows = read_csv(args.input)
    if not rows:
        raise RuntimeError(f"No rows found in {args.input}")

    output_rows, filtered_values = process_columns(
        rows,
        max_gap=args.max_gap,
        window=args.window,
        polyorder=args.polyorder,
    )
    write_csv(args.output, fieldnames, output_rows)
    plot_before_after(rows, filtered_values, args.plot)

    print("Filtered keypoints CSV:", args.output)
    print("Before/after plot:", args.plot)


if __name__ == "__main__":
    main()

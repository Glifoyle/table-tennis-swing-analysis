import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import savgol_filter


# 需要平滑的身体关键点。
# Body keypoints that should be interpolated and smoothed.
POINTS = [
    "right_wrist",
    "right_elbow",
    "left_wrist",
    "left_elbow",
    "right_shoulder",
    "left_shoulder",
    "right_hip",
    "left_hip",
    "right_knee",
    "left_knee",
    "right_ankle",
    "left_ankle",
    "right_foot",
    "left_foot",
]


def parse_args():
    """
    解析后处理脚本参数。
    Parse arguments for the keypoint post-processing script.
    """
    parser = argparse.ArgumentParser(description="Smooth pose keypoint CSV with interpolation + Savitzky-Golay.")
    parser.add_argument("--input", default="analysis_outputs/raw_keypoints.csv", help="Raw keypoint CSV path.")
    parser.add_argument("--output", default="analysis_outputs/filtered_keypoints.csv", help="Filtered CSV path.")
    parser.add_argument("--plot", default="analysis_outputs/keypoints_before_after.png", help="Comparison plot path.")
    parser.add_argument("--max-gap", type=int, default=5, help="Interpolate gaps up to this many frames.")
    parser.add_argument("--window", type=int, default=13, help="Savitzky-Golay window length, must be odd.")
    parser.add_argument("--polyorder", type=int, default=2, help="Savitzky-Golay polynomial order.")
    parser.add_argument(
        "--compare-windows",
        nargs="+",
        type=int,
        default=None,
        help="Plot multiple Savitzky-Golay windows on the same figure, e.g. --compare-windows 9 13.",
    )
    parser.add_argument(
        "--plot-points",
        nargs="+",
        default=None,
        help="Keypoints to plot, e.g. --plot-points right_wrist left_wrist center. Use 'all' for all points.",
    )
    return parser.parse_args()


def to_float(value):
    """
    安全地把 CSV 字符串转成浮点数；非法值统一变成 NaN。
    Safely parse CSV strings as floats; invalid values become NaN.
    """
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return np.nan
    return parsed if math.isfinite(parsed) else np.nan


def to_int(value):
    """
    安全地把 CSV 字符串转成整数；非法值统一当作 0。
    Safely parse CSV strings as integers; invalid values become 0.
    """
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def read_csv(path):
    """
    读取关键点 CSV，并保留原始字段顺序。
    Read the keypoint CSV while preserving the original field order.
    """
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        return reader.fieldnames or [], rows


def write_csv(path, fieldnames, rows):
    """
    写出处理后的 CSV；输出目录不存在时自动创建。
    Write the processed CSV and create the output directory if needed.
    """
    Path(path).parent.mkdir(exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_float(value):
    """
    将浮点数格式化为 CSV 字符串，NaN 保留为 nan。
    Format floats for CSV output, preserving NaN as nan.
    """
    if not math.isfinite(float(value)):
        return "nan"
    return f"{float(value):.6f}"


def interpolate_short_gaps(values, valid_mask, max_gap):
    """
    只插值短缺口，长时间缺失继续保留 NaN。
    Interpolate only short gaps; long missing spans remain NaN.
    """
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
        # 只有前后都有可信点时才插值。
        # Interpolate only when valid points exist on both sides.
        if gap_len <= max_gap and left >= 0 and right < n:
            if math.isfinite(values[left]) and math.isfinite(values[right]):
                values[start:end] = np.linspace(values[left], values[right], gap_len + 2)[1:-1]

    return values


def odd_window_at_most(window, segment_len, polyorder):
    """
    根据连续有效片段长度调整 Savitzky-Golay 窗口。
    Adjust the Savitzky-Golay window to fit a finite segment.
    """
    window = min(window, segment_len)
    if window % 2 == 0:
        window -= 1
    if window <= polyorder:
        return None
    return window


def smooth_finite_segments(values, window, polyorder):
    """
    只在连续有效片段内部做 Savitzky-Golay 平滑，不跨过 NaN 缺口。
    Smooth only finite segments with Savitzky-Golay, without crossing NaN gaps.
    """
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
    """
    从 CSV 行中取出某个点的 valid 布尔序列。
    Build the valid mask for one keypoint from CSV rows.
    """
    if point == "center":
        return np.array([to_int(row.get("center_valid")) == 1 for row in rows], dtype=bool)
    return np.array([to_int(row.get(f"{point}_valid")) == 1 for row in rows], dtype=bool)


def coord_values(rows, column):
    """
    读取某个坐标列，转换成 numpy 浮点数组。
    Read one coordinate column into a numpy float array.
    """
    return np.array([to_float(row.get(column)) for row in rows], dtype=float)


def process_columns(rows, max_gap, window, polyorder):
    """
    对每个关键点的 x/y 分别执行短缺口插值和平滑。
    Interpolate short gaps and smooth x/y independently for each keypoint.
    """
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


def title_for(point, axis):
    """
    将列名转换成更容易读的图标题。
    Convert a keypoint/axis pair into a readable plot title.
    """
    return f"{point.replace('_', ' ').title()} {axis.upper()}"


def resolve_plot_points(plot_points):
    """
    解析要画图的关键点；不指定时使用默认的核心点。
    Resolve which keypoints to plot; use core default points when unspecified.
    """
    if plot_points is None:
        return ["right_wrist", "right_elbow", "center"]
    if len(plot_points) == 1 and plot_points[0].lower() == "all":
        return POINTS + ["center"]

    valid_points = set(POINTS + ["center"])
    unknown = [point for point in plot_points if point not in valid_points]
    if unknown:
        valid_text = ", ".join(sorted(valid_points))
        raise ValueError(f"Unknown plot point(s): {', '.join(unknown)}. Valid points: {valid_text}")
    return plot_points


def plot_before_after(rows, filtered_values, plot_path, plot_points=None):
    """
    画出原始轨迹和平滑轨迹对比图，方便肉眼检查效果。
    Plot raw vs filtered trajectories for quick visual inspection.
    """
    Path(plot_path).parent.mkdir(exist_ok=True)
    frame_idx = np.array([to_float(row.get("frame_idx")) for row in rows], dtype=float)

    signals = []
    for point in resolve_plot_points(plot_points):
        for axis in ("x", "y"):
            column = f"{point}_{axis}"
            signals.append((column, title_for(point, axis)))

    fig_height = max(6, min(3.0 * len(signals), 36))
    fig, axes = plt.subplots(len(signals), 1, figsize=(12, fig_height), sharex=True)
    axes = np.atleast_1d(axes)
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


def plot_window_comparison(rows, filtered_by_label, plot_path, plot_points=None):
    """
    将多个窗口长度的平滑结果画在同一张图里，方便比较参数影响。
    Plot multiple smoothing windows on one figure to compare parameter effects.
    """
    Path(plot_path).parent.mkdir(exist_ok=True)
    frame_idx = np.array([to_float(row.get("frame_idx")) for row in rows], dtype=float)

    signals = []
    for point in resolve_plot_points(plot_points):
        for axis in ("x", "y"):
            column = f"{point}_{axis}"
            signals.append((column, title_for(point, axis)))

    fig_height = max(6, min(3.0 * len(signals), 36))
    fig, axes = plt.subplots(len(signals), 1, figsize=(12, fig_height), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (column, title) in zip(axes, signals):
        raw = coord_values(rows, column)
        ax.plot(frame_idx, raw, ".", color="#999999", markersize=3, label="raw")
        for label, filtered_values in filtered_by_label.items():
            ax.plot(frame_idx, filtered_values[column], "-", linewidth=1.5, label=label)
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right")

    axes[-1].set_xlabel("Frame")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)


def main():
    """
    后处理入口：读 raw CSV、写 filtered CSV、输出 before/after 图。
    Entry point: read raw CSV, write filtered CSV, and save the before/after plot.
    """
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
    if args.compare_windows:
        filtered_by_label = {}
        for window in args.compare_windows:
            _, compared_values = process_columns(
                rows,
                max_gap=args.max_gap,
                window=window,
                polyorder=args.polyorder,
            )
            filtered_by_label[f"window={window}"] = compared_values
        plot_window_comparison(rows, filtered_by_label, args.plot, args.plot_points)
    else:
        plot_before_after(rows, filtered_values, args.plot, args.plot_points)

    print("Filtered keypoints CSV:", args.output)
    print("Before/after plot:", args.plot)


if __name__ == "__main__":
    main()

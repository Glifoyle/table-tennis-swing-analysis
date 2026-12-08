import argparse
import csv
import math
from pathlib import Path


# 参与归一化的关键点。
# Keypoints included in body-relative normalization.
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
    "center",
]

ANGLE_FIELDS = [
    "right_elbow_angle",
    "left_elbow_angle",
    "right_knee_angle",
    "left_knee_angle",
    "shoulder_line_angle",
    "hip_line_angle",
    "torso_angle",
    "shoulder_hip_angle_diff",
]


def parse_args():
    """
    解析归一化脚本参数。
    Parse arguments for the normalization script.
    """
    parser = argparse.ArgumentParser(description="Normalize filtered keypoints into body-relative coordinates.")
    parser.add_argument("--input", default="analysis_outputs/filtered_keypoints.csv", help="Filtered keypoint CSV path.")
    parser.add_argument("--output", default="analysis_outputs/normalized_keypoints.csv", help="Normalized CSV path.")
    parser.add_argument(
        "--origin",
        choices=["center", "hip"],
        default="center",
        help="Origin for relative coordinates. 'center' falls back to hip midpoint when unavailable.",
    )
    parser.add_argument(
        "--scale",
        choices=["torso", "shoulder", "hip"],
        default="torso",
        help="Body scale used to remove camera-distance effects.",
    )
    parser.add_argument(
        "--require-valid",
        action="store_true",
        help="Require original valid flags. By default, finite filtered/interpolated coordinates are accepted.",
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
        return math.nan
    return parsed if math.isfinite(parsed) else math.nan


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
    读取 CSV，并保留原始字段顺序。
    Read a CSV while preserving the original field order.
    """
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames or [], list(reader)


def write_csv(path, fieldnames, rows):
    """
    写出归一化后的 CSV。
    Write the normalized CSV.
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
    if not math.isfinite(value):
        return "nan"
    return f"{value:.6f}"


def point_from_row(row, point_name, require_valid=False):
    """
    从一行 CSV 中读取某个关键点的坐标。
    Read one keypoint from a CSV row.
    """
    if require_valid and to_int(row.get(f"{point_name}_valid")) != 1:
        return None

    x = to_float(row.get(f"{point_name}_x"))
    y = to_float(row.get(f"{point_name}_y"))
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    return (x, y)


def midpoint(a, b):
    """
    计算两点中点；任一点缺失则返回 None。
    Compute a midpoint; return None if either point is missing.
    """
    if a is None or b is None:
        return None
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def distance(a, b):
    """
    计算两点距离；任一点缺失则返回 NaN。
    Compute distance between two points; return NaN if either point is missing.
    """
    if a is None or b is None:
        return math.nan
    return math.hypot(a[0] - b[0], a[1] - b[1])


def vector_angle(a, b):
    """
    返回从 a 指向 b 的图像平面角度，单位为 degree。
    Return the image-plane angle from a to b in degrees.
    """
    if a is None or b is None:
        return math.nan
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def normalize_angle(angle):
    """
    将角度压到 [-180, 180]。
    Normalize an angle to [-180, 180].
    """
    if not math.isfinite(angle):
        return math.nan
    while angle > 180:
        angle -= 360
    while angle < -180:
        angle += 360
    return angle


def joint_angle(a, b, c):
    """
    计算以 b 为关节中心的夹角，单位为 degree。
    Compute the angle at joint b in degrees.
    """
    if a is None or b is None or c is None:
        return math.nan
    bax = a[0] - b[0]
    bay = a[1] - b[1]
    bcx = c[0] - b[0]
    bcy = c[1] - b[1]
    len_ba = math.hypot(bax, bay)
    len_bc = math.hypot(bcx, bcy)
    if len_ba == 0 or len_bc == 0:
        return math.nan
    cos_value = (bax * bcx + bay * bcy) / (len_ba * len_bc)
    cos_value = max(-1.0, min(1.0, cos_value))
    return math.degrees(math.acos(cos_value))


def collect_points(row, require_valid=False):
    """
    收集一帧里的所有关键点坐标。
    Collect all keypoint coordinates for one frame.
    """
    return {point_name: point_from_row(row, point_name, require_valid) for point_name in POINTS}


def choose_origin(points, origin_mode):
    """
    选择相对坐标原点。
    Choose the origin for relative coordinates.
    """
    hip_mid = midpoint(points["left_hip"], points["right_hip"])
    if origin_mode == "hip":
        return hip_mid, "hip"
    if points["center"] is not None:
        return points["center"], "center"
    return hip_mid, "hip_fallback"


def choose_scale(points, scale_mode):
    """
    选择身体尺度，降低人与镜头距离不同造成的影响。
    Choose a body scale to reduce camera-distance effects.
    """
    shoulder_mid = midpoint(points["left_shoulder"], points["right_shoulder"])
    hip_mid = midpoint(points["left_hip"], points["right_hip"])
    candidates = {
        "torso": distance(shoulder_mid, hip_mid),
        "shoulder": distance(points["left_shoulder"], points["right_shoulder"]),
        "hip": distance(points["left_hip"], points["right_hip"]),
    }

    preferred = candidates[scale_mode]
    if math.isfinite(preferred) and preferred > 0:
        return preferred, scale_mode

    for fallback_name in ("torso", "shoulder", "hip"):
        fallback = candidates[fallback_name]
        if math.isfinite(fallback) and fallback > 0:
            return fallback, f"{fallback_name}_fallback"
    return math.nan, "missing"


def normalized_point(point, origin, scale):
    """
    将像素点转换为身体相对归一化坐标。
    Convert a pixel point into body-relative normalized coordinates.
    """
    if point is None or origin is None or not math.isfinite(scale) or scale <= 0:
        return (math.nan, math.nan)
    return ((point[0] - origin[0]) / scale, (point[1] - origin[1]) / scale)


def normalized_row(row, origin_mode, scale_mode, require_valid=False):
    """
    对一帧做身体相对归一化，并计算角度特征。
    Normalize one frame into body-relative coordinates and compute angle features.
    nx = (x - origin_x) / scale, ny = (y - origin_y) / scale
    """
    points = collect_points(row, require_valid)
    origin, origin_used = choose_origin(points, origin_mode)
    scale, scale_used = choose_scale(points, scale_mode)
    normalization_valid = origin is not None and math.isfinite(scale) and scale > 0

    output = dict(row)
    output["normalization_valid"] = int(normalization_valid)
    output["normalization_origin"] = origin_used if origin is not None else "missing"
    output["normalization_scale_type"] = scale_used
    output["normalization_origin_x"] = format_float(origin[0]) if origin is not None else "nan"
    output["normalization_origin_y"] = format_float(origin[1]) if origin is not None else "nan"
    output["normalization_scale"] = format_float(scale)

    for point_name in POINTS:
        nx, ny = normalized_point(points[point_name], origin, scale)
        output[f"{point_name}_nx"] = format_float(nx)
        output[f"{point_name}_ny"] = format_float(ny)

    shoulder_mid = midpoint(points["left_shoulder"], points["right_shoulder"])
    hip_mid = midpoint(points["left_hip"], points["right_hip"])
    shoulder_angle = vector_angle(points["left_shoulder"], points["right_shoulder"])
    hip_angle = vector_angle(points["left_hip"], points["right_hip"])

    output["right_elbow_angle"] = format_float(joint_angle(points["right_shoulder"], points["right_elbow"], points["right_wrist"]))
    output["left_elbow_angle"] = format_float(joint_angle(points["left_shoulder"], points["left_elbow"], points["left_wrist"]))
    output["right_knee_angle"] = format_float(joint_angle(points["right_hip"], points["right_knee"], points["right_ankle"]))
    output["left_knee_angle"] = format_float(joint_angle(points["left_hip"], points["left_knee"], points["left_ankle"]))
    output["shoulder_line_angle"] = format_float(shoulder_angle)
    output["hip_line_angle"] = format_float(hip_angle)
    output["torso_angle"] = format_float(vector_angle(shoulder_mid, hip_mid))
    output["shoulder_hip_angle_diff"] = format_float(normalize_angle(shoulder_angle - hip_angle))

    return output


def frame_delta(prev_row, curr_row):
    """
    计算两行之间的帧间隔，缺失时默认为 1。
    Compute frame delta between rows; fall back to 1 when unavailable.
    """
    prev_frame = to_float(prev_row.get("frame_idx")) if prev_row else math.nan
    curr_frame = to_float(curr_row.get("frame_idx"))
    if math.isfinite(prev_frame) and math.isfinite(curr_frame) and curr_frame > prev_frame:
        return curr_frame - prev_frame
    return 1.0


def add_normalized_velocities(rows):
    """
    基于归一化坐标计算每帧速度，单位为 normalized units per frame。
    Compute velocities from normalized coordinates, in normalized units per frame.
    """
    prev_row = None
    for row in rows:
        delta = frame_delta(prev_row, row)
        for point_name in POINTS:
            x = to_float(row.get(f"{point_name}_nx"))
            y = to_float(row.get(f"{point_name}_ny"))
            px = to_float(prev_row.get(f"{point_name}_nx")) if prev_row else math.nan
            py = to_float(prev_row.get(f"{point_name}_ny")) if prev_row else math.nan
            if all(math.isfinite(value) for value in (x, y, px, py)):
                vx = (x - px) / delta
                vy = (y - py) / delta
                speed = math.hypot(vx, vy)
            else:
                vx = vy = speed = math.nan
            row[f"{point_name}_nvx"] = format_float(vx)
            row[f"{point_name}_nvy"] = format_float(vy)
            row[f"{point_name}_nspeed"] = format_float(speed)
        prev_row = row


def normalized_fieldnames(input_fieldnames):
    """
    生成输出 CSV 字段列表。
    Build output CSV fieldnames.
    """
    fields = list(input_fieldnames)
    extra_fields = [
        "normalization_valid",
        "normalization_origin",
        "normalization_scale_type",
        "normalization_origin_x",
        "normalization_origin_y",
        "normalization_scale",
    ]
    for point_name in POINTS:
        extra_fields.extend([f"{point_name}_nx", f"{point_name}_ny"])
    extra_fields.extend(ANGLE_FIELDS)
    for point_name in POINTS:
        extra_fields.extend([f"{point_name}_nvx", f"{point_name}_nvy", f"{point_name}_nspeed"])

    for field in extra_fields:
        if field not in fields:
            fields.append(field)
    return fields


def main():
    """
    归一化入口：读取 filtered CSV，输出 normalized CSV。
    Entry point: read filtered CSV and write normalized CSV.
    """
    args = parse_args()
    fieldnames, rows = read_csv(args.input)
    if not rows:
        raise RuntimeError(f"No rows found in {args.input}")

    output_rows = [
        normalized_row(
            row,
            origin_mode=args.origin,
            scale_mode=args.scale,
            require_valid=args.require_valid,
        )
        for row in rows
    ]
    add_normalized_velocities(output_rows)

    output_fields = normalized_fieldnames(fieldnames)
    write_csv(args.output, output_fields, output_rows)
    print("Normalized keypoints CSV:", args.output)
    print("Origin:", args.origin)
    print("Scale:", args.scale)
    print("Rows:", len(output_rows))


if __name__ == "__main__":
    main()

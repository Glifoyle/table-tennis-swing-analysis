# motion.py
"""
与运动学相关的小工具：
- 根据身体分节模型估计二维投影身体重心
- 过滤重心的异常跳变
- 在图像上绘制重心轨迹

Motion helpers:
- estimate projected body center of mass from a segmented body model
- reject abnormal center-of-mass jumps
- draw the center-of-mass trajectory
"""

import math
import cv2


LANDMARK_VISIBILITY_THRESH = 0.5
MIN_COM_MASS_COVERAGE = 0.6

# 身体部分係数。质量比参考授课资料中的 Matsui(1958) 男子平均值；
# 四肢的质量比在资料里是左右合计，这里拆成单侧。
# Body segment coefficients. Mass ratios follow the male mean values shown in
# the class material (Matsui, 1958); limb masses are split into left/right sides.
SEGMENT_MODEL = [
    {
        "name": "trunk",
        "proximal": "shoulder_mid",
        "distal": "hip_mid",
        "mass_ratio": 0.479,
        "com_ratio": 0.52,
    },
    {
        # MediaPipe 没有头顶/颈椎点，这里用肩中点到鼻尖近似头颈段。
        # MediaPipe has no head-top/neck marker, so shoulder-mid to nose is an approximation.
        "name": "head_neck",
        "proximal": "shoulder_mid",
        "distal": "nose",
        "mass_ratio": 0.044 + 0.033,
        "com_ratio": 0.55,
    },
    {
        "name": "right_upper_arm",
        "proximal": "right_shoulder",
        "distal": "right_elbow",
        "mass_ratio": 0.053 / 2,
        "com_ratio": 0.46,
    },
    {
        "name": "left_upper_arm",
        "proximal": "left_shoulder",
        "distal": "left_elbow",
        "mass_ratio": 0.053 / 2,
        "com_ratio": 0.46,
    },
    {
        "name": "right_forearm",
        "proximal": "right_elbow",
        "distal": "right_wrist",
        "mass_ratio": 0.030 / 2,
        "com_ratio": 0.41,
    },
    {
        "name": "left_forearm",
        "proximal": "left_elbow",
        "distal": "left_wrist",
        "mass_ratio": 0.030 / 2,
        "com_ratio": 0.41,
    },
    {
        "name": "right_hand",
        "proximal": "right_wrist",
        "distal": "right_index",
        "mass_ratio": 0.018 / 2,
        "com_ratio": 0.50,
    },
    {
        "name": "left_hand",
        "proximal": "left_wrist",
        "distal": "left_index",
        "mass_ratio": 0.018 / 2,
        "com_ratio": 0.50,
    },
    {
        "name": "right_thigh",
        "proximal": "right_hip",
        "distal": "right_knee",
        "mass_ratio": 0.200 / 2,
        "com_ratio": 0.42,
    },
    {
        "name": "left_thigh",
        "proximal": "left_hip",
        "distal": "left_knee",
        "mass_ratio": 0.200 / 2,
        "com_ratio": 0.42,
    },
    {
        "name": "right_shank",
        "proximal": "right_knee",
        "distal": "right_ankle",
        "mass_ratio": 0.107 / 2,
        "com_ratio": 0.41,
    },
    {
        "name": "left_shank",
        "proximal": "left_knee",
        "distal": "left_ankle",
        "mass_ratio": 0.107 / 2,
        "com_ratio": 0.41,
    },
    {
        "name": "right_foot",
        "proximal": "right_ankle",
        "distal": "right_foot",
        "mass_ratio": 0.038 / 2,
        "com_ratio": 0.50,
    },
    {
        "name": "left_foot",
        "proximal": "left_ankle",
        "distal": "left_foot",
        "mass_ratio": 0.038 / 2,
        "com_ratio": 0.50,
    },
]

LANDMARK_NAMES = {
    "nose": "NOSE",
    "right_index": "RIGHT_INDEX",
    "left_index": "LEFT_INDEX",
    "right_wrist": "RIGHT_WRIST",
    "left_wrist": "LEFT_WRIST",
    "right_elbow": "RIGHT_ELBOW",
    "left_elbow": "LEFT_ELBOW",
    "right_shoulder": "RIGHT_SHOULDER",
    "left_shoulder": "LEFT_SHOULDER",
    "right_hip": "RIGHT_HIP",
    "left_hip": "LEFT_HIP",
    "right_knee": "RIGHT_KNEE",
    "left_knee": "LEFT_KNEE",
    "right_ankle": "RIGHT_ANKLE",
    "left_ankle": "LEFT_ANKLE",
    "right_foot": "RIGHT_FOOT_INDEX",
    "left_foot": "LEFT_FOOT_INDEX",
}


def _landmark_point(landmarks, landmark_enum, img_w, img_h, visibility_thresh=LANDMARK_VISIBILITY_THRESH):
    """
    将单个 MediaPipe landmark 转换为像素坐标；低置信度或越界则返回 None。
    Convert one MediaPipe landmark into pixel coordinates; return None if low-confidence or out of bounds.
    """
    lm = landmarks[landmark_enum.value]
    if lm.visibility is not None and lm.visibility < visibility_thresh:
        return None

    x = lm.x * img_w
    y = lm.y * img_h
    if x < 0 or x >= img_w or y < 0 or y >= img_h:
        return None
    return (x, y)


def _midpoint(a, b):
    """
    计算两个点的中点；任一点缺失则返回 None。
    Compute the midpoint of two points; return None when either point is missing.
    """
    if a is None or b is None:
        return None
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def _segment_center(proximal, distal, ratio):
    """
    按资料中的内分点公式计算 segment 重心。
    Compute a segment center of mass using the internal-division formula.
    """
    if proximal is None or distal is None:
        return None
    return (
        proximal[0] + ratio * (distal[0] - proximal[0]),
        proximal[1] + ratio * (distal[1] - proximal[1]),
    )


def _collect_body_points(landmarks, img_w, img_h, PoseLandmarkEnum):
    """
    收集分节模型需要的 MediaPipe 点，并补出肩中点/髋中点。
    Collect MediaPipe points needed by the segment model and add shoulder/hip midpoints.
    """
    points = {}
    for point_name, landmark_name in LANDMARK_NAMES.items():
        points[point_name] = _landmark_point(
            landmarks,
            getattr(PoseLandmarkEnum, landmark_name),
            img_w,
            img_h,
        )

    points["shoulder_mid"] = _midpoint(points["left_shoulder"], points["right_shoulder"])
    points["hip_mid"] = _midpoint(points["left_hip"], points["right_hip"])
    return points


def get_center_of_mass_details(landmarks, img_w, img_h, PoseLandmarkEnum, min_mass_coverage=MIN_COM_MASS_COVERAGE):
    """
    用身体分节模型估计二维图像平面上的身体重心。
    Estimate projected body COM on the 2D image plane with a segmented body model.

    返回:
    - point: (x, y) 像素坐标，或 None
    - mass_coverage: 本帧参与计算的 segment 质量比总和 / 全模型质量比
    - segments_used: 实际参与计算的 segment 数量
    """
    if landmarks is None:
        return {
            "point": None,
            "mass_coverage": 0.0,
            "segments_used": 0,
            "segments_total": len(SEGMENT_MODEL),
        }

    points = _collect_body_points(landmarks, img_w, img_h, PoseLandmarkEnum)
    total_model_mass = sum(segment["mass_ratio"] for segment in SEGMENT_MODEL)
    weighted_x = 0.0
    weighted_y = 0.0
    used_mass = 0.0
    segments_used = 0

    for segment in SEGMENT_MODEL:
        proximal = points.get(segment["proximal"])
        distal = points.get(segment["distal"])
        segment_com = _segment_center(proximal, distal, segment["com_ratio"])
        if segment_com is None:
            continue

        mass = segment["mass_ratio"]
        weighted_x += mass * segment_com[0]
        weighted_y += mass * segment_com[1]
        used_mass += mass
        segments_used += 1

    mass_coverage = used_mass / total_model_mass if total_model_mass > 0 else 0.0
    if used_mass <= 0 or mass_coverage < min_mass_coverage:
        point = None
    else:
        point = (int(weighted_x / used_mass), int(weighted_y / used_mass))

    return {
        "point": point,
        "mass_coverage": mass_coverage,
        "segments_used": segments_used,
        "segments_total": len(SEGMENT_MODEL),
    }


def get_center_of_mass(landmarks, img_w, img_h, PoseLandmarkEnum):
    """
    返回二维投影身体重心的像素坐标，保留旧接口供调用方使用。
    Return projected body COM pixel coordinates while preserving the previous API.
    """
    return get_center_of_mass_details(landmarks, img_w, img_h, PoseLandmarkEnum)["point"]



def is_valid_jump(prev_center, new_center, max_jump=150):
    """
    简单的重心跳变过滤：
    - prev_center: 上一帧重心 (x, y) 或 None
    - new_center: 当前帧重心 (x, y)
    - max_jump: 允许的最大像素移动距离（默认 150 像素，可视情况调大/调小）
    """
    if new_center is None:
        return False

    if prev_center is None:
        # 第一帧永远接受
        return True

    dx = new_center[0] - prev_center[0]
    dy = new_center[1] - prev_center[1]
    dist = math.hypot(dx, dy)

    return dist <= max_jump


def draw_trajectory(frame, trajectory, color=(255, 0, 0), thickness=2):
    """
    在 frame 上把 trajectory 里的点连成线：
    - trajectory: [(x1, y1), (x2, y2), ...]
    """
    if len(trajectory) < 2:
        return

    for i in range(1, len(trajectory)):
        pt1 = trajectory[i - 1]
        pt2 = trajectory[i]
        cv2.line(frame, pt1, pt2, color, thickness)

# motion.py
"""
与运动学相关的小工具：
- 根据若干关节点计算“躯干重心”
- 过滤重心的异常跳变
- 在图像上绘制重心轨迹
"""

import math
import cv2


def get_center_of_mass(landmarks, img_w, img_h, PoseLandmarkEnum):
    """
    根据躯干 4 个点（左右肩 + 左右髋）估计“身体重心”（像素坐标）
    - landmarks: result.pose_landmarks.landmark
    - img_w, img_h: 图像宽高
    - PoseLandmarkEnum: pose_estimator.mp_pose.PoseLandmark
    """
    if landmarks is None:
        return None

    torso_points = [
        PoseLandmarkEnum.LEFT_SHOULDER,
        PoseLandmarkEnum.RIGHT_SHOULDER,
        PoseLandmarkEnum.LEFT_HIP,
        PoseLandmarkEnum.RIGHT_HIP,
    ]

    xs, ys = [], []

    for p in torso_points:
        lm = landmarks[p.value]  # PoseLandmark 是 IntEnum
        # 可见度太低的点直接忽略
        if lm.visibility is not None and lm.visibility < 0.5:
            continue

        x = lm.x * img_w
        y = lm.y * img_h

        # 越界的点也忽略（有时 Mediapipe 会给出 <0 或 >1 的坐标）
        if x < 0 or x >= img_w or y < 0 or y >= img_h:
            continue

        xs.append(x)
        ys.append(y)

    if not xs:
        return None

    cx = int(sum(xs) / len(xs))
    cy = int(sum(ys) / len(ys))
    return (cx, cy)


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

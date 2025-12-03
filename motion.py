# motion.py

# 从 MediaPipe 的关节点中取出：
# 左侧髋关节、右侧髋关节、左侧肩膀、右侧肩膀
# 计算它们的平均位置作为重心
# 并返回重心坐标

"""
motion.py

本模块用于处理与人体运动轨迹相关的逻辑，包括：

主要功能：
- get_center_of_mass():
    从 MediaPipe Pose 提取的关键点中计算人体重心坐标（支持可见性判断与多点加权）。
- is_valid_jump():
    用于判断两帧之间的重心点是否移动过大，用于过滤跳跃值异常的帧。
- smooth_trajectory():
    对重心轨迹进行滑动平均平滑处理，减少抖动。
- draw_trajectory():
    在图像帧上绘制平滑后的重心轨迹曲线。

适用于：
- 姿态分析
- 重心移动追踪
- 动作稳定性评估等任务

依赖：
- OpenCV (cv2)
- NumPy
"""


# motion.py
import cv2
import math
import numpy as np

# 参数设置
MAX_JUMP_DISTANCE = 100  # 最大允许跳跃距离（单位像素）
MIN_VALID_POINTS = 4     # 至少需要几个有效关键点才算合法
SMOOTH_WINDOW = 3        # 轨迹平滑滑动窗口大小

def get_center_of_mass(landmarks, img_w, img_h, PoseLandmark):
    """
    用 4 个点估计上半身“重心”：
    左右肩 + 左右髋，忽略 visibility 太低的点。
    返回 (cx, cy) 像素坐标；如果点太少，返回 None。
    """
    idxs = [
        PoseLandmark.LEFT_SHOULDER.value,
        PoseLandmark.RIGHT_SHOULDER.value,
        PoseLandmark.LEFT_HIP.value,
        PoseLandmark.RIGHT_HIP.value,
    ]

    xs, ys = [], []
    for idx in idxs:
        lm = landmarks[idx]
        if lm.visibility < 0.5:   # 看不清就不要
            continue
        xs.append(lm.x * img_w)
        ys.append(lm.y * img_h)

    if len(xs) < 2:   # 太少没法算
        return None

    cx = sum(xs) / len(xs)
    cy = sum(ys) / len(ys)
    return (int(cx), int(cy))

MAX_JUMP_PX = 250  # 或者 200、300 先试

def is_valid_jump(prev_center, new_center, max_jump_px = MAX_JUMP_PX):
    """
    判断重心是否“跳太远”，用来过滤掉明显的错误点。
    prev_center / new_center 都是 (x,y) 像素坐标。
    """
    if prev_center is None or new_center is None:
        return True

    dx = new_center[0] - prev_center[0]
    dy = new_center[1] - prev_center[1]
    dist = math.hypot(dx, dy)

    return dist <= max_jump_px

def smooth_trajectory(traj, window=SMOOTH_WINDOW):
    if len(traj) < window:
        return traj
    smoothed = []
    for i in range(len(traj)):
        pts = traj[max(0, i - window + 1): i + 1]
        mean_pt = tuple(np.mean(pts, axis=0).astype(int))
        smoothed.append(mean_pt)
    return smoothed

def draw_trajectory(frame, trajectory):
    smoothed = smooth_trajectory(trajectory)
    for i in range(1, len(smoothed)):
        cv2.line(frame, smoothed[i - 1], smoothed[i], (255, 0, 0), 2)

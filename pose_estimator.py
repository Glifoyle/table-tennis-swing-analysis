# pose_estimator.py

"""
pose_estimator.py

这个模块封装了对 MediaPipe Pose 的调用，提供了一个类 PoseEstimator,
用于在视频帧中执行姿态估计（人体关键点提取）并进行绘图。

主要功能：
- 使用 MediaPipe Pose 模型从图像中估计人体 33 个关键点。
- 将结果绘制在图像上供可视化使用。
- 可用于动作分析、重心计算、姿态追踪等下游任务。

类：
- PoseEstimator:包含姿态估计与绘图功能。

依赖：
- mediapipe
- OpenCV (cv2)
"""

import mediapipe as mp
import cv2

class PoseEstimator:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False, # 一定要 False，连续视频才会追踪
            model_complexity=1,
            smooth_landmarks=True, # ✅ 打开关键点时间平滑
            enable_segmentation=False,
            min_detection_confidence=0.6,  # 可以不用开到 0.9，这样失败帧少一点
            min_tracking_confidence=0.5,
        )

    def estimate(self, image_bgr):
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        return self.pose.process(image_rgb)

    def draw(self, image_bgr, result_pose):
        mp.solutions.drawing_utils.draw_landmarks(
            image_bgr, result_pose.pose_landmarks, self.mp_pose.POSE_CONNECTIONS
        )

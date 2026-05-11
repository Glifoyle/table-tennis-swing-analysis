# pose_estimator.py
"""
封装 MediaPipe Pose，负责：
- 初始化 Pose 模型
- 对 BGR 图像做姿态估计
- 在图像上绘制骨架
"""

import mediapipe as mp
import cv2


class PoseEstimator:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils

        # 如果你的 mediapipe 版本 drawing_styles 不兼容，也可以不用它
        # self.mp_drawing_styles = mp.solutions.drawing_styles

        # 用稍微高精度一点的配置
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,      # 视频流一定要 False
            model_complexity=2,           # 2 比 0 / 1 更准一些
            smooth_landmarks=True,        # 平滑关键点
            enable_segmentation=False,
            min_detection_confidence=0.8, #
            min_tracking_confidence=0.8, #
        )

    def estimate(self, image_bgr):
        """
        对整帧 BGR 图像做姿态估计，返回 MediaPipe 的 result 对象
        """
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = self.pose.process(image_rgb)
        return result

    def draw(self, image_bgr, result_pose):
        """
        在给定图像上绘制骨架（直接改原图）
        """
        if not result_pose or not result_pose.pose_landmarks:
            return

        # 为了兼容不同版本的 mediapipe，这里直接用 DrawingSpec
        landmark_spec = self.mp_drawing.DrawingSpec(thickness=2, circle_radius=2)
        connection_spec = self.mp_drawing.DrawingSpec(thickness=2)

        self.mp_drawing.draw_landmarks(
            image_bgr,
            result_pose.pose_landmarks,
            self.mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=landmark_spec,
            connection_drawing_spec=connection_spec,
        )

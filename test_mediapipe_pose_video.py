import cv2
import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,# 视频流模式
    model_complexity=1,# 模型复杂度
    enable_segmentation=False,# 启用分割
    min_detection_confidence=0.8,# 检测可信度阈值
    min_tracking_confidence=0.5, # 跟踪可信度阈值
    #smooth_landmarks=True, # 平滑关键点
)
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture("running_1.mp4")
# cap = cv2.VideoCapture("/Users/Username/Documents/Videos/tt_demo.mp4")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(image) # 处理图像
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    if results.pose_landmarks:
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        # 提取33个关键点
        h, w, _ = image.shape
        landmarks = results.pose_landmarks.landmark
        points = np.array([[lm.x * w, lm.y * h] for lm in landmarks])

        # 简单估计重心：取左右髋关节和肩膀的平均
        left_hip = points[mp_pose.PoseLandmark.LEFT_HIP.value]
        right_hip = points[mp_pose.PoseLandmark.RIGHT_HIP.value]
        left_shoulder = points[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        right_shoulder = points[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]

        center_of_mass = (left_hip + right_hip + left_shoulder + right_shoulder) / 4
        center_of_mass = tuple(center_of_mass.astype(int))

        cv2.circle(image, center_of_mass, 8, (0, 0, 255), -1)
        cv2.putText(image, "Center", center_of_mass, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    cv2.imshow("Pose with Center of Mass", image)
    if cv2.waitKey(25) & 0xFF == 27:  #调整视频播放速率
        break

cap.release()
cv2.destroyAllWindows()

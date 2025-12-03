import csv
import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO

# 初始化 YOLOv8 模型（跟踪）
model = YOLO("yolov8n.pt")

# 初始化 MediaPipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    enable_segmentation=False,
    min_detection_confidence=0.8,
    min_tracking_confidence=0.8,
)
mp_drawing = mp.solutions.drawing_utils

# 视频输入
cap = cv2.VideoCapture("serve.mp4")  # 
# cap = cv2.VideoCapture(0)  # 如果要使用摄像头
# cap = cv2.VideoCapture("running_1.mp4")  # 
#cap = cv2.VideoCapture("running_2.mp4")  # 如果要使用

# 获取原视频的宽高和帧率
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

# 初始化输出对象（保存为MP4）
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 或 'XVID', 'MJPG', 'avc1'
out = cv2.VideoWriter('output_analysis_0.mp4', fourcc, fps, (width, height))
csv_file = open('center_of_mass.csv', 'w', newline='')
csv_writer = csv.writer(csv_file)
csv_writer.writerow(['frame', 'center_x', 'center_y'])  # 表头


# ===== 初始化 =====
candidate_counter = {}
stable_threshold = 5
TARGET_ID = None

trajectory = []  # 重心轨迹点
foot_contacts = []  # 脚掌落地点

prev_left_y = None
prev_right_y = None

# 主循环
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, persist=True, tracker="bytetrack.yaml")[0]

    if results.boxes is None or results.boxes.id is None:
        continue

    ids = results.boxes.id.int().tolist()
    boxes = results.boxes.xyxy.cpu().numpy()

    # 动态主角判断
    for box, id in zip(boxes, ids):
        x1, y1, x2, y2 = box.astype(int)
        person_roi = frame[y1:y2, x1:x2]
        image_rgb = cv2.cvtColor(person_roi, cv2.COLOR_BGR2RGB)
        result_pose = pose.process(image_rgb)

        if result_pose.pose_landmarks:
            candidate_counter[id] = candidate_counter.get(id, 0) + 1
            if candidate_counter[id] >= stable_threshold and TARGET_ID is None:
                TARGET_ID = id

    # 主角动作处理
    for box, id in zip(boxes, ids):
        if id != TARGET_ID:
            continue

        x1, y1, x2, y2 = box.astype(int)
        person_roi = frame[y1:y2, x1:x2]
        if person_roi.size == 0:
            continue

        image_rgb = cv2.cvtColor(person_roi, cv2.COLOR_BGR2RGB)
        result_pose = pose.process(image_rgb)
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        if result_pose.pose_landmarks:
            mp_drawing.draw_landmarks(image_bgr, result_pose.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            h_roi, w_roi, _ = image_bgr.shape
            landmarks = result_pose.pose_landmarks.landmark
            points = np.array([[lm.x * w_roi, lm.y * h_roi] for lm in landmarks])

            try:
                # ==== 重心 ====
                left_hip = points[mp_pose.PoseLandmark.LEFT_HIP.value]
                right_hip = points[mp_pose.PoseLandmark.RIGHT_HIP.value]
                left_shoulder = points[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
                right_shoulder = points[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
                center = (left_hip + right_hip + left_shoulder + right_shoulder) / 4
                center = tuple(center.astype(int))
                center_global = (center[0] + x1, center[1] + y1)
                
                csv_writer.writerow([int(cap.get(cv2.CAP_PROP_POS_FRAMES)), center_global[0], center_global[1]])

                trajectory.append(center_global)

                # 重心点
                cv2.circle(frame, center_global, 8, (0, 0, 255), -1)
                cv2.putText(frame, f"Center (ID {id})", center_global, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

                # ==== 脚落点检测 ====
                left_foot = points[mp_pose.PoseLandmark.LEFT_FOOT_INDEX.value]
                right_foot = points[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX.value]

                left_foot_global = (int(left_foot[0] + x1), int(left_foot[1] + y1))
                right_foot_global = (int(right_foot[0] + x1), int(right_foot[1] + y1))

                # 判断是否“落地”（y位置变化很小）
                if prev_left_y is not None and abs(left_foot[1] - prev_left_y) <3:
                    foot_contacts.append(left_foot_global)
                if prev_right_y is not None and abs(right_foot[1] - prev_right_y) < 3:
                    foot_contacts.append(right_foot_global)

                prev_left_y = left_foot[1]
                prev_right_y = right_foot[1]

            except Exception as e:
                print("Landmark error:", e)

        frame[y1:y2, x1:x2] = image_bgr
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # ==== 绘制轨迹和脚点 ====
    for i in range(1, len(trajectory)):
        cv2.line(frame, trajectory[i - 1], trajectory[i], (255, 0, 0), 2)

    for pt in foot_contacts:
        cv2.circle(frame, pt, 5, (0, 255, 255), -1)

    # 显示主角 ID
    if TARGET_ID is not None:
        cv2.putText(frame, f"Main ID: {TARGET_ID}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

    # 显示结果
    out.write(frame)  # 保存这一帧
    cv2.imshow("YOLOv8 + MediaPipe Pose + Center & Foot Tracking", frame)

    # 播放速度控制（25 毫秒 / 帧），调快调慢都可以
    if cv2.waitKey(15) & 0xFF == 27:
        break
    


cap.release()
out.release()
cv2.destroyAllWindows()
csv_file.close()


# 保存输出视频
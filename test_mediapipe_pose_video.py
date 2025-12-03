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
    model_complexity=1,# 使用更快的模型
    enable_segmentation=False,
    min_detection_confidence = 0.9,
    min_tracking_confidence = 0.9,
)
mp_drawing = mp.solutions.drawing_utils

# 打开视频
cap = cv2.VideoCapture("running_2.mp4")
#cap = cv2.VideoCapture("serve.mp4")
#cap = cv2.VideoCapture(0)  # 如果要使用摄像头
#cap = cv2.VideoCapture("running_1.mp4")

candidate_counter = {}
stable_threshold = 5  # 连续识别成功5次才设为主角
TARGET_ID = None  # 初始主角为 None
#重心坐标
trajectory = []


while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # 跟踪当前帧
    results = model.track(frame, persist=True, tracker="bytetrack.yaml")[0]

    # 如果没检测到人，跳过
    if results.boxes is None or results.boxes.id is None:
        continue

    ids = results.boxes.id.int().tolist()
    boxes = results.boxes.xyxy.cpu().numpy()

    # 自动选择画面中心最近的 ID 作为主角（只运行一次）
    # if TARGET_ID is None:
    #     cx = frame.shape[1] // 2
    #     cy = frame.shape[0] // 2
    #     min_dist = float("inf")
    #     for box, id in zip(boxes, ids):
    #         x1, y1, x2, y2 = box.astype(int)
    #         box_cx = (x1 + x2) // 2
    #         box_cy = (y1 + y2) // 2
    #         dist = np.linalg.norm([box_cx - cx, box_cy - cy])
            
    #         if dist < min_dist:
    #             min_dist = dist
    #             TARGET_ID = id
    
    

    # 自动选择主角
    for box, id in zip(boxes, ids):
        x1, y1, x2, y2 = box.astype(int)
        person_roi = frame[y1:y2, x1:x2]
        image_rgb = cv2.cvtColor(person_roi, cv2.COLOR_BGR2RGB)
        result_pose = pose.process(image_rgb)
        
        if result_pose.pose_landmarks:
            candidate_counter[id] = candidate_counter.get(id, 0) + 1

            if candidate_counter[id] >= stable_threshold and TARGET_ID is None:
                TARGET_ID = id

            # 一旦有 ID 连续识别成功到一定帧数，就确定为主角
            # if candidate_counter[id] >= stable_threshold:
            #     TARGET_ID = id
            #     stable_target = id
                

    for box, id in zip(boxes, ids):
        if id != TARGET_ID:
            continue

        x1, y1, x2, y2 = box.astype(int)
        person_roi = frame[y1:y2, x1:x2]

        if person_roi.size == 0:
            continue

        # MediaPipe Pose
        image_rgb = cv2.cvtColor(person_roi, cv2.COLOR_BGR2RGB)
        result_pose = pose.process(image_rgb)
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        if result_pose.pose_landmarks:
            mp_drawing.draw_landmarks(image_bgr, result_pose.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            h_roi, w_roi, _ = image_bgr.shape
            landmarks = result_pose.pose_landmarks.landmark
            points = np.array([[lm.x * w_roi, lm.y * h_roi] for lm in landmarks])

            try:
                left_hip = points[mp_pose.PoseLandmark.LEFT_HIP.value]
                right_hip = points[mp_pose.PoseLandmark.RIGHT_HIP.value]
                left_shoulder = points[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
                right_shoulder = points[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]

                center_of_mass_roi = (left_hip + right_hip + left_shoulder + right_shoulder) / 4
                center_of_mass_roi = tuple(center_of_mass_roi.astype(int))
                center_of_mass_global = (center_of_mass_roi[0] + x1, center_of_mass_roi[1] + y1)

                # 重心点
                cv2.circle(frame, center_of_mass_global, 8, (0, 0, 255), -1)
                cv2.putText(frame, f"Center (ID {id})", center_of_mass_global, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                # 画出重心轨迹
                trajectory.append(center_of_mass_global)

            except Exception as e:
                print("Landmark error:", e)

        # 把骨架 ROI 合并回去
        frame[y1:y2, x1:x2] = image_bgr
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    # 画轨迹 
    for i in range(1, len(trajectory)):
        cv2.line(frame, trajectory[i - 1], trajectory[i], (255, 0, 0), 2)

    cv2.imshow("YOLOv8 Track + MediaPipe Pose", frame)
    # 检测按键退出
    if cv2.waitKey(15) & 0xFF == 27:# 播放速度调整
        break

cap.release()
cv2.destroyAllWindows()

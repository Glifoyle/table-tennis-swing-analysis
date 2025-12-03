
#mediapipe_main.py

# main.py
import cv2
from ultralytics import YOLO

from pose_estimator import PoseEstimator
from target_selector import select_stable_target
from person_processor import process_target_person
from motion import draw_trajectory

# 初始化
model = YOLO("yolov8n.pt")
pose_estimator = PoseEstimator()
cap = cv2.VideoCapture("serve.mp4")

trajectory = []
candidate_counter = {}
TARGET_ID = None
stable_threshold = 5

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, persist=True, tracker="bytetrack.yaml")[0]
    if results.boxes is None or results.boxes.id is None:
        continue

    TARGET_ID = select_stable_target(results, frame, pose_estimator, candidate_counter, TARGET_ID, stable_threshold)
    process_target_person(frame, results, TARGET_ID, pose_estimator, trajectory)
    draw_trajectory(frame, trajectory)

    cv2.imshow("Pose Tracking", frame)
    if cv2.waitKey(15) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

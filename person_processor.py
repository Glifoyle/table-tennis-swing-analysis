# person_processor.py
import cv2
from motion import get_center_of_mass, is_valid_jump

def process_target_person(frame, results, TARGET_ID, pose_estimator, trajectory):
    ids = results.boxes.id.int().tolist()
    boxes = results.boxes.xyxy.cpu().numpy()

    for box, id in zip(boxes, ids):
        if id != TARGET_ID:
            continue

        x1, y1, x2, y2 = box.astype(int)
        roi = frame[y1:y2, x1:x2]
        result = pose_estimator.estimate(roi)
        
        if not result.pose_landmarks:
            # 这一帧没识别到骨架，直接跳过
            continue

        if result.pose_landmarks:
            pose_estimator.draw(roi, result)
            h, w, _ = roi.shape
            center = get_center_of_mass(result.pose_landmarks.landmark, w, h, pose_estimator.mp_pose.PoseLandmark)
            if center:
                center_global = (center[0] + x1, center[1] + y1)
                
                if is_valid_jump(trajectory[-1] if trajectory else None, center_global):
                    trajectory.append(center_global)
                    cv2.circle(frame, center_global, 6, (0, 0, 255), -1)
                    cv2.putText(frame, f"Center (ID {id})", center_global,
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                else:
                    print(f"⚠️ 重心跳跃异常，跳过点：{center_global}")

        frame[y1:y2, x1:x2] = roi
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

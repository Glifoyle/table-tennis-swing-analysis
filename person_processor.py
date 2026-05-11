# person_processor.py
import cv2
from motion import get_center_of_mass, is_valid_jump


def _extract_arm_points(landmarks, img_w, img_h, PoseLandmarkEnum, arm_side="right", visibility_thresh=0.5):
    """
    把指定侧（left/right）手臂的肩/肘/腕像素坐标取出来，不可用的点返回 None
    """
    side = "right" if str(arm_side).lower().startswith("r") else "left"
    if side == "right":
        target_points = [
            ("shoulder", PoseLandmarkEnum.RIGHT_SHOULDER),
            ("elbow", PoseLandmarkEnum.RIGHT_ELBOW),
            ("wrist", PoseLandmarkEnum.RIGHT_WRIST),
        ]
    else:
        target_points = [
            ("shoulder", PoseLandmarkEnum.LEFT_SHOULDER),
            ("elbow", PoseLandmarkEnum.LEFT_ELBOW),
            ("wrist", PoseLandmarkEnum.LEFT_WRIST),
        ]

    points = {}
    for name, lm_enum in target_points:
        lm = landmarks[lm_enum.value]
        # 可见度不足就放弃这个点
        if lm.visibility is not None and lm.visibility < visibility_thresh:
            points[name] = None
            continue

        x = int(lm.x * img_w)
        y = int(lm.y * img_h)
        if x < 0 or x >= img_w or y < 0 or y >= img_h:
            points[name] = None
        else:
            points[name] = (x, y)

    # 如果三个点都不可用，就返回 None
    if not any(points.values()):
        return None
    return points


def _smooth_arm_points(prev_points, new_points, alpha=0.5):
    """
    对手臂三个关键点做平滑；缺失点会沿用上一帧
    """
    if prev_points is None:
        return new_points

    smoothed = {}
    for key in ["shoulder", "elbow", "wrist"]:
        curr = new_points.get(key)
        prev = prev_points.get(key)
        if curr is None:
            smoothed[key] = prev
        elif prev is None:
            smoothed[key] = curr
        else:
            cx, cy = curr
            px, py = prev
            sx = int(px * (1 - alpha) + cx * alpha)
            sy = int(py * (1 - alpha) + cy * alpha)
            smoothed[key] = (sx, sy)
    return smoothed


def _draw_arm(frame, arm_points, color=(0, 165, 255)):
    """
    在图像上画出指定手臂的三个关键点和连线
    """
    shoulder = arm_points.get("shoulder")
    elbow = arm_points.get("elbow")
    wrist = arm_points.get("wrist")

    if shoulder and elbow:
        cv2.line(frame, shoulder, elbow, color, 2)
    if elbow and wrist:
        cv2.line(frame, elbow, wrist, color, 2)

    for name, pt in arm_points.items():
        if pt is None:
            continue
        cv2.circle(frame, pt, 5, color, -1)
        cv2.putText(frame, name, (pt[0] + 6, pt[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)


def process_target_person(frame, results, TARGET_ID, pose_estimator, trajectory, arm_history=None, arm_side="right"):
    """
    对当前帧中的目标人物进行处理：
    - 在整帧上做 Mediapipe Pose
    - 绘制骨架
    - 计算并更新重心轨迹
    - 选出 TARGET_ID 对应的 YOLO 框，仅用于显示绿色框
    """

    # 1. 先对整帧做姿态估计（不再裁剪 ROI）
    pose_result = pose_estimator.estimate(frame)

    if not pose_result.pose_landmarks:
        # 这一帧没识别到骨架，直接返回
        return

    # 2. 在整帧上画骨架
    pose_estimator.draw(frame, pose_result)

    h, w, _ = frame.shape

    # 3. 计算躯干重心（像素坐标）
    center_raw = get_center_of_mass(
        pose_result.pose_landmarks.landmark,
        w,
        h,
        pose_estimator.mp_pose.PoseLandmark,
    )

    if center_raw is None:
        return

    # 4. 对重心做一点平滑（减少抖动）
    prev_center = trajectory[-1] if trajectory else None
    if prev_center is not None:
        alpha = 0.4  # 0~1，越大越跟随当前帧，越小越平滑
        cx = int(prev_center[0] * (1 - alpha) + center_raw[0] * alpha)
        cy = int(prev_center[1] * (1 - alpha) + center_raw[1] * alpha)
        center = (cx, cy)
    else:
        center = center_raw

    # 5. 过滤异常跳变
    if is_valid_jump(prev_center, center):
        trajectory.append(center)
        cv2.circle(frame, center, 6, (0, 0, 255), -1)
        cv2.putText(
            frame,
            f"Center (ID {TARGET_ID})",
            center,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
        )
    else:
        print(f"⚠️ 重心跳跃异常，跳过点：{center}")

    # 6. 手臂三个关键点（肩/肘/腕）追踪与绘制
    if arm_history is not None:
        arm_points = _extract_arm_points(
            pose_result.pose_landmarks.landmark,
            w,
            h,
            pose_estimator.mp_pose.PoseLandmark,
            arm_side=arm_side,
        )
        if arm_points:
            prev_arm = arm_history[-1] if arm_history else None
            arm_points = _smooth_arm_points(prev_arm, arm_points)
            arm_history.append(arm_points)
            _draw_arm(frame, arm_points)

    # 7. 用 YOLO 的框只负责画绿色矩形（方便确认跟踪到的是谁）
    if results.boxes is not None and results.boxes.id is not None and TARGET_ID is not None:
        ids = results.boxes.id.int().tolist()
        boxes = results.boxes.xyxy.cpu().numpy()

        for box, pid in zip(boxes, ids):
            if pid == TARGET_ID:
                x1, y1, x2, y2 = box.astype(int)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                break

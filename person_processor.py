import cv2
import math

from motion import get_center_of_mass_details, is_valid_jump


ROI_EXPAND_RATIO = 0.18
ARM_VISIBILITY_THRESH = 0.55
KEYPOINT_VISIBILITY_THRESH = 0.5
MAX_ARM_STALE_FRAMES = 10

TRACKED_LANDMARKS = {
    "right_wrist": "RIGHT_WRIST",
    "right_elbow": "RIGHT_ELBOW",
    "left_wrist": "LEFT_WRIST",
    "left_elbow": "LEFT_ELBOW",
    "right_shoulder": "RIGHT_SHOULDER",
    "left_shoulder": "LEFT_SHOULDER",
    "right_hip": "RIGHT_HIP",
    "left_hip": "LEFT_HIP",
    "right_knee": "RIGHT_KNEE",
    "left_knee": "LEFT_KNEE",
    "right_ankle": "RIGHT_ANKLE",
    "left_ankle": "LEFT_ANKLE",
    "right_foot": "RIGHT_FOOT_INDEX",
    "left_foot": "LEFT_FOOT_INDEX",
}

KEYPOINT_CSV_FIELDS = [
    "video",
    "frame_idx",
    "target_id",
    "target_locked",
    "pose_valid",
]
for _name in TRACKED_LANDMARKS:
    KEYPOINT_CSV_FIELDS.extend(
        [
            f"{_name}_x",
            f"{_name}_y",
            f"{_name}_visibility",
            f"{_name}_valid",
        ]
    )
KEYPOINT_CSV_FIELDS.extend(
    [
        "center_x",
        "center_y",
        "center_valid",
        "center_mass_coverage",
        "center_segments_used",
    ]
)


def make_empty_keypoint_row(video_path="", frame_idx=None, target_id=None, target_locked=False, pose_valid=False):
    """
    生成一行空关键点数据，保证每一帧都会写入 CSV。
    Create an empty keypoint row so every video frame has one CSV record.
    """
    row = {
        "video": video_path,
        "frame_idx": "" if frame_idx is None else frame_idx,
        "target_id": "" if target_id is None else target_id,
        "target_locked": int(bool(target_locked)),
        "pose_valid": int(bool(pose_valid)),
        "center_x": "nan",
        "center_y": "nan",
        "center_valid": 0,
        "center_mass_coverage": "0.0000",
        "center_segments_used": 0,
    }
    for name in TRACKED_LANDMARKS:
        row[f"{name}_x"] = "nan"
        row[f"{name}_y"] = "nan"
        row[f"{name}_visibility"] = "nan"
        row[f"{name}_valid"] = 0
    return row


def _get_target_box(results, target_id):
    """
    找到 ByteTrack 锁定的目标人物框。
    Find the bounding box for the ByteTrack-locked target person.
    """
    if target_id is None or results.boxes is None or results.boxes.id is None:
        return None

    ids = results.boxes.id.int().tolist()
    boxes = results.boxes.xyxy.cpu().numpy()

    for box, pid in zip(boxes, ids):
        if pid == target_id:
            return box.astype(int)
    return None


def _expanded_crop(frame, box, expand_ratio=ROI_EXPAND_RATIO):
    """
    在 YOLO 框外扩一点再裁剪，避免手腕/球拍挥出检测框时被切掉。
    Expand the YOLO box before cropping so fast hands/rackets are less likely to be cut off.
    """
    frame_h, frame_w = frame.shape[:2]
    x1, y1, x2, y2 = box
    box_w = max(1, x2 - x1)
    box_h = max(1, y2 - y1)
    pad_x = int(box_w * expand_ratio)
    pad_y = int(box_h * expand_ratio)

    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(frame_w, x2 + pad_x)
    y2 = min(frame_h, y2 + pad_y)

    if x2 <= x1 or y2 <= y1:
        return None, None
    return frame[y1:y2, x1:x2], (x1, y1, x2, y2)


def _landmark_to_pixel(landmarks, landmark_enum, img_w, img_h, offset, visibility_thresh):
    """
    把 MediaPipe 的归一化关键点转换成整帧像素坐标。
    Convert a normalized MediaPipe landmark into full-frame pixel coordinates.
    """
    lm = landmarks[landmark_enum.value]
    if lm.visibility is not None and lm.visibility < visibility_thresh:
        return None

    x = int(lm.x * img_w)
    y = int(lm.y * img_h)
    if x < 0 or x >= img_w or y < 0 or y >= img_h:
        return None

    ox, oy = offset
    return (x + ox, y + oy)


def _landmark_to_record(landmarks, landmark_enum, img_w, img_h, offset, visibility_thresh):
    """
    把单个关键点整理成 CSV 记录字段，并保留 visibility/valid。
    Convert one landmark into CSV fields while preserving visibility and valid flags.
    """
    lm = landmarks[landmark_enum.value]
    visibility = lm.visibility if lm.visibility is not None else 1.0
    x = lm.x * img_w
    y = lm.y * img_h
    valid = (
        visibility >= visibility_thresh
        and x >= 0
        and x < img_w
        and y >= 0
        and y < img_h
    )

    if not valid:
        return {
            "x": "nan",
            "y": "nan",
            "visibility": visibility,
            "valid": 0,
        }

    ox, oy = offset
    return {
        "x": x + ox,
        "y": y + oy,
        "visibility": visibility,
        "valid": 1,
    }


def _fill_keypoint_row(row, landmarks, img_w, img_h, PoseLandmarkEnum, offset, center_raw, center_details=None):
    """
    将需要跟踪的身体关键点写入当前帧的 CSV 行。
    Fill the current CSV row with the tracked body keypoints.
    """
    for name, landmark_name in TRACKED_LANDMARKS.items():
        record = _landmark_to_record(
            landmarks,
            getattr(PoseLandmarkEnum, landmark_name),
            img_w,
            img_h,
            offset,
            KEYPOINT_VISIBILITY_THRESH,
        )
        row[f"{name}_x"] = record["x"]
        row[f"{name}_y"] = record["y"]
        row[f"{name}_visibility"] = record["visibility"]
        row[f"{name}_valid"] = record["valid"]

    if center_raw is not None:
        row["center_x"] = center_raw[0]
        row["center_y"] = center_raw[1]
        row["center_valid"] = 1
    if center_details is not None:
        row["center_mass_coverage"] = f"{center_details['mass_coverage']:.4f}"
        row["center_segments_used"] = center_details["segments_used"]


def _distance(a, b):
    if a is None or b is None:
        return None
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _estimate_body_scale(landmarks, img_w, img_h, PoseLandmarkEnum, offset):
    """
    用肩宽/躯干长度估计当前画面里人的尺度，用来设置自适应跳变阈值。
    Estimate body scale from shoulder width/torso length for adaptive jump thresholds.
    """
    left_shoulder = _landmark_to_pixel(
        landmarks, PoseLandmarkEnum.LEFT_SHOULDER, img_w, img_h, offset, 0.45
    )
    right_shoulder = _landmark_to_pixel(
        landmarks, PoseLandmarkEnum.RIGHT_SHOULDER, img_w, img_h, offset, 0.45
    )
    left_hip = _landmark_to_pixel(
        landmarks, PoseLandmarkEnum.LEFT_HIP, img_w, img_h, offset, 0.45
    )
    right_hip = _landmark_to_pixel(
        landmarks, PoseLandmarkEnum.RIGHT_HIP, img_w, img_h, offset, 0.45
    )

    scales = []
    shoulder_width = _distance(left_shoulder, right_shoulder)
    if shoulder_width:
        scales.append(shoulder_width)

    if left_shoulder and right_shoulder and left_hip and right_hip:
        shoulder_mid = (
            (left_shoulder[0] + right_shoulder[0]) // 2,
            (left_shoulder[1] + right_shoulder[1]) // 2,
        )
        hip_mid = (
            (left_hip[0] + right_hip[0]) // 2,
            (left_hip[1] + right_hip[1]) // 2,
        )
        torso_len = _distance(shoulder_mid, hip_mid)
        if torso_len:
            scales.append(torso_len)

    return max(scales) if scales else max(img_w, img_h) * 0.18


def _extract_arm_points(
    landmarks,
    img_w,
    img_h,
    PoseLandmarkEnum,
    offset=(0, 0),
    arm_side="right",
    visibility_thresh=ARM_VISIBILITY_THRESH,
):
    """
    把指定侧（left/right）手臂的肩/肘/腕像素坐标取出来，不可用的点返回 None
    Extract shoulder/elbow/wrist pixels for the selected arm; unavailable points become None.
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
        points[name] = _landmark_to_pixel(
            landmarks,
            lm_enum,
            img_w,
            img_h,
            offset,
            visibility_thresh,
        )

    # 如果三个点都不可用，就返回 None。
    # If all three points are unavailable, return None.
    if not any(points.values()):
        return None
    return points


def _reject_unphysical_arm_points(prev_points, new_points, body_scale):
    """
    过滤几毫秒内不可能完成的跳变，尤其是高速挥拍时常见的手腕飞点。
    Reject impossible frame-to-frame jumps, especially wrist spikes during fast swings.
    """
    if prev_points is None:
        return new_points

    max_jumps = {
        "shoulder": max(35, body_scale * 0.45),
        "elbow": max(50, body_scale * 0.9),
        "wrist": max(70, body_scale * 1.35),
    }

    filtered = {}
    for key, curr in new_points.items():
        prev = prev_points.get(key)
        dist = _distance(prev, curr)
        if curr is not None and dist is not None and dist > max_jumps[key]:
            filtered[key] = None
        else:
            filtered[key] = curr

    shoulder = filtered.get("shoulder") or prev_points.get("shoulder")
    elbow = filtered.get("elbow") or prev_points.get("elbow")
    wrist = filtered.get("wrist") or prev_points.get("wrist")

    upper_arm = _distance(shoulder, elbow)
    forearm = _distance(elbow, wrist)
    max_limb_len = max(80, body_scale * 1.65)

    if upper_arm is not None and upper_arm > max_limb_len:
        filtered["elbow"] = None
    if forearm is not None and forearm > max_limb_len:
        filtered["wrist"] = None

    return filtered


def _smooth_arm_points(prev_points, new_points, alpha=0.45):
    """
    对手臂三个关键点做平滑；缺失点会沿用上一帧
    Smooth arm landmarks; missing points reuse the recent previous value.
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


def _get_recent_arm_points(arm_history, frame_idx, target_id, max_stale_frames=MAX_ARM_STALE_FRAMES):
    """
    只复用最近几帧、且同一个目标 ID 的手臂状态。
    这样切镜头/长时间遮挡后不会被很久以前的点拉偏。
    Reuse arm state only when it is recent and belongs to the same target ID.
    This avoids dragging old points across scene cuts or long occlusions.
    """
    if not arm_history:
        return None

    last_entry = arm_history[-1]
    if isinstance(last_entry, dict) and "points" in last_entry:
        last_frame_idx = last_entry.get("frame_idx")
        last_target_id = last_entry.get("target_id")
        if frame_idx is None or last_frame_idx is None:
            return None
        if frame_idx - last_frame_idx > max_stale_frames:
            return None
        if target_id is not None and last_target_id != target_id:
            return None
        return last_entry["points"]

    return last_entry


def _draw_arm(frame, arm_points, color=(0, 165, 255)):
    """
    在图像上画出指定手臂的三个关键点和连线
    Draw the selected arm keypoints and connecting bones on the frame.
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


def process_target_person(
    frame,
    results,
    TARGET_ID,
    pose_estimator,
    trajectory,
    arm_history=None,
    arm_side="right",
    video_path="",
    frame_idx=None,
):
    """
    对当前帧中的目标人物进行处理：
    - 只裁剪 YOLO/ByteTrack 锁定的目标人物 ROI 做 Mediapipe Pose
    - 绘制骨架
    - 用身体分节模型估计并更新二维投影身体重心轨迹
    - 直接绘制当前帧识别到的手臂关键点，避免可视化线条被旧帧拖住

    Process the target person in the current frame:
    - crop only the YOLO/ByteTrack-locked target ROI for MediaPipe Pose
    - draw the skeleton
    - estimate and update the projected body COM trajectory with a segment model
    - draw current-frame arm landmarks directly to avoid stale visualization
    """

    keypoint_row = make_empty_keypoint_row(
        video_path=video_path,
        frame_idx=frame_idx,
        target_id=TARGET_ID,
        target_locked=TARGET_ID is not None,
    )

    target_box = _get_target_box(results, TARGET_ID)
    if target_box is None:
        return keypoint_row

    crop, crop_box = _expanded_crop(frame, target_box)
    if crop is None or crop_box is None or crop.size == 0:
        return keypoint_row

    x1, y1, x2, y2 = crop_box

    # 1. 只对目标人物 ROI 做姿态估计，减少背景/其他人干扰。
    # 1. Run pose estimation only inside the target ROI to reduce background/other-person noise.
    pose_result = pose_estimator.estimate(crop)

    if not pose_result.pose_landmarks:
        # 这一帧没识别到骨架，直接返回。
        # No skeleton was found in this frame, so return the empty row.
        cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 80, 80), 2)
        return keypoint_row

    keypoint_row["pose_valid"] = 1

    # 2. 在 ROI 上画骨架，再合回原图。
    # 2. Draw the skeleton inside the ROI, then paste the ROI back into the full frame.
    pose_estimator.draw(crop, pose_result)
    frame[y1:y2, x1:x2] = crop

    h, w = crop.shape[:2]
    offset = (x1, y1)
    body_scale = _estimate_body_scale(
        pose_result.pose_landmarks.landmark,
        w,
        h,
        pose_estimator.mp_pose.PoseLandmark,
        offset,
    )

    # 3. 用身体分节模型计算 ROI 内二维投影身体重心，再转回整帧坐标。
    # 3. Estimate projected body COM inside the ROI with the segment model, then convert to full-frame coordinates.
    center_details = get_center_of_mass_details(
        pose_result.pose_landmarks.landmark,
        w,
        h,
        pose_estimator.mp_pose.PoseLandmark,
    )

    center_raw = None
    center_roi = center_details["point"]
    if center_roi is not None:
        center_raw = (center_roi[0] + x1, center_roi[1] + y1)

    _fill_keypoint_row(
        keypoint_row,
        pose_result.pose_landmarks.landmark,
        w,
        h,
        pose_estimator.mp_pose.PoseLandmark,
        offset,
        center_raw,
        center_details,
    )

    # 4. 对重心做一点平滑（减少抖动）。
    # 4. Lightly smooth the center of mass to reduce jitter.
    prev_center = trajectory[-1] if trajectory else None
    if center_raw is not None and prev_center is not None:
        alpha = 0.4  # 0~1，越大越跟随当前帧，越小越平滑 / larger follows current frame more.
        cx = int(prev_center[0] * (1 - alpha) + center_raw[0] * alpha)
        cy = int(prev_center[1] * (1 - alpha) + center_raw[1] * alpha)
        center = (cx, cy)
    else:
        center = center_raw

    # 5. 过滤异常跳变。
    # 5. Filter abnormal jumps before appending the trajectory point.
    if center is not None and is_valid_jump(prev_center, center, max_jump=max(120, body_scale * 1.15)):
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
    elif center is not None:
        print(f"重心跳跃异常，跳过点：{center}")

    # 6. 手臂三个关键点（肩/肘/腕）当前帧绘制。
    # 以前这里会复用/平滑旧帧手臂点，黄线可能和 MediaPipe 白线错开。
    # 现在黄线只画当前帧原始识别点；稳定性留给 CSV 后处理和平滑脚本。
    # 6. Draw current-frame arm landmarks: shoulder, elbow, and wrist.
    # Previously this reused/smoothed old arm points, which could visually drift from MediaPipe's white skeleton.
    # The yellow line now shows only current-frame raw detections; stability is handled later in CSV post-processing.
    if arm_history is not None:
        raw_arm_points = _extract_arm_points(
            pose_result.pose_landmarks.landmark,
            w,
            h,
            pose_estimator.mp_pose.PoseLandmark,
            offset=offset,
            arm_side=arm_side,
        )
        if raw_arm_points:
            arm_history.append(
                {
                    "frame_idx": frame_idx,
                    "target_id": TARGET_ID,
                    "points": raw_arm_points,
                }
            )
            _draw_arm(frame, raw_arm_points)

    # 7. 绿色框是原始 YOLO 人框，灰蓝框是给 MediaPipe 的扩展 ROI。
    # 7. Green is the original YOLO person box; gray-blue is the expanded MediaPipe ROI.
    bx1, by1, bx2, by2 = target_box
    cv2.rectangle(frame, (x1, y1), (x2, y2), (160, 120, 80), 1)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 255, 0), 2)

    return keypoint_row

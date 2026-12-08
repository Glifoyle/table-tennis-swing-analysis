from pathlib import Path
import argparse

import cv2
import time
from dataclasses import dataclass
from collections import defaultdict
import csv


VIDEO_DIRS = ("video_samples",)
DEFAULT_OUTPUT_DIR = "analysis_outputs"
DETECTION_SUMMARY_FIELDS = [
    "keypoint",
    "valid_frames",
    "total_frames",
    "person_detected_frames",
    "target_locked_frames",
    "pose_valid_frames",
    "longest_missing_gap",
    "overall_pct",
    "within_person_pct",
    "within_target_pct",
    "within_pose_pct",
    "quality",
    "feedback",
]

PRIMARY_ANALYSIS_POINTS = {
    "right_wrist",
    "right_elbow",
    "right_shoulder",
    "left_shoulder",
    "right_hip",
    "left_hip",
    "right_knee",
    "right_ankle",
    "center",
}


def resolve_video_path(video_arg: str) -> str:
    """
    支持三种写法：
    Resolve a video path from one of three supported forms:

    - python mediapipe_main.py IMG_0330.MOV
    - python mediapipe_main.py video_samples/IMG_0330.MOV
    - python mediapipe_main.py /完整路径/IMG_0330.MOV
    """
    candidate = Path(video_arg).expanduser()
    if candidate.exists():
        return str(candidate)

    for video_dir in VIDEO_DIRS:
        candidate = Path(video_dir) / video_arg
        if candidate.exists():
            return str(candidate)

    checked_dirs = ", ".join(["当前目录", *VIDEO_DIRS])
    raise FileNotFoundError(f"Cannot find video '{video_arg}' in {checked_dirs}")


def parse_args():
    """
    解析命令行参数。
    Parse command-line arguments.
    """
    parser = argparse.ArgumentParser(description="Track pose landmarks in a table tennis video.")
    parser.add_argument("video", nargs="?", default="IMG_0328.mp4", help="Video filename or path.")
    parser.add_argument("--no-display", action="store_true", help="Run analysis without opening a preview window.")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after this many frames.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Directory for CSV outputs.")
    return parser.parse_args()


def _as_int(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _pct(count, total):
    if total <= 0:
        return 0.0
    return count * 100.0 / total


def make_detection_stats(point_names):
    """
    初始化关键点检出率统计容器。
    Initialize counters for keypoint detection-rate statistics.
    """
    return {
        "point_names": list(point_names),
        "total_frames": 0,
        "person_detected_frames": 0,
        "target_locked_frames": 0,
        "pose_valid_frames": 0,
        "valid_counts": defaultdict(int),
        "current_missing_gaps": defaultdict(int),
        "longest_missing_gaps": defaultdict(int),
    }


def update_detection_stats(stats, row, person_detected):
    """
    用当前帧的关键点导出行更新检出率统计。
    Update detection-rate statistics from one exported keypoint row.
    """
    stats["total_frames"] += 1
    if person_detected:
        stats["person_detected_frames"] += 1
    if _as_int(row.get("target_locked")) == 1:
        stats["target_locked_frames"] += 1
    if _as_int(row.get("pose_valid")) == 1:
        stats["pose_valid_frames"] += 1

    target_locked = _as_int(row.get("target_locked")) == 1
    for point_name in stats["point_names"]:
        point_valid = _as_int(row.get(f"{point_name}_valid")) == 1
        if not target_locked:
            stats["current_missing_gaps"][point_name] = 0
            continue
        if point_valid:
            stats["valid_counts"][point_name] += 1
            stats["current_missing_gaps"][point_name] = 0
        else:
            # 只在目标已经锁定后统计连续缺失，避免开头等待锁定的帧污染结果。
            # Count missing gaps only after target lock, so startup frames do not pollute the result.
            stats["current_missing_gaps"][point_name] += 1
            stats["longest_missing_gaps"][point_name] = max(
                stats["longest_missing_gaps"][point_name],
                stats["current_missing_gaps"][point_name],
            )


def assess_keypoint_quality(point_name, within_target_pct, longest_missing_gap):
    """
    根据检出率和最长连续缺失帧数给出素材可用性判断。
    Assess keypoint usability from detection rate and longest missing gap.
    """
    is_primary = point_name in PRIMARY_ANALYSIS_POINTS
    if within_target_pct >= 90 and longest_missing_gap <= 5:
        return "core", "适合做主要分析指标 / suitable as a main analysis feature"
    if within_target_pct >= 85 and longest_missing_gap <= 10:
        return "usable", "可用，但建议看图确认缺失位置 / usable, but inspect missing locations"
    if within_target_pct >= 75 and longest_missing_gap <= 20:
        return "auxiliary", "建议只作辅助参考 / better as supporting evidence"
    if is_primary:
        return "caution", "核心点质量偏弱，建议重拍或换视角 / weak primary point; consider reshooting or another angle"
    return "caution", "缺失偏多，不建议作强结论 / too incomplete for strong conclusions"


def detection_summary_rows(stats):
    """
    将统计结果整理为可写入 CSV 的行。
    Convert accumulated detection statistics into CSV rows.
    """
    rows = []
    total = stats["total_frames"]
    person_total = stats["person_detected_frames"]
    target_total = stats["target_locked_frames"]
    pose_total = stats["pose_valid_frames"]
    for point_name in stats["point_names"]:
        valid = stats["valid_counts"][point_name]
        longest_missing_gap = stats["longest_missing_gaps"][point_name]
        within_target_pct = _pct(valid, target_total)
        quality, feedback = assess_keypoint_quality(point_name, within_target_pct, longest_missing_gap)
        rows.append(
            {
                "keypoint": point_name,
                "valid_frames": valid,
                "total_frames": total,
                "person_detected_frames": person_total,
                "target_locked_frames": target_total,
                "pose_valid_frames": pose_total,
                "longest_missing_gap": longest_missing_gap,
                "overall_pct": f"{_pct(valid, total):.2f}",
                "within_person_pct": f"{_pct(valid, person_total):.2f}",
                "within_target_pct": f"{within_target_pct:.2f}",
                "within_pose_pct": f"{_pct(valid, pose_total):.2f}",
                "quality": quality,
                "feedback": feedback,
            }
        )
    return rows


def dump_detection_summary(path, stats):
    """
    保存关键点检出率摘要。
    Save the keypoint detection-rate summary.
    """
    rows = detection_summary_rows(stats)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=DETECTION_SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def print_detection_summary(stats):
    """
    在终端打印关键点检出率摘要，方便快速判断视频可用性。
    Print detection rates to quickly judge whether a video is usable.
    """
    total = stats["total_frames"]
    person_total = stats["person_detected_frames"]
    target_total = stats["target_locked_frames"]
    pose_total = stats["pose_valid_frames"]
    print("\n=== Keypoint detection summary ===")
    print(f"frames: total={total}, person={person_total}, target_locked={target_total}, pose_valid={pose_total}")
    print(
        f"{'keypoint':18s} {'valid':>7s} {'all%':>8s} {'person%':>9s} "
        f"{'target%':>9s} {'pose%':>8s} {'max_gap':>8s} {'quality':>10s}"
    )
    for row in detection_summary_rows(stats):
        print(
            f"{row['keypoint']:18s} "
            f"{row['valid_frames']:7d} "
            f"{float(row['overall_pct']):8.2f} "
            f"{float(row['within_person_pct']):9.2f} "
            f"{float(row['within_target_pct']):9.2f} "
            f"{float(row['within_pose_pct']):8.2f} "
            f"{row['longest_missing_gap']:8d} "
            f"{row['quality']:>10s}"
        )

    print("\n=== Video usability feedback ===")
    print_video_usability_feedback(stats)


def print_video_usability_feedback(stats):
    """
    根据整段视频和核心点质量打印素材可用性反馈。
    Print video-level usability feedback from overall tracking and primary keypoint quality.
    """
    total = stats["total_frames"]
    target_pct = _pct(stats["target_locked_frames"], total)
    pose_pct = _pct(stats["pose_valid_frames"], total)
    rows = detection_summary_rows(stats)
    row_by_point = {row["keypoint"]: row for row in rows}

    primary_rows = [row_by_point[point] for point in PRIMARY_ANALYSIS_POINTS if point in row_by_point]
    primary_cautions = [row for row in primary_rows if row["quality"] == "caution"]
    primary_aux = [row for row in primary_rows if row["quality"] == "auxiliary"]

    if target_pct >= 95 and pose_pct >= 95 and not primary_cautions:
        print("Overall: 可作为分析素材；目标锁定和骨架检出都比较稳定。")
        print("Overall: usable for analysis; target tracking and pose detection are stable.")
    elif target_pct >= 90 and pose_pct >= 90:
        print("Overall: 基本可用，但需要避开低质量关节点或缺失集中的片段。")
        print("Overall: mostly usable, but avoid weak keypoints or long missing spans.")
    else:
        print("Overall: 不建议直接用于定量结论，优先重拍或换视角。")
        print("Overall: not recommended for quantitative conclusions; reshoot or change angle first.")

    if primary_aux:
        names = ", ".join(row["keypoint"] for row in primary_aux)
        print(f"Primary caution: {names} 只能谨慎使用，建议先看 before/after 图。")
    if primary_cautions:
        names = ", ".join(row["keypoint"] for row in primary_cautions)
        print(f"Primary weak points: {names} 不适合作主要指标。")

    supporting_rows = [row for row in rows if row["keypoint"] not in PRIMARY_ANALYSIS_POINTS]
    weak_supporting = [row for row in supporting_rows if row["quality"] == "caution"]
    if weak_supporting:
        names = ", ".join(row["keypoint"] for row in weak_supporting)
        print(f"Supporting only: {names} 缺失偏多，更适合作辅助观察。")

@dataclass
class TraceEvent:
    event_time_ns: int      # 事件时间戳 / event timestamp
    frame_idx: int          # 帧号，近似 packet timestamp / frame index as packet timestamp
    stage: str              # 处理阶段 / processing stage
    stream: str = ""        # 可选 stream id / optional stream id
    extra: str = ""         # 额外信息，如 TARGET_ID / extra info, e.g. TARGET_ID

class SimpleTracer:
    """
    轻量级耗时追踪器，用于统计 YOLO、姿态估计和绘制阶段耗时。
    Lightweight timing tracer for YOLO, pose processing, and drawing stages.
    """
    def __init__(self):
        self.events: list[TraceEvent] = []
        self.durations_ns: dict[str, list[int]] = defaultdict(list)

    def mark(self, frame_idx: int, stage: str, stream: str = "", extra: str = ""):
        self.events.append(TraceEvent(time.perf_counter_ns(), frame_idx, stage, stream, extra))

    def time_block(self, frame_idx: int, stage: str, stream: str = "", extra: str = ""):
        # 用法 / usage: with tracer.time_block(i, "yolo_track"): ...
        tracer = self
        class _Ctx:
            def __enter__(self_inner):
                self_inner.t0 = time.perf_counter_ns()
                tracer.mark(frame_idx, stage + ":start", stream, extra)
                return self_inner
            def __exit__(self_inner, exc_type, exc, tb):
                t1 = time.perf_counter_ns()
                tracer.mark(frame_idx, stage + ":end", stream, extra)
                tracer.durations_ns[stage].append(t1 - self_inner.t0)
        return _Ctx()

    def dump_csv(self, path="trace_events.csv"):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["event_time_ns", "frame_idx", "stage", "stream", "extra"])
            for e in self.events:
                w.writerow([e.event_time_ns, e.frame_idx, e.stage, e.stream, e.extra])

    def summary(self):
        def pct(vals, p):
            if not vals: return None
            s = sorted(vals)
            k = int((len(s)-1) * p)
            return s[k]
        print("\n=== Timing summary (ms) ===")
        for stage, ns_list in self.durations_ns.items():
            ms = [x / 1e6 for x in ns_list]
            avg = sum(ms) / len(ms)
            p95 = pct(ms, 0.95)
            mx = max(ms)
            print(f"{stage:20s}  n={len(ms):4d}  avg={avg:7.2f}  p95={p95:7.2f}  max={mx:7.2f}")

def main():
    from ultralytics import YOLO

    from pose_estimator import PoseEstimator
    from target_selector import select_stable_target_fast
    from person_processor import (
        KEYPOINT_CSV_FIELDS,
        TRACKED_LANDMARKS,
        make_empty_keypoint_row,
        process_target_person,
    )
    from motion import draw_trajectory

    args = parse_args()

    # 初始化模型 / Initialize models.
    model = YOLO("yolov8n.pt")
    model.overrides["verbose"] = False

    pose_estimator = PoseEstimator()

    # 可以这样指定视频：
    # Video input examples:
    # python mediapipe_main.py serve.mp4
    # python mediapipe_main.py IMG_0330.MOV
    # python mediapipe_main.py video_samples/IMG_0330.MOV
    # sys.argv 是终端命令拆出来的参数列表：
    # sys.argv is the argument list parsed from the terminal command:
    #   python mediapipe_main.py serve.mp4
    # 会变成 ["mediapipe_main.py", "serve.mp4"]，所以 sys.argv[1] 就是视频路径。
    # becomes ["mediapipe_main.py", "serve.mp4"], so sys.argv[1] is the video path.
    # 如果命令后面没写视频路径，就默认读取 IMG_0328.mp4。
    # If no video path is given, IMG_0328.mp4 is used by default.
    video_path = resolve_video_path(args.video)
    cap = cv2.VideoCapture(video_path)

    # 手机竖拍视频通常是横向像素 + 旋转标签；让 OpenCV 按标签自动转正。
    # Phone portrait videos are often stored sideways with rotation metadata; let OpenCV auto-rotate.
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    # 读取 FPS，计算每帧的等待时间。
    # Read FPS and compute the preview delay per frame.
    fps = cap.get(cv2.CAP_PROP_FPS)
    delay = int(1000 / fps) if fps > 0 else 33
    orientation = cap.get(cv2.CAP_PROP_ORIENTATION_META) if hasattr(cv2, "CAP_PROP_ORIENTATION_META") else 0
    print("Video:", video_path)
    print("Video FPS:", fps, " -> waitKey delay:", delay, "ms")
    print("OpenCV orientation meta:", orientation)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    raw_keypoints_path = output_dir / "raw_keypoints.csv"
    detection_summary_path = output_dir / "keypoint_detection_summary.csv"

    # 轨迹 & 跟踪相关变量。
    # State for trajectory drawing and target tracking.
    trajectory = []
    arm_history = []  # 记录手臂关键点历史（肩/肘/腕）/ Arm keypoint history.
    candidate_counter = {}
    target_id = None
    stable_threshold = 5
    arm_side = "right"  # 想跟踪右臂就写 right，左臂写 left

    tracer = SimpleTracer()
    detection_stats = make_detection_stats([*TRACKED_LANDMARKS.keys(), "center"])

    frame_idx = 0

    with open(raw_keypoints_path, "w", newline="", encoding="utf-8") as keypoint_file:
        keypoint_writer = csv.DictWriter(keypoint_file, fieldnames=KEYPOINT_CSV_FIELDS)
        keypoint_writer.writeheader()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1  # 每读一帧就 +1 / Increment once per decoded frame.
            if args.max_frames is not None and frame_idx > args.max_frames:
                break

            # 1) YOLO + ByteTrack：检测并跟踪人物。
            # 1) YOLO + ByteTrack: detect and track people.
            with tracer.time_block(frame_idx, "yolo_track"):
                results = model.track(frame, persist=True, tracker="bytetrack.yaml",classes = [0])[0]

            # 如果这一帧没检测到人，重置历史状态并写入空关键点行。
            # If no person is detected, reset history and write an empty keypoint row.
            if results.boxes is None or results.boxes.id is None:
                tracer.mark(frame_idx, "no_person")
                target_id = None
                candidate_counter.clear()
                trajectory.clear()
                arm_history.clear()
                keypoint_row = make_empty_keypoint_row(video_path=video_path, frame_idx=frame_idx)
                keypoint_writer.writerow(keypoint_row)
                update_detection_stats(detection_stats, keypoint_row, person_detected=False)
                if not args.no_display:
                    cv2.imshow("Pose Tracking", frame)
                    if cv2.waitKey(delay) & 0xFF == 27:
                        break
                continue

            ids = results.boxes.id.int().tolist()

            # 2) 目标丢失就重置，避免复用旧轨迹。
            # 2) Reset when the target is lost to avoid reusing stale trajectories.
            if target_id is not None and target_id not in ids:
                target_id = None
                candidate_counter.clear()
                trajectory.clear()
                arm_history.clear()

            # 3) 选择稳定目标人物。
            # 3) Select a stable target person.
            with tracer.time_block(frame_idx, "select_target"):
                target_id = select_stable_target_fast(
                    results,
                    frame,
                    pose_estimator,
                    candidate_counter,
                    target_id,
                    stable_threshold,
                )

            # 4) 姿态估计、关键点导出和轨迹更新。
            # 4) Pose estimation, keypoint export, and trajectory update.
            with tracer.time_block(frame_idx, "pose_process", extra=f"TARGET={target_id}"):
                keypoint_row = process_target_person(
                    frame,
                    results,
                    target_id,
                    pose_estimator,
                    trajectory,
                    arm_history,
                    arm_side,
                    video_path=video_path,
                    frame_idx=frame_idx,
                )
            if keypoint_row is None:
                keypoint_row = make_empty_keypoint_row(
                    video_path=video_path,
                    frame_idx=frame_idx,
                    target_id=target_id,
                    target_locked=target_id is not None,
                )
            keypoint_writer.writerow(keypoint_row)
            update_detection_stats(detection_stats, keypoint_row, person_detected=True)

            # 5) 绘制重心轨迹。
            # 5) Draw center-of-mass trajectory.
            with tracer.time_block(frame_idx, "draw"):
                draw_trajectory(frame, trajectory)

            # 6) 预览显示，可用 --no-display 关闭。
            # 6) Preview display; disable with --no-display.
            if not args.no_display:
                cv2.imshow("Pose Tracking", frame)
                if cv2.waitKey(delay) & 0xFF == 27:
                    break

    cap.release()
    cv2.destroyAllWindows()

    tracer.dump_csv(output_dir / "trace_events.csv")
    tracer.summary()
    dump_detection_summary(detection_summary_path, detection_stats)
    print_detection_summary(detection_stats)
    print("Raw keypoints CSV:", raw_keypoints_path)
    print("Keypoint detection summary CSV:", detection_summary_path)


if __name__ == "__main__":
    main()

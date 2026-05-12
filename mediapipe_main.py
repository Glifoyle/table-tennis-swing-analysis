import sys
from pathlib import Path

import cv2
import time
from dataclasses import dataclass
from collections import defaultdict
import csv


VIDEO_DIRS = ("video_samples",)


def resolve_video_path(video_arg: str) -> str:
    """
    支持三种写法：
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

@dataclass
class TraceEvent:
    event_time_ns: int      # 类似 event time
    frame_idx: int          # 类似 packet timestamp（用帧号代替）
    stage: str              # 类似 node id（哪个阶段）
    stream: str = ""        # 类似 stream id（可选）
    extra: str = ""         # 你想加的东西，比如 TARGET_ID

class SimpleTracer:
    def __init__(self):
        self.events: list[TraceEvent] = []
        self.durations_ns: dict[str, list[int]] = defaultdict(list)

    def mark(self, frame_idx: int, stage: str, stream: str = "", extra: str = ""):
        self.events.append(TraceEvent(time.perf_counter_ns(), frame_idx, stage, stream, extra))

    def time_block(self, frame_idx: int, stage: str, stream: str = "", extra: str = ""):
        # 用法：with tracer.time_block(i, "yolo_track"): ...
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
    from person_processor import process_target_person
    from motion import draw_trajectory

    # 初始化
    model = YOLO("yolov8n.pt")
    model.overrides["verbose"] = False

    pose_estimator = PoseEstimator()

    # 可以这样指定视频：
    # python mediapipe_main.py serve.mp4
    # python mediapipe_main.py IMG_0330.MOV
    # python mediapipe_main.py video_samples/IMG_0330.MOV
    # sys.argv 是终端命令拆出来的参数列表：
    #   python mediapipe_main.py serve.mp4
    # 会变成 ["mediapipe_main.py", "serve.mp4"]，所以 sys.argv[1] 就是视频路径。
    # 如果命令后面没写视频路径，就默认读取 IMG_0328.mp4。
    video_path = resolve_video_path(sys.argv[1] if len(sys.argv) > 1 else "IMG_0328.mp4")
    cap = cv2.VideoCapture(video_path)

    # 手机竖拍视频通常是横向像素 + 旋转标签；让 OpenCV 按标签自动转正。
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    # 读取 FPS，计算每帧的等待时间
    fps = cap.get(cv2.CAP_PROP_FPS)
    delay = int(1000 / fps) if fps > 0 else 33
    orientation = cap.get(cv2.CAP_PROP_ORIENTATION_META) if hasattr(cv2, "CAP_PROP_ORIENTATION_META") else 0
    print("Video:", video_path)
    print("Video FPS:", fps, " -> waitKey delay:", delay, "ms")
    print("OpenCV orientation meta:", orientation)

    # 轨迹 & 跟踪相关变量
    trajectory = []
    arm_history = []  # 记录手臂关键点历史（肩/肘/腕）
    candidate_counter = {}
    target_id = None
    stable_threshold = 5
    arm_side = "right"  # 想跟踪右臂就写 right，左臂写 left

    tracer = SimpleTracer()

    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1  # 每读一帧就 +1

        # 1) YOLO + ByteTrack
        with tracer.time_block(frame_idx, "yolo_track"):
            results = model.track(frame, persist=True, tracker="bytetrack.yaml")[0]

        # 如果这一帧没检测到人：可选择跳过后续步骤
        if results.boxes is None or results.boxes.id is None:
            tracer.mark(frame_idx, "no_person")
            cv2.imshow("Pose Tracking", frame)
            if cv2.waitKey(delay) & 0xFF == 27:
                break
            continue

        ids = results.boxes.id.int().tolist()

        # 2) 目标丢失就重置
        if target_id is not None and target_id not in ids:
            target_id = None
            candidate_counter.clear()

        # 3) 选目标
        with tracer.time_block(frame_idx, "select_target"):
            target_id = select_stable_target_fast(
                results,
                frame,
                pose_estimator,
                candidate_counter,
                target_id,
                stable_threshold,
            )

        # 4) 姿态与轨迹更新
        with tracer.time_block(frame_idx, "pose_process", extra=f"TARGET={target_id}"):
            process_target_person(
                frame,
                results,
                target_id,
                pose_estimator,
                trajectory,
                arm_history,
                arm_side,
            )

        # 5) 绘制
        with tracer.time_block(frame_idx, "draw"):
            draw_trajectory(frame, trajectory)

        # 6) 显示
        cv2.imshow("Pose Tracking", frame)
        if cv2.waitKey(delay) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    tracer.dump_csv("trace_events.csv")
    tracer.summary()


if __name__ == "__main__":
    main()

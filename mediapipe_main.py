# mediapipe_main.py
import cv2

from ultralytics import YOLO

from pose_estimator import PoseEstimator
from target_selector import select_stable_target_fast
from person_processor import process_target_person
from motion import draw_trajectory
import time
from dataclasses import dataclass
from collections import defaultdict
import csv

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

# 初始化
model = YOLO("yolov8n.pt")
model.overrides["verbose"] = False

pose_estimator = PoseEstimator()
#cap = cv2.VideoCapture("pingpong_demo_01.mp4")
cap = cv2.VideoCapture("serve.mp4")

# 读取 FPS，计算每帧的等待时间
fps = cap.get(cv2.CAP_PROP_FPS)
delay = int(1000 / fps) if fps > 0 else 33
print("Video FPS:", fps, " -> waitKey delay:", delay, "ms")

# 轨迹 & 跟踪相关变量
trajectory = []
arm_history = []  # 记录手臂关键点历史（肩/肘/腕）
candidate_counter = {}
TARGET_ID = None
stable_threshold = 5
ARM_SIDE = "right"  # 想跟踪右臂就写 right，左臂写 left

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
    if TARGET_ID is not None and TARGET_ID not in ids:
        TARGET_ID = None
        candidate_counter.clear()

    # 3) 选目标
    with tracer.time_block(frame_idx, "select_target"):
        TARGET_ID = select_stable_target_fast(
            results,
            frame,
            pose_estimator,
            candidate_counter,
            TARGET_ID,
            stable_threshold,
        )

    # 4) 姿态与轨迹更新
    with tracer.time_block(frame_idx, "pose_process", extra=f"TARGET={TARGET_ID}"):
        process_target_person(
            frame,
            results,
            TARGET_ID,
            pose_estimator,
            trajectory,
            arm_history,
            ARM_SIDE,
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

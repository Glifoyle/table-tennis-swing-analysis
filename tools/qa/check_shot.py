"""拍摄现场的质量检查 / On-site quality checks for a two-camera shoot.

在收拾器材之前跑一遍，用几分钟回答这些问题：
1. 两台相机的元数据是否一致（分辨率、帧率、音轨；慢动作原件是否导出正确）
2. 两台相机能不能同步（两种音频方法互相核对）
3. 画面是否太暗、有没有灯光闪烁（120/240 fps 慢动作时容易出现）
4. 标定板：两个视角同一时刻都检出的不同姿态够不够，角点是否覆盖画面
5. 身体各部位的检测率，以及持拍手腕在两个视角同时可见的比例（可选）
另有 moved 子命令：比较两段视频的背景，判断机位/视野在中途是否变了。
另有 cover 子命令：标定板扫过的区域是否盖住了球员打球时身体所在的位置。

Run before packing up. Answers, in a few minutes:
1. Do both cameras have usable metadata (resolution, frame rate, audio), and
   was a slow-motion clip exported as the unmodified original?
2. Can the recordings be synchronised (two audio methods cross-checked)?
3. Is the image too dark, and is there light flicker (common at 120/240 fps)?
4. Board: enough distinct poses seen by both views at the same instant, and
   do the corners cover the frame?
5. Per-landmark detection rates, and how often the playing wrist is visible
   in both views at once (optional pose pass).
The "moved" subcommand compares backgrounds of two clips from one camera to
tell whether the camera position or field of view changed in between.
The "cover" subcommand checks, per camera, whether the board was moved
through the image area where the player's body is during play.

用法 / Usage:
    python tools/qa/check_shot.py shot LEFT.MOV RIGHT.MOV --fps 120
    python tools/qa/check_shot.py shot LEFT.MOV RIGHT.MOV --board charuco
    python tools/qa/check_shot.py shot LEFT.MOV RIGHT.MOV --pose-frames 600 --playing-hand right
    python tools/qa/check_shot.py moved CALIB.MOV PLAY.MOV
    python tools/qa/check_shot.py cover CALIB.MOV PLAY.MOV --save cover.png
    python tools/qa/check_shot.py calib stereo.json --videos LEFT.MOV RIGHT.MOV

退出码 / Exit code: 0 if nothing failed, 1 if any check failed.
"""

import argparse
import csv
import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy import signal

QA_DIR = Path(__file__).resolve().parent
TOOLS_DIR = QA_DIR.parent
ROOT = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR / "calibration"))

from check_chessboard_detection import ChessboardDetector  # noqa: E402
from generate_charuco_board import create_board            # noqa: E402
from sync_video_audio import estimate_offset, read_audio   # noqa: E402

# 判定阈值 / Acceptance thresholds
FPS_TOLERANCE = 0.03         # 实测帧率与 --fps 相差 3 % 以内 / within 3 % of --fps
MIN_CORNERS_OK = 15          # ChArUco：24 点中至少 15 点 / ChArUco: 15 of 24 corners
MIN_CORNERS_WARN = 6         # 低于 6 点无法标定 / below this, calibration cannot run
MIN_POSES_OK = 8             # 两视角同时检出的不同姿态 / distinct poses seen by both views
MIN_POSES_WARN = 6           # calibrate_stereo.py 的下限 / minimum of calibrate_stereo.py
MIN_COVER_CELLS = 5          # 3x3 网格里角点覆盖的格数 / cells of a 3x3 grid reached by corners
DISTINCT_POSE_PX = 20.0      # 1080p 下角点中位位移超过此值才算新姿态 / new pose threshold at 1080p
MIN_SYNC_SCORE = 0.04        # 与 sync_video_audio.py 一致 / same as sync_video_audio.py
SYNC_AGREE_FRAMES = 2        # 两种同步方法相差 2 帧以内算一致 / methods agree within 2 frames
DARK_MEAN = 50               # 画面平均亮度低于此值（0-255）算太暗 / mean brightness too low
FLICKER_WARN = 2.0           # 帧间亮度波动（%）/ frame-to-frame brightness ripple, percent
FLICKER_FAIL = 5.0
MOVE_OK = 2.0                # 背景位移（1080p 像素）/ background shift in 1080p pixels
MOVE_WARN = 10.0
POSE_TARGET = 85.0           # 持拍手腕的目标检测率 / target detection rate for the playing wrist
POSE_WARN = 60.0
BOTH_VIEWS_TARGET = 50.0     # 持拍手腕两视角同时可见 / playing wrist visible in both views
BOTH_VIEWS_WARN = 25.0
COVER_OK = 80.0              # 该部位落在标定板扫过区域内的比例（%）/ share inside the board area
COVER_WARN = 50.0
COVER_GROUPS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
# Leave room for FFmpeg's own decoder threads on each worker.
DEFAULT_WORKERS = min(6, max(1, (os.cpu_count() or 1) // 2))


def rule(title):
    print()
    print(title)
    print("-" * len(title))


def verdict(level, label, detail=""):
    tag = {"pass": "PASS", "warn": "WARN", "fail": "FAIL", "info": "INFO"}[level]
    print(f"  [{tag}] {label}" + (f" — {detail}" if detail else ""))


def probe(path):
    """读视频元数据 / Read stream metadata with ffprobe.

    帧率用 avg_frame_rate（总帧数 / 时长）：慢动作原件的 r_frame_rate 不一定可靠。
    The frame rate is avg_frame_rate (frames / duration); r_frame_rate of a
    slow-motion original is not always meaningful.
    """
    cmd = [
        "ffprobe", "-v", "error", "-show_entries",
        "stream=codec_type,width,height,avg_frame_rate,nb_frames:format=duration",
        "-of", "json", str(path),
    ]
    out = subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout
    meta = json.loads(out)
    video = next((s for s in meta["streams"] if s["codec_type"] == "video"), None)
    audio = next((s for s in meta["streams"] if s["codec_type"] == "audio"), None)
    if video is None:
        raise ValueError(f"No video stream: {path}")
    num, den = video["avg_frame_rate"].split("/")
    return {
        "width": int(video["width"]),
        "height": int(video["height"]),
        "fps": float(num) / float(den) if float(den) else 0.0,
        "frames": int(video.get("nb_frames") or 0),
        "duration": float(meta["format"].get("duration", 0.0)),
        "audio": audio is not None,
    }


def read_gray(path, seconds, count=1, width=960):
    """从某一时刻起连续读 count 帧灰度图（缩放到 width 宽）。
    Read `count` consecutive grey frames from `seconds`, scaled to `width`."""
    height = int(round(width * 9 / 16 / 2)) * 2
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{max(seconds, 0):.3f}", "-i", str(path),
         "-map", "0:v:0", "-frames:v", str(count), "-vf", f"scale={width}:{height}",
         "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"],
        check=True, stdout=subprocess.PIPE,
    ).stdout
    n = len(raw) // (width * height)
    return np.frombuffer(raw[:n * width * height], np.uint8).reshape(n, height, width)


def onset_offset(left, right, max_offset, rate=16000, hop=80):
    """用击球声的起音包络估计偏移（左时间 − 右时间）。
    Offset from the onset envelope of sharp sounds (left time minus right time).

    sync_video_audio.py 比较的是整段波形；打球时两台相机离声源远近不同，波形不像，
    但"什么时候响了一下"是一致的，所以比较起音时刻更稳。
    sync_video_audio.py correlates waveforms, which differ between two distant
    cameras; the timing of sharp sounds (ball hits, claps) agrees, so onsets are
    more reliable during play.
    """
    def envelope(path):
        raw = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1",
             "-af", f"aresample={rate}:async=1:first_pts=0", "-f", "s16le", "pipe:1"],
            check=True, stdout=subprocess.PIPE,
        ).stdout
        samples = np.frombuffer(raw, "<i2").astype(float)
        samples = signal.sosfilt(signal.butter(4, 1500, "highpass", fs=rate, output="sos"), samples)
        frames = samples[: len(samples) // hop * hop].reshape(-1, hop)
        level = np.log1p(np.sqrt((frames ** 2).mean(axis=1)))
        onset = np.maximum(np.diff(level, prepend=level[0]), 0)
        return onset - onset.mean()

    a, b = envelope(left), envelope(right)
    step = rate / hop                                   # 包络采样率 / envelope rate, 200 Hz
    corr = signal.correlate(a, b, method="fft") / np.sqrt((a ** 2).sum() * (b ** 2).sum())
    lags = signal.correlation_lags(len(a), len(b))
    keep = np.abs(lags) <= max_offset * step
    corr, lags = corr[keep], lags[keep]
    best = int(np.argmax(corr))
    # 抛物线插值到亚采样精度 / parabolic refinement below one envelope sample
    shift = 0.0
    if 0 < best < len(corr) - 1:
        y0, y1, y2 = corr[best - 1: best + 2]
        if y0 - 2 * y1 + y2 != 0:
            shift = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    rival = corr[np.abs(lags - lags[best]) > 0.2 * step].max(initial=1e-9)
    return float((lags[best] + shift) / step), float(corr[best]), float(corr[best] / max(rival, 1e-9))


def light_check(path, start, fps, width=480):
    """读 1 秒连续帧，返回平均亮度和闪烁幅度（%）。
    Read one second of consecutive frames; return mean brightness and flicker (%).

    闪烁分两种：整帧一亮一暗（global），和卷帘快门造成的横条纹（banding）。
    Two kinds: whole-frame pulsing (global) and rolling-shutter bands (banding).
    """
    frames = read_gray(path, start, count=max(int(round(fps)), 10), width=width).astype(float)
    means = frames.mean(axis=(1, 2))
    smooth = np.convolve(means, np.ones(5) / 5, mode="same")
    ripple = np.std((means - smooth)[2:-2]) / max(means.mean(), 1) * 100
    rows = frames.mean(axis=2) + 1.0
    bands = np.median(np.std(rows[1:] / rows[:-1] - 1, axis=1)) * 100
    return float(means.mean()), float(ripple), float(bands)


def median_background(path, duration, samples=15):
    """沿时间轴取中值，去掉走动的人 / Temporal median removes people walking through."""
    times = np.linspace(min(1.0, duration / 4), max(duration - 1.0, 0.0), samples)
    return np.median(np.stack([read_gray(path, t)[0] for t in times]), axis=0).astype(np.uint8)


def camera_shift(first, second):
    """两张背景之间的单应：返回 1080p 下的位移中值/最大值、缩放和内点数。
    Homography between two backgrounds: median/max shift at 1080p, scale, inliers."""
    orb = cv2.ORB_create(4000)
    k1, d1 = orb.detectAndCompute(first, None)
    k2, d2 = orb.detectAndCompute(second, None)
    if d1 is None or d2 is None:
        raise ValueError("No background features found")
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
    if len(matches) < 30:
        raise ValueError(f"Only {len(matches)} background matches; the views may be different")
    p1 = np.float32([k1[m.queryIdx].pt for m in matches])
    p2 = np.float32([k2[m.trainIdx].pt for m in matches])
    homography, inliers = cv2.findHomography(p1, p2, cv2.RANSAC, 2.0)
    if homography is None:
        raise ValueError("Could not relate the two backgrounds")
    h, w = first.shape
    grid = np.float32([[x, y] for x in np.linspace(0.05 * w, 0.95 * w, 10)
                       for y in np.linspace(0.05 * h, 0.95 * h, 6)]).reshape(-1, 1, 2)
    moved = np.linalg.norm(cv2.perspectiveTransform(grid, homography) - grid, axis=2).ravel()
    to_1080p = 1920 / w
    scale = float(np.sqrt(abs(np.linalg.det(homography[:2, :2]))))
    return float(np.median(moved) * to_1080p), float(moved.max() * to_1080p), scale, int(inliers.sum())


def detect_board(cap, seconds, detector, total_corners, max_scale):
    """在某一时刻检测标定板，返回角点数 / Corners detected at a timestamp."""
    if seconds < 0:
        return 0
    if not cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000.0):
        return 0
    ok, frame = cap.read()
    if not ok:
        return 0
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    best = 0
    for scale in range(1, max_scale + 1):
        image = gray if scale == 1 else cv2.resize(
            gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )
        _, ids, _, _ = detector.detectBoard(image)
        count = 0 if ids is None else len(ids)
        best = max(best, count)
        if best == total_corners:
            break
    return best


def chessboard_corners(path, seconds, detector):
    """某一时刻的棋盘格角点（1080p 坐标），检不出返回 None。
    Chessboard corners at a timestamp in 1080p coordinates, or None."""
    frames = read_gray(path, seconds, width=1920)
    if not len(frames):
        return None
    corners, ids, _, _ = detector.detectBoard(frames[0])
    return None if ids is None else corners.reshape(-1, 2)


def pose_distance(a, b):
    """两组角点的中位位移；检测器可能把编号顺序整个反过来。
    Median corner displacement; the detector may reverse the corner order."""
    return min(np.median(np.linalg.norm(a - b, axis=1)),
               np.median(np.linalg.norm(a - b[::-1], axis=1)))


def board_times(left_duration, right_duration, offset, every, limit):
    """Left timestamps in the common recording window, retaining the 0.5 s lead-in."""
    stop = min(left_duration, right_duration + offset)
    if limit is not None:
        stop = min(stop, limit)
    times = []
    t = 0.5 + max(offset, 0.0)
    while t < stop:
        times.append(t)
        t += every
    return times


def ordered_scan(scan, items, workers):
    """Isolate OpenCV's global thread settings and keep chronological result order."""
    workers = min(workers, len(items))
    if workers <= 1:
        yield from map(scan, items)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        yield from pool.map(scan, items)


def chessboard_sample(left, right, offset, pattern, t):
    """Detect both views and measure left-view motion at one instant."""
    detector = ChessboardDetector(pattern)

    def corners(path, seconds):
        # The SB detector uses OpenCV's RNG. A frame must not depend on which
        # other frames this worker happened to process first.
        cv2.setRNGSeed(0)
        return chessboard_corners(path, seconds, detector)

    a = corners(left, t)
    b = corners(right, t - offset)
    speed = np.inf
    if a is not None and b is not None:
        later = corners(left, t + 0.1)
        if later is not None:
            speed = pose_distance(a, later) / 0.1
    return t, a, b, speed


def scan_chessboard(left, right, offset, times, pattern, still_px_s, workers=1):
    """按同步后的时刻扫描两路视频的棋盘格。
    Scan both views for the chessboard at synchronised instants.

    返回每路的检出记录，以及"两路同时检出、彼此不同、板子基本静止"的姿态数。
    Returns per-view detections and the number of poses that are seen by both
    views, distinct from each other, and nearly still.
    """
    found = {"left": [], "right": []}
    shared, usable = [], []
    sample = partial(chessboard_sample, left, right, offset, pattern)
    # 姿态去重依赖先后顺序 / greedy pose selection must run in time order.
    for t, a, b, speed in ordered_scan(sample, times, workers):
        if a is not None:
            found["left"].append(a)
        if b is not None:
            found["right"].append(b)
        if a is not None and b is not None:
            shared.append((t, speed))
            if speed <= still_px_s and all(
                    max(pose_distance(a, ka), pose_distance(b, kb)) >= DISTINCT_POSE_PX
                    for ka, kb in usable):
                usable.append((a, b))
    return found, shared, len(usable)


def coverage_cells(corner_sets, width=1920, height=1080):
    """角点落在 3x3 网格的几个格子里 / How many cells of a 3x3 grid the corners reach."""
    if not corner_sets:
        return 0
    points = np.concatenate(corner_sets)
    cols = np.clip((points[:, 0] / width * 3).astype(int), 0, 2)
    rows = np.clip((points[:, 1] / height * 3).astype(int), 0, 2)
    return len(set(zip(cols.tolist(), rows.tolist())))


def scan_board(view, max_scale):
    """Count ChArUco corners with one capture per camera."""
    path, times = view
    board = create_board()
    detector = cv2.aruco.CharucoDetector(board)
    total = len(board.getChessboardCorners())
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")
    try:
        return [(t, detect_board(cap, t, detector, total, max_scale)) for t in times], total
    finally:
        cap.release()


def pose_check(video, max_frames, start=None):
    """跑一小段姿势估计并读取检测率 / Run a short pose pass and read the summary.

    start 为 None 时从片子的中段开始，避开开头摆板和调整机位的部分。
    With start=None the sample begins at the middle of the clip, which avoids
    the board-holding setup at the beginning.
    """
    tmp = Path(tempfile.mkdtemp(prefix="check_shot_"))
    out_dir = tmp / "out"
    source = video
    if start is not None:
        clip = tmp / "clip.mp4"
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{start:.3f}",
             "-i", str(video), "-frames:v", str(max_frames),
             "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", str(clip)],
            check=True,
        )
        source = clip
    cmd = [
        sys.executable, str(ROOT / "mediapipe_main.py"), str(source),
        "--no-display", "--output-dir", str(out_dir),
        "--max-frames", str(max_frames),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    summary = out_dir / "keypoint_detection_summary.csv"
    with summary.open(encoding="utf-8-sig", newline="") as source:
        rows = {r["keypoint"]: r for r in csv.DictReader(source)}
    return rows, out_dir / "raw_keypoints.csv"


def visible_times(raw_csv, keypoint, start, fps):
    """某关键点有效的帧对应的时刻（秒，原片时间轴）。
    Timestamps (source-clip seconds) of frames where a keypoint is valid.
    frame_idx 从 1 开始 / frame_idx starts at 1."""
    with raw_csv.open(encoding="utf-8-sig", newline="") as source:
        return np.array([start + (int(r["frame_idx"]) - 1) / fps for r in csv.DictReader(source)
                         if r.get(f"{keypoint}_valid") in ("1", "True", "true")])


def both_views_rate(left_times, right_times, offset, span, fps):
    """左视角时间轴上，两个视角在半帧以内都可见的比例（%）。
    Share of the left-view window in which both views see the point within half a frame."""
    if not len(left_times) or not len(right_times):
        return 0.0
    expected = np.sort(right_times) + offset
    index = np.clip(np.searchsorted(expected, left_times), 1, len(expected) - 1)
    nearest = np.minimum(np.abs(expected[index] - left_times), np.abs(expected[index - 1] - left_times))
    return float((nearest <= 0.5 / fps).sum() / max(span * fps, 1) * 100)


def charuco_section(left, right, offset, times, args):
    """旧的 ChArUco 板检查（5x7, 30 mm）；返回失败项数。
    Legacy ChArUco board check (5x7, 30 mm); returns the number of failures."""
    failures = 0
    scans = {}
    views = [(left, times), (right, [t - offset for t in times])]
    results = ordered_scan(partial(scan_board, max_scale=args.max_scale), views, args.workers)
    for label, (rows, total) in zip(("left", "right"), results):
        scans[label] = rows
        best = max(rows, key=lambda r: r[1])
        level = ("pass" if best[1] >= MIN_CORNERS_OK
                 else "warn" if best[1] >= MIN_CORNERS_WARN else "fail")
        verdict(level, f"{label}: best {best[1]}/{total} corners at {best[0]:.1f} s",
                f"median {int(np.median([r[1] for r in rows]))}/{total}")
        if level == "fail":
            failures += 1
    shared = [(t, min(a, b)) for (t, a), (_, b) in zip(scans["left"], scans["right"])]
    best_shared = max(shared, key=lambda r: r[1]) if shared else (0, 0)
    level = ("pass" if best_shared[1] >= MIN_CORNERS_OK
             else "warn" if best_shared[1] >= MIN_CORNERS_WARN else "fail")
    verdict(level, f"both views at the same instant: best {best_shared[1]} corners "
                   f"at {best_shared[0]:.1f} s")
    if level == "fail":
        failures += 1
        verdict("info", "Move the board closer to both cameras, or print a larger board.")
    return failures


def board_section(left, right, offset, metas, args):
    """Scan the requested board over the shared timeline, returning the failure count."""
    if args.board == "none":
        rule("4. Board / 标定板")
        verdict("info", "skipped (--board none, e.g. a play recording)")
        return 0

    times = board_times(metas["left"]["duration"], metas["right"]["duration"],
                        offset, args.every, args.limit)
    cols, rows_ = args.pattern_size
    board = f"Chessboard {cols}x{rows_} / 棋盘格" if args.board == "chessboard" else "ChArUco / 标定板"
    rule(f"4. {board}（每 {args.every:g} 秒抽样）")
    if not times:
        verdict("fail", "No board samples in the overlapping window", "check --limit and sync offset")
        return 1

    workers = min(args.workers, len(times) if args.board == "chessboard" else 2)
    verdict("info", f"{len(times)} samples, left {times[0]:.3f}–{times[-1]:.3f} s, "
            f"{workers} worker(s)")
    started = perf_counter()
    if args.board == "charuco":
        failures = charuco_section(left, right, offset, times, args)
    else:
        failures = 0
        found, shared, usable = scan_chessboard(left, right, offset, times,
                                                tuple(args.pattern_size), args.still, args.workers)
        for label in ("left", "right"):
            cells = coverage_cells(found[label])
            level = "pass" if cells >= MIN_COVER_CELLS else "warn" if found[label] else "fail"
            verdict(level, f"{label}: board found in {len(found[label])}/{len(times)} samples",
                    f"corners reach {cells}/9 cells of a 3x3 grid")
            if found[label] and cells < MIN_COVER_CELLS:
                verdict("info", "For intrinsics, also move the board to the corners and edges of this view.")
            if level == "fail":
                failures += 1
        speeds = [s for _, s in shared if np.isfinite(s)]
        level = "pass" if usable >= MIN_POSES_OK else "warn" if usable >= MIN_POSES_WARN else "fail"
        verdict(level, f"both views at once: {len(shared)} samples, {usable} distinct still poses",
                f"board speed median {np.median(speeds):.0f} px/s at 1080p (still = under {args.still:g})"
                if speeds else "no shared detection")
        if level != "pass":
            verdict("info", "Hold the board still for 1-2 s per pose, in 8-12 different orientations.")
        if level == "fail":
            failures += 1
    verdict("info", f"board scan took {perf_counter() - started:.1f} s")
    return failures


def check_shot(args):
    left, right = Path(args.left), Path(args.right)
    failures = 0

    rule("1. Metadata / 元数据")
    metas = {}
    for label, path in (("left", left), ("right", right)):
        if not path.is_file():
            verdict("fail", f"{label}: file not found", str(path))
            failures += 1
            return 1
        meta = probe(path)
        metas[label] = meta
        detail = (f"{meta['width']}x{meta['height']}, {meta['fps']:.2f} fps, "
                  f"{meta['duration']:.1f} s, audio {'yes' if meta['audio'] else 'NO'}")
        fps_ok = abs(meta["fps"] - args.fps) <= FPS_TOLERANCE * args.fps
        level = "pass" if fps_ok and meta["audio"] else "fail"
        verdict(level, f"{label}: {path.name}", detail)
        if level == "fail":
            failures += 1
            if not fps_ok and meta["fps"] < 0.8 * args.fps:
                verdict("info", f"Expected about {args.fps:g} fps. A slow-motion clip exported from "
                                "Photos is re-timed; copy the unmodified original instead.")
    if (metas["left"]["width"], metas["left"]["height"]) != (metas["right"]["width"], metas["right"]["height"]):
        verdict("warn", "The two views have different resolutions",
                "3D is still possible; record calibration and play in the same mode on each camera")
    if abs(metas["left"]["fps"] - metas["right"]["fps"]) > FPS_TOLERANCE * args.fps:
        verdict("warn", "The two views have different frame rates", "use the same mode on both cameras")

    rule("2. Audio sync / 音轨同步")
    offset, wave, onset = 0.0, None, None
    try:
        wave = estimate_offset(read_audio(left), read_audio(right), args.max_offset)
        verdict("info", f"waveform method: {wave[0]:+.3f} s (correlation {wave[1]:.3f})")
    except (ValueError, subprocess.CalledProcessError) as error:
        verdict("info", "waveform method: no match", str(error))
    try:
        onset = onset_offset(left, right, args.max_offset)
        verdict("info", f"onset method:    {onset[0]:+.3f} s (peak {onset[1]:.3f}, "
                        f"{onset[2]:.1f}x the next-best peak)")
    except (ValueError, subprocess.CalledProcessError) as error:
        verdict("info", "onset method: failed", str(error))
    frame = 1.0 / args.fps
    onset_clear = onset is not None and onset[2] >= 3.0
    if wave is not None and onset is not None and abs(wave[0] - onset[0]) <= SYNC_AGREE_FRAMES * frame:
        offset = onset[0]
        verdict("pass", f"offset {offset:+.3f} s", f"both methods agree within {SYNC_AGREE_FRAMES} frames")
    elif onset_clear:
        offset = onset[0]
        verdict("warn", f"offset {offset:+.3f} s (onset method only)",
                "usable; refine it later with the board or a clap before trusting fast motion")
    elif wave is not None and wave[1] >= MIN_SYNC_SCORE:
        offset = wave[0]
        verdict("warn", f"offset {offset:+.3f} s (waveform method only)", "clap once to confirm")
    else:
        verdict("fail", "Sync failed", "clap once in view of both cameras and re-record the start")
        failures += 1

    rule("3. Light and flicker / 亮度与灯光闪烁（片子中段 1 秒）")
    for label, path in (("left", left), ("right", right)):
        meta = metas[label]
        brightness, ripple, bands = light_check(path, meta["duration"] / 2, meta["fps"])
        flicker = max(ripple, bands)
        level = ("fail" if flicker >= FLICKER_FAIL else
                 "warn" if flicker >= FLICKER_WARN or brightness < DARK_MEAN else "pass")
        verdict(level, f"{label}: brightness {brightness:.0f}/255, flicker {flicker:.1f} %",
                f"whole-frame {ripple:.1f} %, banding {bands:.1f} %")
        if brightness < DARK_MEAN:
            verdict("info", "Too dark: add light, or lock exposure on the player and brighten it.")
        if flicker >= FLICKER_WARN:
            verdict("info", "Mains flicker (100 Hz in eastern Japan). Try 1080p 120 fps instead of 240, "
                            "or other lights; the gym lights cannot be fixed afterwards.")
        if level == "fail":
            failures += 1

    failures += board_section(left, right, offset, metas, args)

    if args.pose_frames:
        rule(f"5. Pose detection / 部位检测率（{args.pose_frames} 帧，两视角取同一时段）")
        playing = args.playing_hand
        other = "right" if playing == "left" else "left"
        # 两个视角截同一段真实时间 / both views cover the same real-time window
        span = args.pose_frames / metas["left"]["fps"]
        left_start = args.pose_start
        if left_start is None:
            begin = max(offset, 0.0)
            end = min(metas["left"]["duration"], metas["right"]["duration"] + offset)
            left_start = max(begin, (begin + end) / 2 - span / 2)
        starts = {"left": left_start, "right": max(left_start - offset, 0.0)}
        seen = {}
        for label, path in (("left", left), ("right", right)):
            frames = int(round(span * metas[label]["fps"]))
            rows, raw = pose_check(path, frames, starts[label])
            rate = {k: float(rows[k]["overall_pct"]) for k in
                    ("left_wrist", "left_elbow", "right_wrist", "right_elbow", "center")}
            seen[label] = {k: visible_times(raw, k, starts[label], metas[label]["fps"])
                           for k in (f"{playing}_wrist", f"{playing}_elbow")}
            level = ("pass" if rate[f"{playing}_wrist"] >= POSE_TARGET
                     else "warn" if rate[f"{playing}_wrist"] >= POSE_WARN else "fail")
            verdict(level, f"{label}: {playing} wrist {rate[f'{playing}_wrist']:.1f} %",
                    f"{playing} elbow {rate[f'{playing}_elbow']:.1f} %, "
                    f"{other} wrist {rate[f'{other}_wrist']:.1f} %, "
                    f"CoM {rate['center']:.1f} %, from {starts[label]:.1f} s")
            if level == "fail":
                failures += 1
        for point in (f"{playing}_wrist", f"{playing}_elbow"):
            share = both_views_rate(seen["left"][point], seen["right"][point], offset, span,
                                    metas["left"]["fps"])
            level = ("pass" if share >= BOTH_VIEWS_TARGET
                     else "warn" if share >= BOTH_VIEWS_WARN else "fail")
            verdict(level, f"{point} visible in both views at once: {share:.1f} % of the window",
                    "this is the share that can be triangulated")
            if level == "fail" and point.endswith("wrist"):
                failures += 1
                verdict("info", "Move the camera that loses the wrist, e.g. rear camera to rear-right 45°.")

    print()
    print("VERDICT:", "everything usable" if failures == 0
          else f"{failures} check(s) failed — fix before the volunteers leave")
    return 0 if failures == 0 else 1


def check_calib(args):
    """检查 stereo.json 的物理合理性 / Physical plausibility of a calibration file."""
    data = json.loads(Path(args.stereo).read_text())
    failures = 0

    rule("Calibration parameter checks / 标定参数检查")
    for side in ("left", "right"):
        cam = data[side]
        width, height = cam["image_size"]
        fx, fy, cx, cy = cam["camera_matrix"][0][0], cam["camera_matrix"][1][1], \
            cam["camera_matrix"][0][2], cam["camera_matrix"][1][2]
        ratio = fx / width
        level = "pass" if 0.45 <= ratio <= 1.4 else "fail"
        verdict(level, f"{side}: fx {fx:.1f} px = {ratio:.2f} x width",
                f"expected roughly 0.6-1.0 x width for a {width}x{height} frame")
        if level == "fail":
            failures += 1
        dist = cam["distortion"]
        k1, k2 = dist[0], dist[1] if len(dist) > 1 else 0.0
        level = "pass" if abs(k1) < 1.0 and abs(k2) < 1.0 else "fail"
        verdict(level, f"{side}: k1 {k1:+.3f}, k2 {k2:+.3f}", "both should be well under 1 in magnitude")
        if level == "fail":
            failures += 1
        level = "warn" if not (0.2 * width <= cx <= 0.8 * width and 0.2 * height <= cy <= 0.8 * height) else "pass"
        if level == "warn":
            verdict(level, f"{side}: principal point ({cx:.0f}, {cy:.0f}) far from the frame centre")

    t = np.array(data["translation_left_to_right"], dtype=float)
    baseline = float(np.linalg.norm(t))
    level = "pass" if args.baseline[0] <= baseline <= args.baseline[1] else "fail"
    verdict(level, f"baseline {baseline:.3f} m",
            f"expected {args.baseline[0]:g}-{args.baseline[1]:g} m from the setup")
    if level == "fail":
        failures += 1

    rms = data.get("rms_px", {})
    stereo_rms = rms.get("stereo")
    if stereo_rms is not None:
        level = "pass" if stereo_rms <= args.rms else "warn" if stereo_rms <= 2 * args.rms else "fail"
        verdict(level, f"stereo reprojection RMS {stereo_rms:.3f} px",
                f"target <= {args.rms:g} px")
        if level == "fail":
            failures += 1

    pairs = data.get("stereo_pair_count")
    if pairs is not None:
        level = "pass" if pairs >= 8 else "warn" if pairs >= 6 else "fail"
        verdict(level, f"{pairs} shared board poses", "aim for 8 or more")

    for side, video in zip(("left", "right"), args.videos or ()):
        meta = probe(video)
        width, height = data[side]["image_size"]
        if meta["width"] * height != meta["height"] * width:
            verdict("fail", f"{side}: {Path(video).name} is {meta['width']}x{meta['height']}, "
                            f"calibration is {width}x{height}", "different aspect ratio — recalibrate")
            failures += 1
        elif meta["width"] != width:
            verdict("warn", f"{side}: {Path(video).name} is {meta['width']}x{meta['height']}, "
                            f"calibration is {width}x{height}",
                    "analyse at the calibration resolution, and run 'moved' to confirm the same mode")
        else:
            verdict("pass", f"{side}: {Path(video).name} matches the calibration resolution")

    print()
    print("VERDICT:", "calibration is physically plausible" if failures == 0
          else f"{failures} parameter(s) out of range — do not trust 3D results")
    return 0 if failures == 0 else 1


def check_moved(args):
    """同一台相机的几段视频：机位或视野变了没有 / Did one camera move between clips?

    背景（去掉走动的人）的位移在 2 px 以内才能共用一份标定。
    One calibration can be shared only if the background moves by under 2 px.
    """
    clips = [Path(c) for c in args.clips]
    failures = 0
    rule("Camera position and field of view / 机位与视野")
    metas = [probe(c) for c in clips]
    reference = median_background(clips[0], metas[0]["duration"])
    verdict("info", f"reference: {clips[0].name}",
            f"{metas[0]['width']}x{metas[0]['height']}, {metas[0]['fps']:.2f} fps")
    for clip, meta in zip(clips[1:], metas[1:]):
        if (meta["width"], meta["height"]) != (metas[0]["width"], metas[0]["height"]):
            verdict("warn", f"{clip.name}: recorded at {meta['width']}x{meta['height']}",
                    "a different recording mode can also change the field of view")
        try:
            median, worst, scale, inliers = camera_shift(reference, median_background(clip, meta["duration"]))
        except ValueError as error:
            verdict("fail", f"{clip.name}: cannot compare", str(error))
            failures += 1
            continue
        level = "pass" if worst < MOVE_OK else "warn" if worst < MOVE_WARN else "fail"
        verdict(level, f"{clip.name}: background shift median {median:.1f} px, max {worst:.1f} px",
                f"scale {scale:.3f}, {inliers} matched features (1080p pixels)")
        if level == "fail":
            failures += 1
    print()
    print("VERDICT:", "one calibration covers all clips" if failures == 0
          else "the camera moved or changed mode — re-shoot the board now, or, if it only turned, "
               "re-aim the calibration with tools/calibration/correct_camera_motion.py")
    return 0 if failures == 0 else 1


def check_cover(args):
    """同一台相机：标定板扫过的区域有没有盖住球员打球时的位置。
    One camera: does the board area cover where the player's body is during play?

    三维误差在板子到过的区域最小，离开越远越大（11/26：踝的误差是髋的 2–3 倍）。
    3D error is smallest where the board has been and grows outside it
    (26 Nov: ankle error was 2-3 times the hip error).
    """
    calib, play = Path(args.calib), Path(args.play)
    failures = 0
    rule(f"Board coverage of the player / 标定板覆盖球员位置: {calib.name} -> {play.name}")
    mask, poses = board_area(calib, args.every, args.limit, tuple(args.pattern_size), args.board)
    verdict("info", f"{poses} distinct board poses", f"{(mask > 0).mean() * 100:.0f} % of the frame swept")
    meta = probe(play)
    start = args.pose_start if args.pose_start is not None else meta["duration"] / 2
    if args.keypoints:
        raw_csv = Path(args.keypoints)
    else:
        print(f"  running pose model on {args.pose_frames} frames from {start:.1f} s ...", flush=True)
        _, raw_csv = pose_check(play, args.pose_frames, start=start)
    points = keypoint_pixels(raw_csv, (meta["width"], meta["height"]))
    outside = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
    for group in COVER_GROUPS:
        p = points[group]
        if len(p) < 20:
            verdict("info", f"{group}: only {len(p)} detections", "not judged")
            continue
        x = np.clip(p[:, 0], 0, 1919).astype(int)
        y = np.clip(p[:, 1], 0, 1079).astype(int)
        inside = float((mask[y, x] > 0).mean() * 100)
        gap = float(np.percentile(outside[y, x], 90))
        level = "pass" if inside >= COVER_OK else "warn" if inside >= COVER_WARN else "fail"
        verdict(level, f"{group}: {inside:.0f} % inside the board area",
                f"90 % of detections within {gap:.0f} px of it")
        failures += level == "fail"
    if args.save:
        save_cover_image(args.save, play, start, mask, points)
        verdict("info", f"overlay written to {args.save}", "green = board area, red dots = outside")
    print()
    print("VERDICT:", "the board covered the player's position" if failures == 0
          else "re-shoot the board where the player stands: knee to shoulder height, plus a few low poses")
    return 0 if failures == 0 else 1


def charuco_corners(path, seconds, detector):
    """某一时刻的 ChArUco 角点（1080p 坐标），先原尺寸再放大 2 倍。
    ChArUco corners at a timestamp in 1080p coordinates; tries 1x, then 2x upscale."""
    frames = read_gray(path, seconds, width=1920)
    if not len(frames):
        return None
    for scale in (1, 2):
        image = frames[0] if scale == 1 else cv2.resize(frames[0], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        corners, ids, _, _ = detector.detectBoard(image)
        if ids is not None and len(ids) >= MIN_CORNERS_WARN:
            return (corners.reshape(-1, 2) + 0.5) / scale - 0.5
    return None


def board_area(path, every, limit, pattern, board="chessboard"):
    """标定板在一个视角里扫过的区域（1080p 掩膜）和姿态数。
    Image area swept by the board in one view (1080p mask) and the pose count.
    ChArUco 每次检出的角点数不同，用角点中心判断是不是新姿态。
    ChArUco detections vary in corner count, so new poses are judged by the centre."""
    if board == "charuco":
        detector, find = cv2.aruco.CharucoDetector(create_board()), charuco_corners
    else:
        detector, find = ChessboardDetector(pattern), chessboard_corners
    stop = min(limit, probe(path)["duration"] - 0.2)
    mask = np.zeros((1080, 1920), np.uint8)
    poses = []
    t = 0.5
    while t < stop:
        corners = find(path, t, detector)
        if corners is not None and all(
                (pose_distance(corners, k) if len(corners) == len(k)
                 else np.linalg.norm(corners.mean(0) - k.mean(0))) >= DISTINCT_POSE_PX for k in poses):
            poses.append(corners)
            cv2.fillConvexPoly(mask, cv2.convexHull(corners.astype(np.int32)), 255)
        t += every
    return mask, len(poses)


def keypoint_pixels(raw_csv, size):
    """各部位（左右合并）有效检测的 1080p 坐标 / Valid 1080p positions per body part, both sides."""
    sx, sy = 1920 / size[0], 1080 / size[1]
    points = {g: [] for g in COVER_GROUPS}
    with Path(raw_csv).open(encoding="utf-8-sig", newline="") as source:
        for r in csv.DictReader(source):
            for g in COVER_GROUPS:
                for side in ("left", "right"):
                    if r.get(f"{side}_{g}_valid") in ("1", "True", "true"):
                        points[g].append((float(r[f"{side}_{g}_x"]) * sx, float(r[f"{side}_{g}_y"]) * sy))
    return {g: np.array(p).reshape(-1, 2) for g, p in points.items()}


def save_cover_image(path, play, start, mask, points):
    """打球画面上叠加板子扫过的区域（绿）和各部位位置（红点在区域外）。
    Play frame with the board area in green and keypoints (red = outside the area)."""
    frame = cv2.cvtColor(read_gray(play, start, width=1920)[0], cv2.COLOR_GRAY2BGR)
    frame[mask > 0] = (0.6 * frame[mask > 0] + 0.4 * np.array([0, 200, 0])).astype(np.uint8)
    for p in np.concatenate(list(points.values()))[::5]:
        x, y = int(np.clip(p[0], 0, 1919)), int(np.clip(p[1], 0, 1079))
        cv2.circle(frame, (x, y), 3, (0, 255, 0) if mask[y, x] else (0, 0, 255), -1)
    cv2.imwrite(str(path), frame)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    shot = sub.add_parser("shot", help="check one two-camera recording pair")
    shot.add_argument("left")
    shot.add_argument("right")
    shot.add_argument("--fps", type=float, default=60.0,
                      help="frame rate both cameras were set to, e.g. 120 for slow motion (default 60)")
    shot.add_argument("--board", choices=("chessboard", "charuco", "none"), default="chessboard",
                      help="calibration board type (default chessboard, the 900 x 600 mm board; "
                           "none for play recordings)")
    shot.add_argument("--pattern-size", type=int, nargs=2, default=(9, 6), metavar=("COLS", "ROWS"),
                      help="chessboard inner corners (default 9 6)")
    shot.add_argument("--still", type=float, default=30.0,
                      help="board counts as still below this speed, 1080p px/s (default 30)")
    shot.add_argument("--every", type=float, default=0.5,
                      help="board sampling interval in seconds (default 0.5)")
    shot.add_argument("--limit", type=float,
                      help="stop board sampling at N seconds on the left video (default: full overlap)")
    shot.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                      help=f"parallel board workers (default {DEFAULT_WORKERS}, 1 for serial, "
                           "at most 2 for ChArUco)")
    shot.add_argument("--max-scale", type=int, default=3,
                      help="ChArUco only: largest upscale factor (default 3)")
    shot.add_argument("--max-offset", type=float, default=30.0)
    shot.add_argument("--pose-frames", type=int, default=0,
                      help="also run a pose pass on N frames of the left view "
                           "(default off; 300 at 60 fps or 600 at 120 fps is about 5 s)")
    shot.add_argument("--pose-start", type=float, default=None,
                      help="left-view time where the pose sample starts (default: middle of the overlap)")
    shot.add_argument("--playing-hand", choices=("left", "right"), default=None,
                      help="hand holding the racket; required with --pose-frames")
    shot.set_defaults(func=check_shot)

    moved = sub.add_parser("moved", help="did one camera move between clips? (calibration vs play)")
    moved.add_argument("clips", nargs="+", help="two or more clips from the SAME camera; the first is the reference")
    moved.set_defaults(func=check_moved)

    cover = sub.add_parser("cover", help="did the board reach where the player stands? (one camera)")
    cover.add_argument("calib", help="shared calibration clip of this camera")
    cover.add_argument("play", help="play clip of the SAME camera")
    cover.add_argument("--board", choices=("chessboard", "charuco"), default="chessboard",
                       help="chessboard of any size (set --pattern-size), or the 5 x 7 DICT_4X4_50 ChArUco "
                            "design of generate_charuco_board.py printed at any size")
    cover.add_argument("--pattern-size", type=int, nargs=2, default=(9, 6), metavar=("COLS", "ROWS"),
                       help="chessboard inner corners (default 9 6; the A3 board is 7 4)")
    cover.add_argument("--every", type=float, default=1.0, help="board sampling interval in seconds (default 1)")
    cover.add_argument("--limit", type=float, default=90.0, help="only scan the first N seconds (default 90)")
    cover.add_argument("--pose-frames", type=int, default=300,
                       help="frames of the play clip for the pose pass (default 300)")
    cover.add_argument("--pose-start", type=float, default=None,
                       help="play-clip time where the pose sample starts (default: middle)")
    cover.add_argument("--keypoints", default=None,
                       help="reuse a raw_keypoints.csv made from this play clip instead of running the model")
    cover.add_argument("--save", default=None, help="write an overlay PNG of board area and keypoints")
    cover.set_defaults(func=check_cover)

    calib = sub.add_parser("calib", help="check a stereo.json for physical plausibility")
    calib.add_argument("stereo")
    calib.add_argument("--baseline", type=float, nargs=2, default=(2.0, 10.0),
                       metavar=("MIN", "MAX"), help="expected baseline in metres")
    calib.add_argument("--rms", type=float, default=0.5,
                       help="target stereo reprojection RMS in pixels (default 0.5)")
    calib.add_argument("--videos", nargs=2, metavar=("LEFT", "RIGHT"),
                       help="play videos to compare with the calibration resolution")
    calib.set_defaults(func=check_calib)

    args = parser.parse_args()
    if args.command == "shot":
        if not np.isfinite(args.every) or args.every <= 0:
            parser.error("--every must be a positive, finite number")
        if args.limit is not None and (not np.isfinite(args.limit) or args.limit <= 0):
            parser.error("--limit must be a positive, finite number")
        if args.workers < 1:
            parser.error("--workers must be at least 1")
    if args.command == "shot" and args.pose_frames and args.playing_hand is None:
        parser.error("--pose-frames needs --playing-hand left|right (check the video; it can change by player)")
    if args.command == "moved" and len(args.clips) < 2:
        parser.error("moved needs at least two clips from the same camera")
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()

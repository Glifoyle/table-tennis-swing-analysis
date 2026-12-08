"""Calibrate two cameras from corresponding ChArUco or chessboard video frames."""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from generate_charuco_board import create_board
from check_chessboard_detection import ChessboardDetector, object_points


MIN_CORNERS = 6
MIN_POSES = 6


def read_frame(path, seconds):
    # Match sync_video_audio's FFmpeg input seek and presentation timeline.
    result = subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-ss", f"{seconds:.6f}",
        "-i", str(path), "-map", "0:v:0", "-frames:v", "1",
        "-f", "image2pipe", "-c:v", "bmp", "-pix_fmt", "bgr24", "pipe:1",
    ], capture_output=True)
    if result.returncode or not result.stdout:
        raise ValueError(f"Cannot decode {path} at {seconds:g} s: {result.stderr.decode(errors='replace')}")
    frame = cv2.imdecode(np.frombuffer(result.stdout, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Invalid frame from {path} at {seconds:g} s")
    return frame


def read_corners(path, seconds, roi, detector):
    frame = read_frame(path, seconds)
    height, width = frame.shape[:2]
    x, y, w, h = roi or (0, 0, width, height)
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
        raise ValueError(f"ROI must lie inside the {width} x {height} video frame")
    crop = frame[y:y + h, x:x + w]
    best = {}
    for scale in (1, 2, 3, 4, 5):
        if scale > 1 and w * h * scale ** 2 > 9_000_000:
            break
        image = crop if scale == 1 else cv2.resize(
            crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )
        corners, ids, _, _ = detector.detectBoard(image)
        if ids is not None and len(ids) > len(best):
            # OpenCV resize places coordinates relative to pixel centres.
            points = (corners.reshape(-1, 2) + 0.5) / scale - 0.5 + (x, y)
            best = dict(zip(ids.ravel().tolist(), points))
        total = detector.total if isinstance(detector, ChessboardDetector) else detector.getBoard().getChessboardCorners().shape[0]
        if len(best) == total:
            break
    return best, (width, height)


def calibrate(left, right, pairs, left_roi, right_roi, board_type="charuco",
              pattern_size=(9, 6), square_size=0.07, distortion_model="full"):
    if board_type == "chessboard":
        board_points = object_points(pattern_size, square_size)
        detector = ChessboardDetector(pattern_size)
    else:
        board = create_board()
        board_points = board.getChessboardCorners()
        detector = cv2.aruco.CharucoDetector(board)

    def usable(ids):
        return len(ids) >= MIN_CORNERS and np.linalg.matrix_rank(
            board_points[list(ids), :2] - board_points[list(ids)[0], :2]
        ) == 2
    views = ([], [])
    shared = []
    for left_time, right_time in pairs:
        a, size_a = read_corners(left, left_time, left_roi, detector)
        b, size_b = read_corners(right, right_time, right_roi, detector)
        common = sorted(a.keys() & b.keys())
        print(f"{left_time:7.3f} / {right_time:7.3f} s: left {len(a):2}, right {len(b):2}, shared {len(common):2}")
        for view, points in zip(views, (a, b)):
            if usable(points):
                ids = sorted(points)
                view.append((board_points[ids], np.array([points[i] for i in ids], np.float32)))
        if usable(common):
            shared.append((board_points[common], np.array([a[i] for i in common], np.float32),
                           np.array([b[i] for i in common], np.float32)))
    print(f"Frames used: left {len(views[0])}, right {len(views[1])}, shared {len(shared)}")
    if min(len(views[0]), len(views[1]), len(shared)) < MIN_POSES:
        raise ValueError(f"Need at least {MIN_POSES} usable pairs from distinct board poses")

    def mono(view, size):
        object_points, image_points = zip(*view)
        # 板子只覆盖画面一部分时，高阶畸变项会过拟合（11/26：k2 -9.3, k3 +40.7）；k1 模型更稳。
        # With partial frame coverage the higher-order terms overfit (26 Nov: k2 -9.3,
        # k3 +40.7); the k1-only model is more stable.
        flags = {"full": 0,
                 "k1k2": cv2.CALIB_FIX_K3,
                 "k1": cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST}[distortion_model]
        rms, matrix, distortion, _, _ = cv2.calibrateCamera(object_points, image_points, size, None, None,
                                                            flags=flags)
        return rms, matrix, distortion

    rms_a, ka, da = mono(views[0], size_a)
    rms_b, kb, db = mono(views[1], size_b)
    objects, pixels_a, pixels_b = zip(*shared)
    rms_stereo, _, _, _, _, rotation, translation, _, _ = cv2.stereoCalibrate(
        objects, pixels_a, pixels_b, ka, da, kb, db, size_a, flags=cv2.CALIB_FIX_INTRINSIC
    )
    print(f"RMS reprojection error (px): left {rms_a:.3f}, right {rms_b:.3f}, stereo {rms_stereo:.3f}")
    return {
        "units": "m",
        "board": {"type": board_type,
                  "inner_corners": list(pattern_size) if board_type == "chessboard" else [4, 6],
                  "square_size_m": square_size if board_type == "chessboard" else 0.03},
        "left": {"image_size": size_a, "camera_matrix": ka.tolist(), "distortion": da.ravel().tolist()},
        "right": {"image_size": size_b, "camera_matrix": kb.tolist(), "distortion": db.ravel().tolist()},
        "rotation_left_to_right": rotation.tolist(),
        "translation_left_to_right": translation.ravel().tolist(),
        "rms_px": {"left": rms_a, "right": rms_b, "stereo": rms_stereo},
        "stereo_pair_count": len(shared),
        "distortion_model": distortion_model,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("pairs", type=Path, help="JSON array of [left_seconds, right_seconds] pairs")
    parser.add_argument("output", type=Path)
    parser.add_argument("--board", choices=("charuco", "chessboard"), default="charuco")
    parser.add_argument("--pattern-size", type=int, nargs=2, default=(9, 6), metavar=("COLS", "ROWS"),
                        help="Chessboard inner corners, default: 9 6")
    parser.add_argument("--square-size", type=float, default=0.07,
                        help="Chessboard square edge in metres, default: 0.07 (verify physically)")
    parser.add_argument("--distortion-model", choices=("full", "k1k2", "k1"), default="full",
                        help="lens distortion terms to fit: full (k1 k2 p1 p2 k3, default), "
                             "k1k2 (no k3), k1 (k1 only; use when the board did not reach the frame edges)")
    parser.add_argument("--left-roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--right-roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new calibration output path")
    try:
        if args.board == "chessboard":
            object_points(args.pattern_size, args.square_size)
        pairs = np.asarray(json.loads(args.pairs.read_text()), dtype=float)
        if pairs.ndim != 2 or pairs.shape[1] != 2 or len(pairs) < MIN_POSES or (
            not np.isfinite(pairs).all() or (pairs < 0).any()
            or any(len(set(times)) != len(pairs) for times in pairs.T)
        ):
            raise ValueError(f"Provide at least {MIN_POSES} distinct, nonnegative timestamp pairs")
        result = calibrate(args.left, args.right, pairs, args.left_roi, args.right_roi,
                           args.board, args.pattern_size, args.square_size, args.distortion_model)
        payload = json.dumps(result, indent=2, allow_nan=False)
        with args.output.open("x") as file:
            file.write(payload + "\n")
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"Calibration failed: {error}\n")


if __name__ == "__main__":
    main()

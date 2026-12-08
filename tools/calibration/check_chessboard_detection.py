"""Detect a plain chessboard and save a numbered corner preview."""

import argparse
from pathlib import Path

import cv2
import numpy as np


def object_points(pattern_size, square_size):
    if min(pattern_size) < 3 or not np.isfinite(square_size) or square_size <= 0:
        raise ValueError("Need at least 3 x 3 inner corners and a positive square size")
    points = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    points[:, :2] = np.mgrid[:pattern_size[0], :pattern_size[1]].T.reshape(-1, 2)
    return points * square_size


def find_chessboard_sb(gray, pattern_size, flags=0):
    """cv2.findChessboardCornersSB，调用期间关掉 OpenCL 和多线程。
    findChessboardCornersSB with OpenCL and worker threads off for the call.

    OpenCV 4.11（Apple M4 Pro）上只要开着其中任一项就会段错误，两项都关才稳定
    （2026-12-08，540p/1200 px/1080p 各试 3 次）。调用结束后恢复原设置。
    On OpenCV 4.11 (Apple M4 Pro) it segfaults unless both are off (8 Dec 2026,
    3 runs each at 540p, 1200 px and 1080p). The settings are restored afterwards.
    """
    threads, opencl = cv2.getNumThreads(), cv2.ocl.useOpenCL()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    try:
        return cv2.findChessboardCornersSB(gray, tuple(pattern_size), flags=flags)
    finally:
        cv2.setNumThreads(threads)
        cv2.ocl.setUseOpenCL(opencl)


class ChessboardDetector:
    def __init__(self, pattern_size):
        self.pattern_size = tuple(pattern_size)
        self.total = int(np.prod(pattern_size))

    def detectBoard(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        if max(gray.shape) > 1600:
            h, w = gray.shape
            scale = 1200 / max(h, w)
            small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            found, points = find_chessboard_sb(small, self.pattern_size,
                                               flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
            if found:
                points[:, :, 0] = (points[:, :, 0] + 0.5) * w / small.shape[1] - 0.5
                points[:, :, 1] = (points[:, :, 1] + 0.5) * h / small.shape[0] - 0.5
                cv2.cornerSubPix(gray, points, (4, 4), (-1, -1),
                                 (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 25, 0.01))
                return points, np.arange(self.total, dtype=np.int32)[:, None], None, None
        found, corners = find_chessboard_sb(
            gray, self.pattern_size, flags=cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        ids = np.arange(self.total, dtype=np.int32).reshape(-1, 1) if found else None
        return corners if found else None, ids, None, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="PNG/JPEG photo (convert HEIC first)")
    parser.add_argument("--output", type=Path, default=Path("detected_chessboard.png"))
    parser.add_argument("--pattern-size", type=int, nargs=2, default=(9, 6), metavar=("COLS", "ROWS"))
    args = parser.parse_args()
    try:
        object_points(args.pattern_size, 1.0)
        if args.output.exists() or args.output.resolve() == args.image.resolve():
            raise ValueError("Choose a new output path; existing files are not overwritten")
        image = cv2.imread(str(args.image))
        if image is None:
            raise ValueError(f"Could not read image: {args.image}")
        detector = ChessboardDetector(args.pattern_size)
        corners, ids, _, _ = detector.detectBoard(image)
        print(f"Detected chessboard corners: {0 if ids is None else len(ids)}/{detector.total}")
        if ids is None:
            raise ValueError("Complete chessboard not detected; check size, visibility and sharpness")
        cv2.drawChessboardCorners(image, detector.pattern_size, corners, True)
        for point, corner_id in zip(corners.reshape(-1, 2), ids.ravel()):
            x, y = np.rint(point).astype(int)
            cv2.putText(image, str(corner_id), (x + 6, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        # Exclusive creation protects existing outputs.
        ok, encoded = cv2.imencode(args.output.suffix, image)
        if not ok:
            raise ValueError("Could not encode output image")
        with args.output.open("xb") as output:
            output.write(encoded.tobytes())
        print(f"Saved {args.output}")
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"Detection failed: {error}\n")


if __name__ == "__main__":
    main()

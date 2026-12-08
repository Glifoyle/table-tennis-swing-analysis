"""Select stationary, distinct chessboard poses from a sync_video_audio preview.

默认 9 x 6 内角点（900 x 600 mm 板）；A3 自印板用 --pattern-size 7 4。
Default 9 x 6 inner corners (900 x 600 mm board); use --pattern-size 7 4 for the A3 print.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from check_chessboard_detection import find_chessboard_sb


def corners(image, pattern=(9, 6)):
    found, points = find_chessboard_sb(image, pattern)
    return points.reshape(-1, 2) if found else None


def distance(a, b):
    # The detector can reverse the indexing of a board.
    return min(np.median(np.linalg.norm(a - order, axis=1)) for order in (b, b[::-1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('preview', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--offset', required=True, type=float, help='Left minus right seconds')
    parser.add_argument('--pattern-size', type=int, nargs=2, default=(9, 6), metavar=('COLS', 'ROWS'),
                        help='chessboard inner corners (default 9 6; A3 board 7 4)')
    args = parser.parse_args()
    cap = cv2.VideoCapture(str(args.preview))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0 or not np.isfinite(args.offset):
        parser.error('Preview unreadable or invalid offset')
    previous = None
    poses, pairs = [], []
    stride = max(1, round(fps / 8))
    index = 0
    try:
        while cap.grab():
            if index % stride == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                views = [corners(part, tuple(args.pattern_size)) for part in np.hsplit(gray, 2)]
                if any(view is None for view in views):
                    previous = None
                else:
                    if previous is not None and max(map(distance, views, previous)) <= 4:
                        if all(max(map(distance, views, pose)) >= 8 for pose in poses):
                            t = index / fps
                            pairs.append([round(t + max(args.offset, 0), 4),
                                          round(t + max(-args.offset, 0), 4)])
                            poses.append(views)
                    previous = views
            index += 1
    finally:
        cap.release()
    print(f'{len(pairs)} distinct low-motion candidate pairs detected at preview resolution')
    if len(pairs) < 6:
        parser.exit(1, 'Too few for calibration; no pairs file written.\n')
    with args.output.open('x') as f:
        json.dump(pairs, f, indent=2)
    print(args.output)


if __name__ == '__main__':
    main()

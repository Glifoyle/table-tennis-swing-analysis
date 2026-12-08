"""Detect and annotate ChArUco corners in a board image or photo."""

import argparse
from pathlib import Path

import cv2

from generate_charuco_board import create_board


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, default=Path("detected_board.png"))
    args = parser.parse_args()

    if args.image.resolve() == args.output.resolve():
        parser.error("The output path must differ from the input image path.")

    image = cv2.imread(str(args.image))
    if image is None:
        parser.exit(1, f"Could not read image: {args.image}\n")

    board = create_board()
    detector = cv2.aruco.CharucoDetector(board)
    corners, ids, _, _ = detector.detectBoard(image)
    count = 0 if ids is None else len(ids)
    total = len(board.getChessboardCorners())
    print(f"Detected ChArUco corners: {count}/{total}")

    if count:
        for (x, y), corner_id in zip(corners.reshape(-1, 2), ids.ravel()):
            point = (round(float(x)), round(float(y)))
            cv2.circle(image, point, 4, (0, 0, 255), -1)
            cv2.putText(
                image, str(corner_id), (point[0] + 6, point[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA,
            )
    if not cv2.imwrite(str(args.output), image):
        parser.exit(1, f"Could not write image: {args.output}\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()

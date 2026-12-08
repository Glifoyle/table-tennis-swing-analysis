"""Generate the ChArUco board image used by the calibration tools."""

import argparse
from pathlib import Path

import cv2


def create_board():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    # Dimensions are in metres.
    return cv2.aruco.CharucoBoard((5, 7), 0.030, 0.022, dictionary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("charuco_board.png"))
    args = parser.parse_args()

    image = create_board().generateImage((900, 1260))
    if not cv2.imwrite(str(args.output), image):
        parser.exit(1, f"Could not write image: {args.output}\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()

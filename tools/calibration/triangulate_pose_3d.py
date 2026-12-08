"""Triangulate matching 2D pose observations using a stereo calibration."""

import argparse
from bisect import bisect_left
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np


def read_observations(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fields = set(reader.fieldnames or [])
        if not {"source_frame_0based", "source_time_s", "track_id"} <= fields:
            raise ValueError(f"Expected a 2D pose CSV: {path}")
        points = {
            name.removesuffix("_confidence") for name in fields if name.endswith("_confidence")
        }
        points = {p for p in points if {f"{p}_x", f"{p}_y"} <= fields}
        rows = list(reader)
    times = [float(row["source_time_s"]) for row in rows]
    if not times or not all(map(math.isfinite, times)) or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError(f"Expected strictly increasing, finite source timestamps: {path}")
    return rows, times, points


def pair_rows(left_rows, left_times, right_rows, right_times, offset, tolerance):
    first_unused = 0
    for left, time in zip(left_rows, left_times):
        expected = time - offset
        index = bisect_left(right_times, expected, lo=first_unused)
        candidates = [i for i in (index - 1, index) if first_unused <= i < len(right_times)]
        best = min(candidates, key=lambda i: abs(right_times[i] - expected), default=None)
        if best is None or abs(right_times[best] - expected) > tolerance:
            yield left, None, None
            continue
        first_unused = best + 1
        yield left, right_rows[best], right_times[best] - expected


class StereoCamera:
    def __init__(self, calibration):
        if calibration["units"] != "m":
            raise ValueError("Expected calibration with units in metres")
        self.matrices = [np.asarray(calibration[side]["camera_matrix"], dtype=float) for side in ("left", "right")]
        self.distortions = [np.asarray(calibration[side]["distortion"], dtype=float) for side in ("left", "right")]
        self.sizes = [tuple(calibration[side]["image_size"]) for side in ("left", "right")]
        if any(len(size) != 2 or any(not isinstance(n, int) or n <= 0 for n in size) for size in self.sizes):
            raise ValueError("Expected positive integer image dimensions")
        self.rotation = np.asarray(calibration["rotation_left_to_right"], dtype=float).reshape(3, 3)
        self.translation = np.asarray(calibration["translation_left_to_right"], dtype=float).reshape(3)
        if any(not np.isfinite(a).all() for a in (*self.matrices, *self.distortions, self.rotation, self.translation)):
            raise ValueError("Calibration contains nonfinite values")
        if any(k.shape != (3, 3) or min(k[0, 0], k[1, 1]) <= 0 for k in self.matrices):
            raise ValueError("Invalid camera matrix")
        if (not np.allclose(self.rotation.T @ self.rotation, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(self.rotation), 1, atol=1e-5)
                or np.linalg.norm(self.translation) < 1e-6):
            raise ValueError("Invalid stereo rotation or baseline")
        self.projections = np.column_stack((np.eye(3), np.zeros(3))), np.column_stack((self.rotation, self.translation))
        self.rvecs = np.zeros(3), cv2.Rodrigues(self.rotation)[0]
        self.tvecs = np.zeros(3), self.translation

    def triangulate(self, pixels, max_error):
        normalized = [
            cv2.undistortPoints(pixel.reshape(1, 1, 2), matrix, distortion).reshape(2, 1)
            for pixel, matrix, distortion in zip(pixels, self.matrices, self.distortions)
        ]
        homogeneous = cv2.triangulatePoints(*self.projections, *normalized).ravel()
        if not np.isfinite(homogeneous).all() or abs(homogeneous[3]) < 1e-10:
            return None, None, "degenerate"
        xyz = homogeneous[:3] / homogeneous[3]
        if xyz[2] <= 0 or (self.rotation @ xyz + self.translation)[2] <= 0:
            return None, None, "behind_camera"

        errors = []
        for pixel, rvec, tvec, matrix, distortion in zip(
            pixels, self.rvecs, self.tvecs, self.matrices, self.distortions
        ):
            projected, _ = cv2.projectPoints(xyz.reshape(1, 3), rvec, tvec, matrix, distortion)
            errors.append(float(np.linalg.norm(projected.ravel() - pixel)))
        if not all(map(math.isfinite, errors)):
            return None, None, "degenerate"
        if max(errors) > max_error:
            return None, errors, "reprojection_error"
        return xyz, errors, "ok"


def read_pixel(row, point, threshold, size):
    if not row["track_id"] or not all(row[f"{point}_{field}"] for field in ("x", "y", "confidence")):
        return None
    x, y, confidence = (float(row[f"{point}_{field}"]) for field in ("x", "y", "confidence"))
    width, height = size
    if confidence >= threshold and 0 <= x < width and 0 <= y < height:
        return np.array([x, y], dtype=float)
    return None


def reconstruct(camera, pairs, points, threshold, max_error):
    for left, right, difference in pairs:
        for point in points:
            row = {
                "left_frame": left["source_frame_0based"],
                "left_time_s": left["source_time_s"],
                "keypoint": point,
                "status": "no_time_match",
            }
            if right is not None:
                row.update(right_frame=right["source_frame_0based"], right_time_s=right["source_time_s"],
                           time_residual_ms=f"{difference * 1000:.3f}", status="missing_2d")
                pixels = [read_pixel(source, point, threshold, size)
                          for source, size in zip((left, right), camera.sizes)]
                if all(pixel is not None for pixel in pixels):
                    xyz, errors, row["status"] = camera.triangulate(pixels, max_error)
                    if errors is not None:
                        row.update(zip(("left_error_px", "right_error_px"), errors))
                    if xyz is not None:
                        row.update(zip(("x_m", "y_m", "z_m"), xyz))
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left_csv", type=Path)
    parser.add_argument("right_csv", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--offset", type=float, required=True, help="Left time minus right time, in seconds")
    parser.add_argument("--time-tolerance-ms", type=float, default=12)
    parser.add_argument("--min-confidence", type=float, default=0.5)
    parser.add_argument("--max-error-px", type=float, default=8)
    args = parser.parse_args()

    if not all(map(math.isfinite, (args.offset, args.time_tolerance_ms, args.min_confidence, args.max_error_px))):
        parser.error("Numeric settings must be finite")
    if min(args.time_tolerance_ms, args.max_error_px) <= 0 or not 0 < args.min_confidence <= 1:
        parser.error("Use positive tolerances and a confidence threshold in (0, 1]")
    try:
        camera = StereoCamera(json.loads(args.calibration.read_text()))
        left_rows, left_times, left_points = read_observations(args.left_csv)
        right_rows, right_times, right_points = read_observations(args.right_csv)
        points = sorted(left_points & right_points)
        if not points:
            raise ValueError("Both CSV files must have at least one shared keypoint")
        pairs = pair_rows(left_rows, left_times, right_rows, right_times, args.offset, args.time_tolerance_ms / 1000)
        rows = list(reconstruct(camera, pairs, points, args.min_confidence, args.max_error_px))
        valid = sum(row["status"] == "ok" for row in rows)
        fields = ["left_frame", "left_time_s", "right_frame", "right_time_s", "time_residual_ms",
                  "keypoint", "x_m", "y_m", "z_m", "left_error_px", "right_error_px", "status"]
        with args.output.open("x", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {valid}/{len(rows)} valid 3D observations to {args.output}")
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as error:
        parser.exit(1, f"Reconstruction failed: {error}\n")


if __name__ == "__main__":
    main()

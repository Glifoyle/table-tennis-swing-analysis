"""从报告审计表选择两个候选，以腕速峰值对齐，导出并排二维骨架慢动作。"""
import argparse
import csv
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def panel_data(audit, cache, clip, candidate, cycle):
    candidates = {int(r["candidate"]): r for r in audit if r["clip"] == clip}
    number = int(candidate)
    if number not in candidates:
        raise ValueError(f"候选清单中找不到 {clip} #{number}")
    hit = candidates[number]
    peak = float(hit["time_s"])
    rows = read_rows(cache / clip / "raw_keypoints.csv")
    times = np.array([float(r["time_s"]) for r in rows])
    roi = json.loads((cache / clip / "sampling.json").read_text())["roi"]
    start, end = peak - .30, peak + .30
    if cycle:
        if number + 1 not in candidates:
            raise ValueError(f"{clip} #{number} 后面缺少下一次候选，无法确定周期终点")
        indices = [int(hit["T1"]), int(hit["T3"]), int(candidates[number + 1]["T1"])]
        if not 0 <= indices[0] < indices[1] < indices[2] < len(rows):
            raise ValueError(f"{clip} 的周期边界无效")
        start, end = times[indices[0]], times[indices[2]]
        if not np.isclose(times[indices[1]], peak, rtol=0, atol=.0001):
            raise ValueError(f"{clip} 的审计表与缓存时间不匹配")
    if start < times[0] or end > times[-1]:
        raise ValueError(f"{clip} 的候选超出可播放区间")
    return rows, times, peak, roi, start, end


CHAINS = [
    [side + "_" + part for part in parts]
    for side in ("left", "right")
    for parts in (("wrist", "elbow", "shoulder", "hip", "knee", "ankle", "foot"),)
] + [["left_shoulder", "right_shoulder"], ["left_hip", "right_hip"]]


def draw(data, label, progress, color, cycle):
    rows, times, peak, (x, y, width, height), start, end = data
    elapsed = progress * (end - start)
    row = rows[np.argmin(np.abs(times - (start + elapsed)))]
    img = np.full((500, 500, 3), 250, np.uint8)
    scale = min(470 / width, 420 / height)
    for chain in CHAINS:
        previous = None
        for name in chain:
            point = None
            if row[name + "_valid"] == "1":
                point = (round(250 + (float(row[name + "_x"]) - x - width / 2) * scale),
                         round(270 + (float(row[name + "_y"]) - y - height / 2) * scale))
                if previous is not None:
                    cv2.line(img, previous, point, color, 3, cv2.LINE_AA)
                cv2.circle(img, point, 4, color, -1, cv2.LINE_AA)
            previous = point
    cv2.putText(img, label, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, .7, color, 2)
    caption = f"wrist peak {start + elapsed - peak:+.3f} s"
    if cycle:
        caption = f"{progress:.0%}   {elapsed:.3f} / {end-start:.3f} s   peak at {peak-start:.3f} s"
    cv2.putText(img, caption, (15, 490),
                cv2.FONT_HERSHEY_SIMPLEX, .55, color, 1, cv2.LINE_AA)
    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, default=Path(__file__).resolve().parents[2]
                        / "analysis_outputs/feedback_20261211")
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--left", nargs=2, required=True, metavar=("CLIP", "CANDIDATE"))
    parser.add_argument("--right", nargs=2, required=True, metavar=("CLIP", "CANDIDATE"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cycle", action="store_true",
                        help="从本次候选起点到同组下次候选起点，各自归一化到 0–100%%")
    args = parser.parse_args()
    audit = read_rows(args.audit)
    try:
        panels = [panel_data(audit, args.session / "pose_final", *selection, args.cycle)
                  for selection in (args.left, args.right)]
    except ValueError as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    for progress in np.linspace(0, 1, 101 if args.cycle else 37):
        left = draw(panels[0], " #".join(args.left), progress, (110, 120, 10), args.cycle)
        right = draw(panels[1], " #".join(args.right), progress, (40, 100, 185), args.cycle)
        frames.append(np.hstack((left, right)).tobytes())
    subprocess.run(["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "bgr24",
                    "-s", "1000x500", "-r", "25" if args.cycle else "10", "-i", "pipe:0", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.output)],
                   input=b"".join(frames), check=True)


if __name__ == "__main__":
    main()

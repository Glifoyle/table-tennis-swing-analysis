"""把 mediapipe_main.py 的 raw_keypoints.csv 转成 triangulate_pose_3d.py 能读的格式。
Convert mediapipe_main.py raw_keypoints.csv into the input of triangulate_pose_3d.py.

时间取自视频里每一帧的真实时间戳；像素坐标按需缩放到标定时的分辨率。
Times come from each frame's timestamp in the video; pixels are rescaled to the
calibration resolution when the two differ.

用法 / Usage:
    python tools/calibration/convert_keypoints_for_3d.py run/raw_keypoints.csv VIDEO.MOV out_2d.csv \
        --calibration stereo.json --side left
"""
import argparse, csv, json, subprocess
from pathlib import Path


def frame_times(video):
    """每帧的显示时间（秒），按顺序 / Presentation time of every frame, in order."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "packet=pts_time:stream=width,height", "-of", "json", str(video)],
                         check=True, stdout=subprocess.PIPE).stdout
    info = json.loads(out)
    times = sorted(float(p["pts_time"]) for p in info["packets"] if "pts_time" in p)
    return times, (info["streams"][0]["width"], info["streams"][0]["height"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("raw_csv", type=Path)
    parser.add_argument("video", type=Path, help="the video that mediapipe_main.py processed")
    parser.add_argument("output", type=Path)
    parser.add_argument("--calibration", type=Path, help="stereo.json; rescale pixels to its image_size")
    parser.add_argument("--side", choices=("left", "right"), default="left")
    args = parser.parse_args()
    times, (width, height) = frame_times(args.video)
    sx = sy = 1.0
    if args.calibration:
        cw, ch = json.loads(args.calibration.read_text())[args.side]["image_size"]
        sx, sy = cw / width, ch / height
    with args.raw_csv.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    # 只取有可见度的身体关键点；重心（center）不是观测值，不参与三角化
    # Body keypoints with a visibility only; the centre of mass is derived, not observed
    points = [c[:-2] for c in rows[0] if c.endswith("_x") and f"{c[:-2]}_visibility" in rows[0]]
    fields = ["source_frame_0based", "source_time_s", "track_id"] + [
        f"{p}_{k}" for p in points for k in ("x", "y", "confidence")]
    with args.output.open("x", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            i = int(r["frame_idx"]) - 1                      # frame_idx 从 1 开始 / starts at 1
            out = {"source_frame_0based": i, "source_time_s": f"{times[i]:.6f}", "track_id": r["target_id"]}
            for p in points:                                 # 无效点留空 / leave invalid points empty
                ok = r[f"{p}_valid"] == "1"
                out.update({f"{p}_x": f"{float(r[f'{p}_x']) * sx:.3f}" if ok else "",
                            f"{p}_y": f"{float(r[f'{p}_y']) * sy:.3f}" if ok else "",
                            f"{p}_confidence": r[f"{p}_visibility"] if ok else ""})
            writer.writerow(out)
    print(f"Saved {len(rows)} frames, {len(points)} keypoints to {args.output} (scale {sx:.3f} x {sy:.3f})")


if __name__ == "__main__":
    main()

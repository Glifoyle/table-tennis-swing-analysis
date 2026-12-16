"""从两段原片标记周期起点、触球、下次周期起点，导出触球同步的骨架叠加视频。"""
import argparse
import csv
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np


def read_at(cap, frame):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame) - 1)
    ok, image = cap.read()
    if not ok:
        raise ValueError(f"无法读取第 {frame} 帧")
    return image


def feedback_pose(video):
    root = Path(__file__).resolve().parents[2]
    for meta in (root / "analysis_outputs/feedback_20261211/pose_final").glob("*/sampling.json"):
        info = json.loads(meta.read_text())
        if (root / info["video"]).resolve() == video.resolve():
            return meta.with_name("raw_keypoints.csv")
    return None


def contact_candidates(cap, pose_path, start, end, hand):
    from contact_tracking import color_candidates, find_hits, link_balls, locate

    with pose_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    source = np.array([int(r["source_frame_idx"]) for r in rows])
    wrist = hand + "_wrist"
    coords = np.array([[float(r[wrist+"_x"]), float(r[wrist+"_y"])]
                       if r[wrist+"_valid"] == "1" else [np.nan, np.nan] for r in rows])
    # Interpolate the search region only. Detect ball and racket on actual original frames.
    frames = np.arange(start, end + 1)
    wrists = np.column_stack([np.interp(frames, source, axis, left=np.nan, right=np.nan)
                              for axis in coords.T])
    fps = cap.get(cv2.CAP_PROP_FPS)
    diameter = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) / 49
    cap.set(cv2.CAP_PROP_POS_FRAMES, start - 1)
    balls, rackets = [], []
    previous = None
    for frame, xy in zip(frames, wrists):
        ok, image = cap.read()
        if not ok:
            raise ValueError(f"无法读取第 {frame} 帧")
        found, previous = locate(image, xy, diameter, color_candidates, previous)
        balls.append(found)
        rackets.append(previous)
    tracks = link_balls(balls, diameter, fps)
    hits = find_hits(tracks, rackets, wrists, fps, diameter, .35)
    return [start + h["index"] for h in sorted(hits, key=lambda h: h["cost"])
            if start < start + h["index"] < end]


def pick(cap, total, side, pose_path=None, hand="right", between=False):
    title = f"{side} | A/D: step | J/L: jump 30 | Space: mark | Esc: cancel"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, 960, 600)
    cv2.createTrackbar("frame minus 1", title, 0, total - 1, lambda _: None)
    marks = []
    prompts = ["cycle start", "contact", "next cycle start"]
    if pose_path:
        prompts = ["cycle start", "next cycle start", "contact (verify; N: next candidate)"]
    if between:
        prompts = ["first contact", "next contact (same player)"]
        if pose_path:
            prompts = [t + " | F: search nearby, N: next" for t in prompts]
    hits = []
    candidate = 0
    try:
        while len(marks) < len(prompts):
            frame = 1 + cv2.getTrackbarPos("frame minus 1", title)
            image = read_at(cap, frame)
            cv2.putText(image, f"Mark {prompts[len(marks)]} | frame {frame}", (20, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 230, 255), 3, cv2.LINE_AA)
            cv2.imshow(title, image)
            key = cv2.waitKey(50) & 255
            if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise ValueError("已取消选帧")
            checking = bool(not between and pose_path and len(marks) == 2)
            if between and pose_path and key == ord("f"):
                radius = max(4, round(.5 * cap.get(cv2.CAP_PROP_FPS)))
                lo = max(marks[-1] if marks else 1, frame - radius)
                hi = min(total, frame + radius)
                hits = contact_candidates(cap, pose_path, lo, hi, hand) if hi > lo else []
                hits.sort(key=lambda hit: abs(hit - frame))
                candidate = 0
                print(f"{side} 附近候选：{hits or '未检出，可逐帧确认'}", flush=True)
                if hits:
                    cv2.setTrackbarPos("frame minus 1", title, hits[0] - 1)
            if (checking or between) and hits and key == ord("n"):
                candidate = (candidate + 1) % len(hits)
                cv2.setTrackbarPos("frame minus 1", title, hits[candidate] - 1)
            valid = marks[0] < frame < marks[1] if checking else not marks or frame > marks[-1]
            if key == 32 and valid:
                marks.append(frame)
                print(f"{side}: {prompts[len(marks)-1]} = {frame}", flush=True)
                if between:
                    hits = []
                elif pose_path and len(marks) == 2:
                    hits = contact_candidates(cap, pose_path, *marks, hand)
                    print(f"{side} 触球候选（原片帧号）：{hits or '未检出，请手动选帧'}", flush=True)
                    cv2.setTrackbarPos("frame minus 1", title, (hits[0] if hits else marks[0]+1) - 1)
            steps = {ord("a"): -1, ord("d"): 1, ord("j"): -30, ord("l"): 30}
            if key in steps:
                cv2.setTrackbarPos("frame minus 1", title, min(total-1, max(0, frame-1+steps[key])))
    finally:
        cv2.destroyAllWindows()
    return sorted(marks)


def frame_schedule(marks):
    start, contact, end = marks
    before = np.linspace(start, contact, 51)
    after = np.linspace(contact, end, 51)[1:]
    return np.rint(np.concatenate((before, after))).astype(int)


def two_contact_schedule(path, marks, total):
    # MOV/H.264 has one packet per frame. Sort presentation times to undo B-frame reordering.
    probe = ["ffprobe", "-v", "error", "-select_streams", "v:0"]
    result = subprocess.run([*probe, "-show_packets", "-show_entries", "packet=pts_time,flags",
                             "-of", "json", str(path)], check=True, capture_output=True, text=True)
    packets = json.loads(result.stdout)["packets"]
    times = np.sort([float(pkt.get("pts_time", "nan")) for pkt in packets
                     if "D" not in pkt.get("flags", "")])
    if len(times) != total or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        times = decoded_times(path)
    if len(times) != total or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError(f"{path.name} 的原片时间戳与解码帧无法对应")
    return schedule_from_times(path, times, marks)


def decoded_times(path):
    result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                             "-show_frames", "-show_entries", "frame=best_effort_timestamp_time",
                             "-of", "json", str(path)], check=True, capture_output=True, text=True)
    return np.array([float(f.get("best_effort_timestamp_time", "nan"))
                      for f in json.loads(result.stdout)["frames"]])


def schedule_from_times(path, times, marks):
    first, last = times[np.asarray(marks) - 1]
    if first - times[0] < .5 or times[-1] - last < .5:
        raise ValueError(f"{path.name} 选中的周期前后不足半秒，请选片中间的周期")
    targets = np.r_[np.linspace(first-.5, first, 26)[:-1], np.linspace(first, last, 101),
                    np.linspace(last, last+.5, 26)[1:]]
    hi = np.searchsorted(times, targets).clip(1, len(times)-1)
    nearest = np.where(targets-times[hi-1] < times[hi]-targets, hi-1, hi)
    return nearest + 1, last - first


def render(path, side, marks, roi, hand, between=False):
    import mediapipe as mp

    cap = cv2.VideoCapture(str(path))
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or total < 3:
            raise ValueError(f"无法打开视频或视频过短：{path}")
        if marks is None:
            cache = feedback_pose(path)
            if between:
                print(f"{side}: 依次选同一人连续两次触球。"
                      + ("可按 F 在光标前后半秒搜索候选。" if cache else ""), flush=True)
            else:
                print(f"{side}: " + ("先标本次起点、下次起点，再复核触球候选" if cache else
                                  "无匹配的报告缓存，依次标起点、触球、下次起点"), flush=True)
            marks = pick(cap, total, side, cache, hand, between)
        if between:
            if not 1 <= marks[0] < marks[1] <= total:
                raise ValueError(f"{side} 需要 1 ≤ 第一次触球 < 第二次触球 ≤ {total}")
            schedule, duration = two_contact_schedule(path, marks, total)
            print(f"{side} 两次触球间隔 {duration:.3f} 秒")
        elif not 1 <= marks[0] < marks[1] < marks[2] <= total:
            raise ValueError(f"{side} 需要 1 ≤ 起点 < 触球 < 下次起点 ≤ {total}")
        else:
            schedule = frame_schedule(marks)
        print(f"{side} {path.name}: {marks}", flush=True)
        panels = []
        previous = None
        with mp.solutions.pose.Pose(model_complexity=1, static_image_mode=True) as pose:
            for idx, frame in enumerate(schedule):
                if frame != previous:
                    if previous is not None and 0 < frame - previous <= 20:
                        for _ in range(frame - previous):
                            if not cap.grab():
                                raise ValueError(f"无法解码第 {frame} 帧")
                        ok, image = cap.retrieve()
                        if not ok:
                            raise ValueError(f"无法读取第 {frame} 帧")
                    else:
                        image = read_at(cap, frame)
                    if roi:
                        x, y, w, h = roi
                        if min(x, y) < 0 or min(w, h) <= 0 or x+w > image.shape[1] or y+h > image.shape[0]:
                            raise ValueError(f"{side} 裁剪区域超出画面")
                        image = image[y:y+h, x:x+w]
                    scale = min(640/image.shape[1], 440/image.shape[0])
                    view = cv2.resize(image, (max(1, round(image.shape[1]*scale)),
                                              max(1, round(image.shape[0]*scale))))
                    result = pose.process(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
                    mp.solutions.drawing_utils.draw_landmarks(view, result.pose_landmarks,
                                                             mp.solutions.pose.POSE_CONNECTIONS)
                    previous = frame
                tile = np.zeros((480, 640, 3), np.uint8)
                x = (640-view.shape[1])//2
                y = (440-view.shape[0])//2
                tile[y:y+view.shape[0], x:x+view.shape[1]] = view
                caption = f"{side}  frame {frame}" + ("  CONTACT (marked)" if idx == 50 else "")
                if between:
                    phase = "lead-in" if idx < 25 else "follow-through" if idx > 125 else f"{idx-25}%"
                    if idx in (25, 125):
                        phase = "CONTACT 1" if idx == 25 else "CONTACT 2"
                    caption = f"{side}  #{frame}  {phase}  |  cycle {duration:.3f}s"
                if result.pose_landmarks is None:
                    caption += "  pose missing"
                cv2.putText(tile, caption, (10, 467), cv2.FONT_HERSHEY_SIMPLEX,
                            .65, (70, 220, 250), 2, cv2.LINE_AA)
                panels.append(tile)
        return panels
    finally:
        cap.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--between-contacts", action="store_true", help="连续两次触球之间为周期，前后各留半秒")
    for side in ("left", "right"):
        p.add_argument(f"--{side}-contacts", nargs=2, type=int, metavar=("FIRST", "NEXT"))
        p.add_argument(f"--{side}", required=True, type=Path)
        p.add_argument(f"--{side}-hand", choices=["left", "right"], default="right")
        p.add_argument(f"--{side}-frames", nargs=3, type=int, metavar=("START", "CONTACT", "END"))
        p.add_argument(f"--{side}-roi", nargs=4, type=int, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if args.between_contacts and (args.left_frames or args.right_frames):
        p.error("双触球模式请用 --left-contacts / --right-contacts 指定两个原片帧号")
    if not args.between_contacts and (args.left_contacts or args.right_contacts):
        p.error("指定两次触球帧号时需要 --between-contacts")
    if args.output.exists() or args.output.suffix.lower() != ".mp4":
        p.error("请指定尚未使用的 .mp4 输出路径")
    for path in (args.left, args.right):
        if not path.is_file():
            p.error(f"找不到视频：{path}")
    try:
        left = render(args.left, "Left", args.left_contacts or args.left_frames, args.left_roi, args.left_hand, args.between_contacts)
        right = render(args.right, "Right", args.right_contacts or args.right_frames, args.right_roi, args.right_hand, args.between_contacts)
    except ValueError as exc:
        p.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", "1280x480", "-r", "25", "-i", "pipe:0", "-c:v", "libx264",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.output)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for a, b in zip(left, right):
            proc.stdin.write(np.hstack((a, b)).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("FFmpeg 导出失败")
    print(args.output)


if __name__ == "__main__":
    main()

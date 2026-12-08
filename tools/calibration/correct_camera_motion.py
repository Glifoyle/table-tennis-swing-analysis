"""标定后机位转了一点时，按背景修正外参 / Re-aim a stereo calibration after a camera turned slightly.

三脚架上的相机按录制键时常会转动零点几度，iPhone 没锁对焦时焦距也会变（缩放约 1 %）。
只要相机没有平移，这种变化可以从背景求出来：把标定片和打球片的背景（沿时间取中值，去掉人）
做特征匹配，拟合一个纯转动 R（可选再加焦距缩放 s），再把它套到 stereo.json 上：
    R' = R_R · R · R_Lᵀ，t' = R_R · t，fx、fy 乘 s
新的左相机坐标系 = 打球时的左相机，可以直接交给 triangulate_pose_3d.py。

A camera on a tripod often turns by a few tenths of a degree when recording is
started, and an iPhone without AE/AF lock can change focal length (about 1 %).
If the camera did not translate, this change can be measured from the
background: median backgrounds of the calibration clip and the play clip are
matched and fitted with a pure rotation R (optionally plus a focal scale s),
which is then applied to stereo.json as above. The new left camera frame is the
play-time left camera, so the output goes straight into triangulate_pose_3d.py.

判断 / Verdict: 纯转动能解释背景（残差中位数 < 1 px）才写出文件；残差大说明相机平移了，
只能重新标定。The output is written only if a rotation explains the background
(median residual under 1 px); a large residual means the camera translated.

先用 tools/qa/check_shot.py moved 看机位动了没有，动了再用本脚本。每一对打球片跑一次。
Run tools/qa/check_shot.py moved first; use this script once per play pair.

用法 / Usage:
    python tools/calibration/correct_camera_motion.py O/stereo.json O/stereo_1799_2257.json \\
        --calib L_CALIB.MOV R_CALIB.MOV --play L_PLAY.MOV R_PLAY.MOV
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

BACKGROUND_FRAMES = 25      # 中值背景用的帧数 / frames in the median background
EDGE_S = 0.3                # 避开片头片尾 / skip the first and last seconds
RATIO = 0.7                 # SIFT 比值检验 / Lowe ratio test
INLIER_STEPS_PX = (20, 5, 2, 1.5)   # 逐步收紧的内点阈值 / tightening inlier thresholds
FOCAL_AUTO = 0.005          # 焦距变化超过 0.5 %（画面边缘约 5 px）才修 / apply focal if over 0.5 %
RESIDUAL_OK = 1.0           # 残差中位数（px）/ median residual in pixels
RESIDUAL_WARN = 2.0
MIN_MATCHES = 50            # 背景匹配点下限 / minimum background matches
MIN_INLIERS = 30            # 拟合 3–4 个参数所需的内点下限 / inliers needed for 3–4 parameters


def median_background(path, size):
    """整段均匀取帧、沿时间取中值，缩放到标定分辨率 / Temporal median at the calibration size."""
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json",
                          str(path)], check=True, stdout=subprocess.PIPE).stdout
    duration = float(json.loads(out)["format"]["duration"])
    width, height = size
    frames = []
    for t in np.linspace(EDGE_S, max(duration - EDGE_S, EDGE_S), BACKGROUND_FRAMES):
        raw = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{t:.3f}", "-i", str(path), "-map", "0:v:0",
             "-frames:v", "1", "-vf", f"scale={width}:{height}", "-f", "rawvideo", "-pix_fmt", "gray",
             "pipe:1"], check=True, stdout=subprocess.PIPE).stdout
        if len(raw) == width * height:
            frames.append(np.frombuffer(raw, np.uint8).reshape(height, width))
    if len(frames) < 5:
        raise ValueError(f"Could not read frames from {path}")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def match_backgrounds(reference, current):
    """SIFT 匹配两张背景 / SIFT matches between two backgrounds."""
    sift = cv2.SIFT_create(8000)
    k1, d1 = sift.detectAndCompute(reference, None)
    k2, d2 = sift.detectAndCompute(current, None)
    if d1 is None or d2 is None:
        raise ValueError("No background features found")
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))
    good = [a for a, b in matcher.knnMatch(d1, d2, k=2) if a.distance < RATIO * b.distance]
    if len(good) < MIN_MATCHES:
        raise ValueError(f"Only {len(good)} background matches; the views may be different")
    p = np.float32([k1[m.queryIdx].pt for m in good])
    q = np.float32([k2[m.trainIdx].pt for m in good])
    return p, q


def fit_rotation(p, q, K, D, with_focal):
    """纯转动（可加焦距缩放）拟合，返回 R、s、内点数、残差（px）。
    Fit a pure rotation (optionally a focal scale); return R, s, inliers, residuals in px."""
    pn = cv2.undistortPoints(p[:, None], K, D)[:, 0]
    qn = cv2.undistortPoints(q[:, None], K, D)[:, 0]
    rays = np.c_[pn, np.ones(len(pn))]

    def residual(x, idx):
        X = rays[idx] @ cv2.Rodrigues(x[:3])[0].T
        scale = 1 + x[3] if with_focal else 1.0
        return ((X[:, :2] / X[:, 2:] * scale - qn[idx]) * K[0, 0]).ravel()

    x = np.zeros(4 if with_focal else 3)
    idx = np.arange(len(p))
    for threshold in INLIER_STEPS_PX:
        x = least_squares(residual, x, args=(idx,), loss="soft_l1").x
        error = np.linalg.norm(residual(x, np.arange(len(p))).reshape(-1, 2), axis=1)
        idx = np.flatnonzero(error < threshold)
        if len(idx) < MIN_INLIERS:
            raise ValueError(f"Only {len(idx)} background points fit a rotation")
    error = np.linalg.norm(residual(x, idx).reshape(-1, 2), axis=1)
    return cv2.Rodrigues(x[:3])[0], (1 + x[3] if with_focal else 1.0), len(idx), error


def rotation_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stereo", type=Path, help="stereo.json from calibrate_stereo.py")
    parser.add_argument("output", type=Path, help="new JSON for this play pair (not overwritten)")
    parser.add_argument("--calib", type=Path, nargs=2, required=True, metavar=("LEFT", "RIGHT"),
                        help="the two calibration clips that stereo.json was made from")
    parser.add_argument("--play", type=Path, nargs=2, required=True, metavar=("LEFT", "RIGHT"),
                        help="the two play clips to triangulate")
    parser.add_argument("--focal", choices=("auto", "yes", "no"), default="auto",
                        help=f"also correct focal length; auto = when it changed by over {FOCAL_AUTO:.1%}%")
    parser.add_argument("--save-backgrounds", type=Path, metavar="DIR",
                        help="also save the four median backgrounds as PNG")
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError(f"{args.output} exists; choose a new name")
        cv2.ocl.setUseOpenCL(False)
        stereo = json.loads(args.stereo.read_text())
        fits = {}
        for side, calib, play in (("left", args.calib[0], args.play[0]), ("right", args.calib[1], args.play[1])):
            cam = stereo[side]
            K, D = np.array(cam["camera_matrix"]), np.array(cam["distortion"])
            size = tuple(cam["image_size"])
            print(f"{side}: {calib.name} → {play.name}  (median of {BACKGROUND_FRAMES} frames each)", flush=True)
            backgrounds = median_background(calib, size), median_background(play, size)
            if args.save_backgrounds:
                args.save_backgrounds.mkdir(parents=True, exist_ok=True)
                for clip, image in zip((calib, play), backgrounds):
                    cv2.imwrite(str(args.save_backgrounds / f"{clip.stem}.png"), image)
            p, q = match_backgrounds(*backgrounds)
            R3, _, share3, e3 = fit_rotation(p, q, K, D, with_focal=False)
            R4, s, share4, e4 = fit_rotation(p, q, K, D, with_focal=True)
            fits[side] = dict(clip=play.name, rot=(R3, share3, e3), focal=(R4, s, share4, e4))
            print(f"  rotation only:   {rotation_deg(R3):.3f}°, residual median {np.median(e3):.2f} px "
                  f"(p90 {np.percentile(e3, 90):.2f}), {share3} of {len(p)} matches fit")
            print(f"  rotation+focal:  {rotation_deg(R4):.3f}°, focal ×{s:.4f}, residual median "
                  f"{np.median(e4):.2f} px (p90 {np.percentile(e4, 90):.2f}), {share4} fit")

        changed = max(abs(fits[side]["focal"][1] - 1) for side in fits)
        use_focal = bool(args.focal == "yes" or (args.focal == "auto" and changed > FOCAL_AUTO))
        key = "focal" if use_focal else "rot"
        print(f"\nfocal correction: {'on' if use_focal else 'off'} "
              f"(largest focal change {changed:.2%}, --focal {args.focal})")
        worst = max(float(np.median(fits[side][key][-1])) for side in fits)
        if worst >= RESIDUAL_WARN:
            print(f"[FAIL] residual {worst:.2f} px: a rotation does not explain the change, "
                  "the camera probably translated. Recalibrate; no file written.")
            return 1
        level = "PASS" if worst < RESIDUAL_OK else "WARN"

        rl, rr = fits["left"][key][0], fits["right"][key][0]
        R = np.array(stereo["rotation_left_to_right"])
        t = np.array(stereo["translation_left_to_right"]).reshape(3, 1)
        stereo["rotation_left_to_right"] = (rr @ R @ rl.T).tolist()
        stereo["translation_left_to_right"] = (rr @ t).reshape(np.shape(stereo["translation_left_to_right"])).tolist()
        correction = {"source": str(args.stereo), "focal": use_focal}
        for side, r in (("left", rl), ("right", rr)):
            fit = fits[side][key]
            scale = fit[1] if use_focal else 1.0
            if use_focal:
                K = np.array(stereo[side]["camera_matrix"])
                K[0, 0] *= scale
                K[1, 1] *= scale
                stereo[side]["camera_matrix"] = K.tolist()
            correction[side] = {"calib_clip": (args.calib[0] if side == "left" else args.calib[1]).name,
                                "play_clip": fits[side]["clip"], "rotation_deg": rotation_deg(r),
                                "rotation": r.tolist(), "focal_scale": float(scale),
                                "residual_median_px": float(np.median(fit[-1]))}
        stereo["orientation_correction"] = correction
        text = json.dumps(stereo, indent=2)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as f:
            f.write(text)
        print(f"[{level}] residual {worst:.2f} px (target < {RESIDUAL_OK:g}). Saved {args.output}")
        return 0
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError, cv2.error) as error:
        parser.exit(1, f"Correction failed: {error}\n")


if __name__ == "__main__":
    sys.exit(main())

"""从 raw_keypoints.csv 检测每一拍的 T1–T4 事件，计算阶段时长和挥拍指标。

事件（参考 Zhang 等的相位对齐分析），都由持拍手腕的二维速度决定：
    T1  引拍中手腕最快的时刻（向后速度最大）
    T2  引拍结束：手腕从向后转为向前
    T3  击球附近：向前速度最大
    T4  随挥结束：手腕向前的速度降到 0

"向前"是自动求出的画面方向：所有候选峰值处手腕速度的平均方向。
速度和位移都除以躯干长度（肩中点到髋中点，整段视频的中位数），单位是"躯干长/秒"。
角度是画面平面内的二维角，不等于解剖学关节角。

用法：
    python tools/analysis/swing_phases.py <raw_keypoints.csv> [更多 csv ...] --outdir <目录>
        [--video <与 csv 对应的视频> ...] [--hand right] [--fps 60]

输出：
    strokes.csv        每一拍一行：事件帧、阶段时长、指标、质量标记
    summary.csv        每段视频：有效拍数、各指标的均值 / 标准差 / CV
    comparison.csv     两段以上时：段间均值差 ÷ 段内合并标准差
    events_*.jpg       给了 --video 时：每拍 T1–T4 的画面，用来目视检查事件对不对（只给自己看）
    figures_slide/     幻灯片用的图（PNG + SVG），figures_paper/ 是 A4 摘要用的小图：
        timeline_<段>        手腕速度的时间线，三个阶段用底色标出
        normalized           相位对齐后的平均曲线（手腕速度、二维肘角）
        durations            三个阶段的时长，每个点是一拍
        variability          各指标的 CV 与 20% 线
        stroke_<段>          给了 --video 时：代表的一拍，T1–T4 的画面 + 速度曲线（讲解用）
    图上文字默认日文，--lang zh 改成中文。配色与 presentation_assets 的幻灯片一致。
"""

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from postprocess_keypoints import interpolate_short_gaps, smooth_finite_segments  # noqa: E402
import figures  # noqa: E402

METRICS = [
    ("t_back_s", "T1→T2 引拍后段 (s)"),
    ("t_forward_s", "T2→T3 前挥 (s)"),
    ("t_follow_s", "T3→T4 随挥 (s)"),
    ("t_total_s", "T1→T4 合计 (s)"),
    ("peak_speed", "T3 手腕速度 (躯干长/s)"),
    ("mean_forward_speed", "T2→T3 平均手腕速度 (躯干长/s)"),
    ("path_T2_T4", "T2→T4 手腕路径长 (躯干长)"),
    ("elbow_T2", "T2 肘角 (二维, °)"),
    ("elbow_T3", "T3 肘角 (二维, °)"),
    ("com_shift_T1_T4", "T1→T4 重心沿挥拍方向位移 (躯干长)"),
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", nargs="+", help="raw_keypoints.csv，每个文件一段视频")
    p.add_argument("--outdir", required=True)
    p.add_argument("--video", nargs="*", default=[], help="与 csv 一一对应的视频（就是跑姿势估计用的那个）")
    p.add_argument("--labels", nargs="*", default=[], help="每段的名字，默认取上一级目录名")
    p.add_argument("--hand", choices=["right", "left"], default="right", help="持拍手")
    p.add_argument("--fps", type=float, default=60.0)
    p.add_argument("--max-gap", type=int, default=5, help="只补这么多帧以内的缺口")
    p.add_argument("--smooth-s", type=float, default=0.10,
                   help="Savitzky–Golay 窗口（秒）。窗口太长会压低峰值速度")
    p.add_argument("--compare-smooth-s", type=float, default=0.217,
                   help="另算一遍峰值速度用的窗口，用来报告平滑对峰值的影响（0.217 s = 60 fps 下 13 帧）")
    p.add_argument("--min-peak", type=float, default=2.0, help="T3 向前速度下限（躯干长/s）")
    p.add_argument("--min-prominence", type=float, default=2.0,
                   help="T3 峰值要比两侧低谷高出多少（躯干长/s）；去掉捡球、抛球等小动作")
    p.add_argument("--min-interval-s", type=float, default=0.8, help="两拍之间至少隔多久")
    p.add_argument("--search-s", type=float, default=0.7, help="从 T3 往前找 T2、往后找 T4 的范围")
    p.add_argument("--min-valid", type=float, default=0.9, help="T1–T4 之间手腕原始检出率下限")
    p.add_argument("--timeline-s", type=float, default=12.0, help="时间线图的长度（秒）")
    p.add_argument("--timeline-start", type=float, nargs="*", default=[],
                   help="每段时间线从第几秒开始；默认从第一拍合格拍前 0.8 s")
    p.add_argument("--example-stroke", type=int, nargs="*", default=[],
                   help="每段讲解图用第几拍（strokes.csv 的 stroke 号）；默认选最接近中位数的一拍")
    p.add_argument("--show-face", action="store_true",
                   help="讲解图不给脸打码（默认打码：同意书写了发表时遮住脸）")
    p.add_argument("--face-cover", default="mosaic",
                   help="遮脸方式：mosaic 马赛克（答辩用）/ baby 卡通奶娃 / 透明背景 PNG 贴纸的路径")
    p.add_argument("--face-cover-side", default=None,
                   help="全侧脸时用的贴纸（朝左的 PNG；脸朝右时自动翻转）。不给就用 --face-cover")
    p.add_argument("--face-cover-34", default=None,
                   help="半侧脸时用的贴纸（朝左的 PNG）。不给就用 --face-cover-side")
    p.add_argument("--lang", choices=["ja", "zh"], default="ja", help="图上文字的语言")
    p.add_argument("--preset", nargs="+", choices=["slide", "paper"], default=["slide", "paper"])
    p.add_argument("--formats", nargs="+", default=["png", "svg"], help="png / svg / pdf")
    return p.parse_args()


# ---------------------------------------------------------------- 读数据与平滑


def load(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["frame_idx"]))
    return rows


def column(rows, name):
    out = np.full(len(rows), np.nan)
    for i, r in enumerate(rows):
        try:
            out[i] = float(r[name])
        except (KeyError, TypeError, ValueError):
            pass
    return out


def valid(rows, point):
    key = f"{point}_valid"
    return np.array([r.get(key) in ("1", "True", "true") for r in rows])


def odd_frames(seconds, fps, minimum=5):
    n = max(minimum, int(round(seconds * fps)))
    return n if n % 2 else n + 1


def track(rows, point, max_gap, window):
    """返回 (原始 xy, 平滑 xy, 原始有效标记)。原始 xy 只补短缺口，不平滑。"""
    m = valid(rows, point)
    raw, sm = [], []
    for axis in "xy":
        v = interpolate_short_gaps(column(rows, f"{point}_{axis}"), m, max_gap)
        raw.append(v)
        sm.append(smooth_finite_segments(v, window, 2))
    return np.column_stack(raw), np.column_stack(sm), m


def angle(a, b, c):
    v1, v2 = a - b, c - b
    n = np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1)
    cos = np.sum(v1 * v2, axis=-1) / np.where(n > 1e-9, n, np.nan)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def velocity(xy, fps):
    return np.gradient(xy, axis=0) * fps


# ---------------------------------------------------------------- 事件


def forward_direction(vel, speed, fps, min_interval_s):
    """候选峰值处速度方向的平均（单位向量）。"""
    s = np.nan_to_num(speed)
    pk, _ = find_peaks(s, distance=int(min_interval_s * fps), height=np.nanpercentile(speed, 90))
    if len(pk) == 0:
        return np.array([1.0, 0.0])
    u = vel[pk] / np.linalg.norm(vel[pk], axis=1, keepdims=True)
    # 正手和收拍回来的速度方向相反；取数量多的一侧为"向前"
    ref = u[np.argmax(s[pk])]
    side = np.sign(u @ ref)
    d = (u * side[:, None]).mean(axis=0)
    if (side > 0).sum() < (side < 0).sum():
        d = -d
    return d / np.linalg.norm(d)


def detect(fwd, fps, a):
    """在向前速度 fwd 上找每一拍的 (T1, T2, T3, T4)，找不到的事件为 None。"""
    s = np.nan_to_num(fwd, nan=-np.inf)
    t3s, _ = find_peaks(s, height=a.min_peak, prominence=a.min_prominence,
                        distance=int(a.min_interval_s * fps))
    span = int(a.search_s * fps)
    out = []
    for t3 in t3s:
        t2 = t4 = t1 = None
        for i in range(t3 - 1, max(t3 - span, 0) - 1, -1):
            if not np.isfinite(fwd[i]):
                break
            if fwd[i] <= 0:
                t2 = i + 1 if fwd[i + 1] < -fwd[i] else i  # 取更接近 0 的那一帧
                break
        for i in range(t3 + 1, min(t3 + span, len(fwd) - 1) + 1):
            if not np.isfinite(fwd[i]):
                break
            if fwd[i] <= 0:
                t4 = i if -fwd[i] < fwd[i - 1] else i - 1
                break
        t1_edge = False
        if t2 is not None:
            lo = max(t2 - span, 0)
            seg = fwd[lo:t2 + 1]
            if np.isfinite(seg).any() and np.nanmin(seg) < 0:
                t1 = lo + int(np.nanargmin(seg))
                # 最小值落在搜索范围的起点：真正的引拍最快点在更早处（或引拍前一直在动），T1 不可信
                t1_edge = t1 == lo or not np.isfinite(fwd[max(lo - 1, 0)])
        out.append((t1, t2, int(t3), t4, t1_edge))
    return out


# ---------------------------------------------------------------- 主流程


def analyse(path, label, a):
    rows = load(path)
    fps = a.fps
    win = odd_frames(a.smooth_s, fps)
    win_cmp = odd_frames(a.compare_smooth_s, fps)
    h = a.hand

    _, wrist, wrist_ok = track(rows, f"{h}_wrist", a.max_gap, win)
    _, elbow, _ = track(rows, f"{h}_elbow", a.max_gap, win)
    _, shoulder, _ = track(rows, f"{h}_shoulder", a.max_gap, win)
    _, wrist_cmp, _ = track(rows, f"{h}_wrist", a.max_gap, win_cmp)
    mid = {}
    for p in ("shoulder", "hip"):
        _, r, _ = track(rows, f"right_{p}", a.max_gap, win)
        _, l, _ = track(rows, f"left_{p}", a.max_gap, win)
        mid[p] = (r + l) / 2
    torso = float(np.nanmedian(np.linalg.norm(mid["shoulder"] - mid["hip"], axis=1)))

    com = np.column_stack([column(rows, "center_x"), column(rows, "center_y")])
    com[~valid(rows, "center")] = np.nan

    vel = velocity(wrist, fps) / torso
    speed = np.linalg.norm(vel, axis=1)
    speed_cmp = np.linalg.norm(velocity(wrist_cmp, fps) / torso, axis=1)
    d = forward_direction(vel, speed, fps, a.min_interval_s)
    fwd = vel @ d
    elbow_ang = angle(shoulder, elbow, wrist)

    strokes = []
    for k, (t1, t2, t3, t4, t1_edge) in enumerate(detect(fwd, fps, a), 1):
        rec = {"clip": label, "stroke": k, "T1": t1, "T2": t2, "T3": t3, "T4": t4}
        flags = []
        if None in (t1, t2, t4):
            flags.append("事件缺失")
        else:
            seg_ok = wrist_ok[t1:t4 + 1]
            rec["wrist_valid_ratio"] = round(float(seg_ok.mean()), 3)
            if seg_ok.mean() < a.min_valid:
                flags.append("手腕检出不足")
            if not np.isfinite(wrist[t1:t4 + 1]).all():
                flags.append("区间内有长缺口")
            rec["t_back_s"] = (t2 - t1) / fps
            rec["t_forward_s"] = (t3 - t2) / fps
            rec["t_follow_s"] = (t4 - t3) / fps
            rec["t_total_s"] = (t4 - t1) / fps
            if rec["t_forward_s"] < 2 / fps:
                flags.append("前挥过短")
            if t1_edge:
                flags.append("T1 落在搜索边界")
            if t2 - t1 < 2:
                flags.append("引拍过短")
            rec["peak_speed"] = float(speed[t3])
            lo, hi = max(t3 - 3, 0), t3 + 4
            rec["peak_speed_alt_window"] = float(np.nanmax(speed_cmp[lo:hi]))
            rec["mean_forward_speed"] = float(np.nanmean(speed[t2:t3 + 1]))
            steps = np.linalg.norm(np.diff(wrist[t2:t4 + 1], axis=0), axis=1)
            rec["path_T2_T4"] = float(np.nansum(steps) / torso)
            rec["elbow_T2"] = float(elbow_ang[t2])
            rec["elbow_T3"] = float(elbow_ang[t3])
            dc = (com[t4] - com[t1]) @ d / torso
            rec["com_shift_T1_T4"] = float(dc) if np.isfinite(dc) else np.nan
        rec["quality"] = "ok" if not flags else "、".join(flags)
        strokes.append(rec)

    pts = {"shoulder": shoulder, "elbow": elbow, "wrist": wrist}
    for side in ("right", "left"):
        for part in ("shoulder", "hip"):
            pts[f"{side}_{part}"] = track(rows, f"{side}_{part}", a.max_gap, win)[1]
    info = {"clip": label, "frames": len(rows), "fps": fps, "torso_px": torso, "forward_dir": d,
            "window": win, "window_cmp": win_cmp, "fwd": fwd, "speed": speed,
            "elbow": elbow_ang, "pts": pts, "strokes": strokes}
    return info


def stat(values):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return len(v), np.nan, np.nan, np.nan
    m = v.mean()
    sd = v.std(ddof=1) if len(v) > 1 else np.nan
    cv = 100 * sd / abs(m) if m and np.isfinite(sd) else np.nan
    return len(v), m, sd, cv


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.4f}" if isinstance(r.get(k), float) else r.get(k, "")) for k in fields})


# ---------------------------------------------------------------- 图


def event_sheet(video, info, rows_path, hand, out, tile=220, per_sheet=15):
    """顺序解码一遍视频，取每拍 T1–T4 的画面，按球员上身裁剪后拼图。"""
    import cv2
    rows = load(rows_path)
    pts = {}
    for p in (f"{hand}_shoulder", f"{hand}_elbow", f"{hand}_wrist", "right_hip", "left_hip", "left_shoulder"):
        xy = np.column_stack([column(rows, f"{p}_x"), column(rows, f"{p}_y")])
        xy[~valid(rows, p)] = np.nan
        pts[p] = xy
    strokes = [s for s in info["strokes"] if None not in (s["T1"], s["T2"], s["T4"])]
    need = {}
    for s in strokes:
        for e in ("T1", "T2", "T3", "T4"):
            need.setdefault(s[e], []).append((s["stroke"], e))
    frames = {}
    cap = cv2.VideoCapture(str(video))
    i, last = 0, max(need) if need else -1
    while i <= last:
        ok, img = cap.read()
        if not ok:
            break
        if i in need:
            frames[i] = img
        i += 1
    cap.release()

    def crop(img, f):
        allp = np.array([pts[p][f] for p in pts if np.isfinite(pts[p][f]).all()])
        if len(allp) == 0:
            c = np.array([img.shape[1] / 2, img.shape[0] / 2]); half = img.shape[0] / 3
        else:
            c = allp.mean(0); half = max(np.ptp(allp, 0).max() * 0.9, 120)
        x0, y0 = int(max(c[0] - half, 0)), int(max(c[1] - half, 0))
        x1, y1 = int(min(c[0] + half, img.shape[1])), int(min(c[1] + half, img.shape[0]))
        im = img[y0:y1, x0:x1].copy()
        for p, col in ((f"{hand}_shoulder", (0, 220, 255)), (f"{hand}_elbow", (0, 200, 0)), (f"{hand}_wrist", (0, 0, 255))):
            q = pts[p][f]
            if np.isfinite(q).all():
                cv2.circle(im, (int(q[0] - x0), int(q[1] - y0)), max(3, int(half / 60)), col, -1)
        return cv2.resize(im, (tile, tile))

    outs = []
    for start in range(0, len(strokes), per_sheet):
        chunk = strokes[start:start + per_sheet]
        lines = []
        for s in chunk:
            tiles = []
            for e in ("T1", "T2", "T3", "T4"):
                f = s[e]
                t = crop(frames[f], f) if f in frames else np.zeros((tile, tile, 3), np.uint8)
                cv2.putText(t, f"#{s['stroke']} {e} f{f}", (6, 20), 0, 0.5, (255, 255, 255), 2)
                tiles.append(t)
            bar = np.full((tile, 8, 3), (0, 170, 0) if s["quality"] == "ok" else (0, 0, 220), np.uint8)
            lines.append(np.hstack([bar] + tiles))
        path = out.with_name(f"{out.stem}_{start // per_sheet + 1}.jpg")
        cv2.imwrite(str(path), np.vstack(lines), [cv2.IMWRITE_JPEG_QUALITY, 85])
        outs.append(path)
    return outs


# ---------------------------------------------------------------- main


def main():
    a = parse_args()
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    labels = a.labels or [Path(p).parent.name for p in a.csv]
    if a.video and len(a.video) != len(a.csv):
        sys.exit("--video 的数量要和 csv 一样")

    infos = [analyse(p, lab, a) for p, lab in zip(a.csv, labels)]

    fields = ["clip", "stroke", "T1", "T2", "T3", "T4", "quality", "wrist_valid_ratio"] + \
             [k for k, _ in METRICS[:5]] + ["peak_speed_alt_window"] + [k for k, _ in METRICS[5:]]
    write_csv(outdir / "strokes.csv", [s for i in infos for s in i["strokes"]], fields)

    summary = []
    print(f"平滑窗口 {infos[0]['window']} 帧 ({infos[0]['window'] / a.fps:.3f} s)，"
          f"对照窗口 {infos[0]['window_cmp']} 帧；角度均为画面平面内的二维角\n")
    for info in infos:
        ok = [s for s in info["strokes"] if s["quality"] == "ok"]
        bad = {}
        for s in info["strokes"]:
            if s["quality"] != "ok":
                for q in s["quality"].split("、"):
                    bad[q] = bad.get(q, 0) + 1
        d = info["forward_dir"]
        print(f"[{info['clip']}] {info['frames']} 帧，躯干长 {info['torso_px']:.0f} px，"
              f"向前方向 ({d[0]:+.2f}, {d[1]:+.2f})；候选 {len(info['strokes'])} 拍，合格 {len(ok)} 拍"
              + (f"；不合格原因 {bad}" if bad else ""))
        for key, name in METRICS:
            n, m, sd, cv = stat([s.get(key) for s in ok])
            summary.append({"clip": info["clip"], "metric": key, "name": name, "n": n,
                            "mean": m, "sd": sd, "cv_pct": cv})
            print(f"    {name:<28} n={n:<3} 均值 {m:8.3f}  SD {sd:7.3f}  CV {cv:5.1f}%")
        ratio = [s["peak_speed_alt_window"] / s["peak_speed"] for s in ok if s["peak_speed"] > 0]
        if ratio:
            print(f"    平滑窗口 {info['window_cmp']} 帧时峰值速度为现在的 {np.median(ratio) * 100:.0f}%（中位数）")
        print()
    write_csv(outdir / "summary.csv", summary, ["clip", "metric", "name", "n", "mean", "sd", "cv_pct"])

    if len(infos) >= 2:
        comp = []
        base = infos[0]["clip"]
        for info in infos[1:]:
            for key, name in METRICS:
                s0 = next(r for r in summary if r["clip"] == base and r["metric"] == key)
                s1 = next(r for r in summary if r["clip"] == info["clip"] and r["metric"] == key)
                if min(s0["n"], s1["n"]) < 2:
                    continue
                pooled = math.sqrt(((s0["n"] - 1) * s0["sd"] ** 2 + (s1["n"] - 1) * s1["sd"] ** 2)
                                   / (s0["n"] + s1["n"] - 2))
                comp.append({"a": base, "b": info["clip"], "metric": key, "name": name,
                             "mean_a": s0["mean"], "mean_b": s1["mean"], "diff": s1["mean"] - s0["mean"],
                             "pooled_sd": pooled, "diff_over_sd": (s1["mean"] - s0["mean"]) / pooled if pooled else np.nan})
        write_csv(outdir / "comparison.csv", comp,
                  ["a", "b", "metric", "name", "mean_a", "mean_b", "diff", "pooled_sd", "diff_over_sd"])
        print("段间比较（差 ÷ 段内合并 SD；|值| < 0.5 可以看作在段内波动之内）")
        for c in comp:
            print(f"    {c['name']:<28} {c['mean_a']:8.3f} → {c['mean_b']:8.3f}   差/SD {c['diff_over_sd']:+.2f}")

    anchors = figures.phase_template(infos)
    if anchors:
        print(f"\n归一化模板：T2 在 {anchors[1]:.0f}%，T3 在 {anchors[2]:.0f}%")
    for info, path, video in zip(infos, a.csv, a.video):
        sheets = event_sheet(video, info, path, a.hand, outdir / f"events_{info['clip']}")
        print(f"事件画面：{', '.join(str(s) for s in sheets)}")

    examples = {}
    for k, info in enumerate(infos):
        want = a.example_stroke[k] if k < len(a.example_stroke) else None
        examples[info["clip"]] = next((s for s in info["strokes"] if s["stroke"] == want and s["quality"] == "ok"),
                                      None) if want else figures.typical_stroke(info)
    for preset in a.preset:
        st = figures.Style(preset, a.lang, tuple(a.formats))
        fd = outdir / f"figures_{preset}"
        made = []
        for k, info in enumerate(infos):
            start = a.timeline_start[k] if k < len(a.timeline_start) else None
            made += figures.timeline(st, info, fd / f"timeline_{info['clip']}", start, a.timeline_s)
        made += figures.normalized(st, infos, fd / "normalized", anchors)
        made += figures.durations(st, infos, fd / "durations")
        made += figures.variability(st, summary, [k for k, _ in METRICS], fd / "variability")
        for info, video in zip(infos, a.video):
            made += figures.stroke_explainer(st, info, video, fd / f"stroke_{info['clip']}",
                                             examples[info["clip"]], show_face=a.show_face,
                                             face_cover=a.face_cover, face_cover_side=a.face_cover_side,
                                             face_cover_34=a.face_cover_34)
        print(f"图（{preset}）：{len(made)} 个文件 → {fd}")
    for clip, s in examples.items():
        if s:
            print(f"讲解图 {clip} 用的是第 {s['stroke']} 拍（T3 = 第 {s['T3']} 帧）")
    print(f"\n输出目录：{outdir}")


if __name__ == "__main__":
    main()

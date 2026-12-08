"""人工标注肩、肘、腕，和姿势估计的二维肘角对比。

三步：
    1. extract  从视频里取要标的帧，存成不带模型点的原图，并生成空的标注表
    2. click    逐张点击 肩 → 肘 → 腕（持拍侧），结果写回标注表
    3. compare  在同一帧上比较人工和模型：肘角差、各点像素误差，画 Bland–Altman 图
                （图的样式与 swing_phases.py 相同，见 figures.py；默认日文，--lang zh 换中文）

用法：
    # 取帧：用 swing_phases.py 的 strokes.csv 里合格拍的 T2、T3（每段默认最多 10 拍）
    python tools/analysis/annotate_elbow.py extract --video <视频> --strokes <strokes.csv> --clip IMG_2160 \\
        --outdir <目录>
    # 或者直接给帧号（静态姿势核对时用稳定段的中间帧）
    python tools/analysis/annotate_elbow.py extract --video <视频> --frames 1200 1350 1500 --outdir <目录>

    python tools/analysis/annotate_elbow.py click --outdir <目录>
        左键依次点 肩、肘、腕；r 重点这一张；o 标为遮挡（看不清就不要猜）；n 下一张；q 保存退出

    python tools/analysis/annotate_elbow.py compare --outdir <目录> --keypoints <raw_keypoints.csv>

标注时请不要看模型的结果，先点再比较。角度都是画面平面内的二维角。
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

FIELDS = ["frame", "label", "image", "status",
          "shoulder_x", "shoulder_y", "elbow_x", "elbow_y", "wrist_x", "wrist_y"]
PARTS = ["shoulder", "elbow", "wrist"]


def read_table(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_table(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def angle(s, e, w):
    v1, v2 = np.asarray(s, float) - e, np.asarray(w, float) - e
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if not np.isfinite(n) or n < 1e-9:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(v1 @ v2 / n, -1, 1))))


# ---------------------------------------------------------------- extract


def cmd_extract(a):
    import cv2
    out = Path(a.outdir)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    want = {}
    if a.frames:
        for f in a.frames:
            want[f] = "manual"
    if a.strokes:
        rows = [r for r in read_table(a.strokes)
                if r["quality"] == "ok" and (not a.clip or r["clip"] == a.clip)]
        for r in rows[:a.max_strokes]:
            for e in a.events:
                want[int(r[e])] = f"#{r['stroke']} {e}"
    if not want:
        sys.exit("没有要取的帧：给 --frames 或 --strokes")

    table_path = out / "annotations.csv"
    old = {int(r["frame"]): r for r in read_table(table_path)} if table_path.exists() else {}
    cap = cv2.VideoCapture(str(a.video))
    i, last, saved = 0, max(want), 0
    while i <= last:
        ok, img = cap.read()
        if not ok:
            break
        if i in want:
            cv2.imwrite(str(out / "frames" / f"f{i:06d}.png"), img)
            saved += 1
        i += 1
    cap.release()
    rows = []
    for f in sorted(want):
        r = old.get(f, {"frame": f, "status": "todo"})
        r.update(frame=f, label=want[f], image=f"frames/f{f:06d}.png")
        rows.append(r)
    write_table(table_path, rows)
    print(f"取出 {saved} 帧 → {out / 'frames'}；标注表 {table_path}（已有标注保留）")


# ---------------------------------------------------------------- click


def cmd_click(a):
    import cv2
    out = Path(a.outdir)
    table_path = out / "annotations.csv"
    rows = read_table(table_path)
    todo = [r for r in rows if r["status"] == "todo"] if not a.all else rows
    if not todo:
        print("没有待标注的帧（加 --all 可以重标）")
        return
    win = "annotate: shoulder -> elbow -> wrist   [r]redo [o]occluded [n]next [q]quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    clicks = []

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 3:
            clicks.append((x / scale, y / scale))

    cv2.setMouseCallback(win, on_mouse)
    colors = [(0, 220, 255), (0, 200, 0), (0, 0, 255)]
    for k, r in enumerate(todo):
        img = cv2.imread(str(out / r["image"]))
        scale = min(1.0, a.max_width / img.shape[1])
        base = cv2.resize(img, None, fx=scale, fy=scale)
        clicks.clear()
        while True:
            view = base.copy()
            for j, (x, y) in enumerate(clicks):
                cv2.circle(view, (int(x * scale), int(y * scale)), 5, colors[j], -1)
            if len(clicks) >= 2:
                for p, q in zip(clicks, clicks[1:]):
                    cv2.line(view, (int(p[0] * scale), int(p[1] * scale)), (int(q[0] * scale), int(q[1] * scale)), (255, 255, 255), 1)
            nxt = PARTS[len(clicks)] if len(clicks) < 3 else "done: [n]"
            cv2.putText(view, f"{k + 1}/{len(todo)}  f{r['frame']} {r['label']}  next: {nxt}",
                        (12, 30), 0, 0.8, (255, 255, 255), 2)
            cv2.imshow(win, view)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("r"):
                clicks.clear()
            elif key == ord("o"):
                r["status"] = "occluded"
                break
            elif key == ord("n") and len(clicks) == 3:
                for name, (x, y) in zip(PARTS, clicks):
                    r[f"{name}_x"], r[f"{name}_y"] = f"{x:.1f}", f"{y:.1f}"
                r["status"] = "done"
                break
            elif key == ord("q"):
                write_table(table_path, rows)
                cv2.destroyAllWindows()
                print(f"已保存 → {table_path}")
                return
        write_table(table_path, rows)
    cv2.destroyAllWindows()
    print(f"全部标完 → {table_path}")


# ---------------------------------------------------------------- compare


def model_points(path, hand):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = {int(r["frame_idx"]): r for r in csv.DictReader(f)}

    def get(frame, point):
        r = rows.get(frame)
        if r is None or r.get(f"{point}_valid") not in ("1", "True", "true"):
            return np.array([np.nan, np.nan])
        return np.array([float(r[f"{point}_x"]), float(r[f"{point}_y"])])

    def torso():
        vals = []
        for f in rows:
            sh = (get(f, "right_shoulder") + get(f, "left_shoulder")) / 2
            hp = (get(f, "right_hip") + get(f, "left_hip")) / 2
            vals.append(np.linalg.norm(sh - hp))
        return float(np.nanmedian(vals))

    return get, torso()


def cmd_compare(a):
    out = Path(a.outdir)
    rows = read_table(out / "annotations.csv")
    get, torso = model_points(a.keypoints, a.hand)
    res = []
    for r in rows:
        f = int(r["frame"])
        rec = {"frame": f, "label": r["label"], "status": r["status"]}
        if r["status"] != "done":
            res.append(rec)
            continue
        man = {p: np.array([float(r[f"{p}_x"]), float(r[f"{p}_y"])]) for p in PARTS}
        mod = {p: get(f, f"{a.hand}_{p}") for p in PARTS}
        rec["angle_manual"] = angle(man["shoulder"], man["elbow"], man["wrist"])
        rec["angle_model"] = angle(mod["shoulder"], mod["elbow"], mod["wrist"])
        rec["diff"] = rec["angle_model"] - rec["angle_manual"]
        for p in PARTS:
            rec[f"err_{p}_px"] = float(np.linalg.norm(mod[p] - man[p]))
        rec["status"] = "done" if np.isfinite(rec["diff"]) else "model_missing"
        res.append(rec)

    fields = ["frame", "label", "status", "angle_manual", "angle_model", "diff",
              "err_shoulder_px", "err_elbow_px", "err_wrist_px"]
    with open(out / "comparison.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in res:
            w.writerow({k: (f"{v:.2f}" if isinstance(v, float) else v) for k, v in r.items()})

    done = [r for r in res if r["status"] == "done"]
    counts = {s: sum(r["status"] == s for r in res) for s in ("done", "occluded", "model_missing", "todo")}
    print(f"共 {len(res)} 帧：可比较 {counts['done']}，人工判为遮挡 {counts['occluded']}，"
          f"模型缺测 {counts['model_missing']}，未标 {counts['todo']}")
    if not done:
        return
    groups = {"全部": done}
    for r in done:
        key = r["label"].split()[-1]
        groups.setdefault(key, []).append(r)
    print(f"躯干长 {torso:.0f} px；肘角差 = 模型 − 人工（二维，°）")
    for name, g in groups.items():
        d = np.array([r["diff"] for r in g])
        sd = d.std(ddof=1) if len(d) > 1 else np.nan
        err = {p: np.median([r[f"err_{p}_px"] for r in g]) for p in PARTS}
        print(f"  {name:<6} n={len(d):<3} 平均差 {d.mean():+6.1f}  SD {sd:5.1f}  |差|中位数 {np.median(np.abs(d)):5.1f}"
              f"  95%一致界 [{d.mean() - 1.96 * sd:+.1f}, {d.mean() + 1.96 * sd:+.1f}]"
              f"  点误差中位数 肩/肘/腕 {err['shoulder']:.0f}/{err['elbow']:.0f}/{err['wrist']:.0f} px"
              f"（{err['wrist'] / torso:.2f} 躯干长）")

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import figures
    for preset in a.preset:
        st = figures.Style(preset, a.lang, tuple(a.formats))
        figures.bland_altman(st, [r["angle_manual"] for r in done], [r["angle_model"] for r in done],
                             out / f"bland_altman_{preset}", [r["label"].split()[-1] for r in done])
    print(f"→ {out / 'comparison.csv'}、{out}/bland_altman_*.png / .svg")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--video", required=True)
    e.add_argument("--outdir", required=True)
    e.add_argument("--frames", type=int, nargs="*", default=[])
    e.add_argument("--strokes")
    e.add_argument("--clip", help="strokes.csv 里只取这一段")
    e.add_argument("--events", nargs="+", default=["T2", "T3"])
    e.add_argument("--max-strokes", type=int, default=10)
    c = sub.add_parser("click")
    c.add_argument("--outdir", required=True)
    c.add_argument("--all", action="store_true", help="已标的也重标")
    c.add_argument("--max-width", type=int, default=1600)
    m = sub.add_parser("compare")
    m.add_argument("--outdir", required=True)
    m.add_argument("--keypoints", required=True)
    m.add_argument("--hand", choices=["right", "left"], default="right")
    m.add_argument("--lang", choices=["ja", "zh"], default="ja", help="图上文字的语言")
    m.add_argument("--preset", nargs="+", choices=["slide", "paper"], default=["slide", "paper"])
    m.add_argument("--formats", nargs="+", default=["png", "svg"])
    a = p.parse_args()
    {"extract": cmd_extract, "click": cmd_click, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()

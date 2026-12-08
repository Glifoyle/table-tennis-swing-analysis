"""組会発表用の図を生成する（実データのみ使用）。"""

import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle, Polygon
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent

NAVY = "#123B57"
BLUE = "#2E6F8E"
LIGHT = "#CFE0E8"
ORANGE = "#E8702A"
GRAY = "#7A8B99"
TEXT = "#1B2733"

plt.rcParams.update({
    "font.family": "BIZ UDPGothic",
    "axes.unicode_minus": False,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "axes.edgecolor": "#B9C7D1",
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def detection_rates():
    data = {
        "iPad（後方）": [100.0, 95.3, 70.7, 35.6],
        "iPhone（側面）": [100.0, 97.4, 92.9, 100.0],
    }
    labels = ["右肩", "右肘", "右手首", "右足首"]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.4, 4.5), dpi=220)
    h = 0.34
    colors = [BLUE, ORANGE]
    for i, (name, vals) in enumerate(data.items()):
        bars = ax.barh(y + (i - 0.5) * h, vals, height=h, color=colors[i],
                       label=name, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(v + 1.5, b.get_y() + b.get_height() / 2, f"{v:.1f}%",
                    va="center", ha="left", fontsize=11.5, color=colors[i],
                    fontweight="bold")
    ax.set_yticks(y, labels, fontsize=13)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.grid(axis="x", color="#E3EAEF", linewidth=1, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("検出率（信頼度 0.5 以上のフレーム）", fontsize=11)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=2, frameon=False, fontsize=11.5)
    fig.text(0.012, 0.015, "n = 779（iPad）/ 780（iPhone） frames, 60 fps",
             fontsize=9, color=GRAY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "detection_rates.png", bbox_inches="tight")
    plt.close(fig)


def read_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def series(rows, key, conf_key):
    xs, ys = [], []
    for r in rows:
        try:
            x = float(r[key])
            c = float(r[conf_key])
        except (ValueError, KeyError):
            continue
        xs.append(x)
        ys.append(x if False else 0)  # placeholder to keep structure simple
    vals = np.array([float(r[key]) if r[key] not in ("", "nan") else np.nan for r in rows])
    valid = np.array([float(r[conf_key] or 0) >= 0.5 for r in rows])
    vals[~valid] = np.nan
    return vals, valid


def interpolate_gaps(vals, max_gap=5):
    v = vals.copy()
    n = len(v)
    i = 0
    while i < n:
        if np.isfinite(v[i]):
            i += 1
            continue
        s = i
        while i < n and not np.isfinite(v[i]):
            i += 1
        e = i
        if e - s <= max_gap and s > 0 and e < n and np.isfinite(v[s - 1]) and np.isfinite(v[e]):
            v[s:e] = np.linspace(v[s - 1], v[e], e - s + 2)[1:-1]
    return v


def smooth(v, window=13, order=2):
    out = v.copy()
    n = len(v)
    i = 0
    while i < n:
        if not np.isfinite(v[i]):
            i += 1
            continue
        s = i
        while i < n and np.isfinite(v[i]):
            i += 1
        seg = v[s:i]
        w = min(window, len(seg))
        if w % 2 == 0:
            w -= 1
        if w > order:
            out[s:i] = savgol_filter(seg, w, order)
    return out


def wrist_timeseries():
    rows = read_rows(ROOT / "analysis_outputs/dual_view_1751_2092.ssFgje/IMG_2092_2d.csv")
    t = np.array([float(r["source_time_s"]) for r in rows])
    t = t - t[0]
    keep = (t >= 5.0) & (t <= 9.2)
    rows = [r for r, k in zip(rows, keep) if k]
    t = t[keep] - 5.0
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 5.2), dpi=220, sharex=True)
    for ax, axis in zip(axes, ("x", "y")):
        raw, _ = series(rows, f"right_wrist_{axis}", "right_wrist_confidence")
        filt = smooth(interpolate_gaps(raw))
        ax.scatter(t, raw, s=7, color="#9AAAB8", linewidths=0, alpha=0.85, zorder=2, label="raw")
        ax.plot(t, filt, color=BLUE, linewidth=2.0, zorder=3, label="filtered")
        ax.set_ylabel(f"右手首 {axis.upper()} [px]", fontsize=11)
        ax.grid(color="#E8EEF2", linewidth=0.9)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(frameon=False, fontsize=10, loc="upper right", ncol=2)
    axes[1].set_xlabel("時間 [s]（IMG_2092, 60 fps・5.0–9.2 s を表示）", fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "wrist_timeseries.png", bbox_inches="tight")
    plt.close(fig)


POINTS = {
    "rear": {"right_shoulder": (1183.5, 168.2, 0.99), "right_elbow": (1236.1, 217.8, 0.76),
             "right_wrist": (1128.8, 204.3, 0.26), "right_ankle": (1232.8, 1061.0, 0.46)},
    "side": {"right_shoulder": (1004.0, 227.9, 0.99), "right_elbow": (889.6, 238.5, 0.97),
             "right_wrist": (785.8, 214.8, 0.98), "right_ankle": (1058.0, 801.0, 0.93)},
}


def occlusion_pair():
    rear = cv2.cvtColor(cv2.imread("/tmp/render/rear_missing.png"), cv2.COLOR_BGR2RGB)
    side = cv2.cvtColor(cv2.imread("/tmp/render/side_ok.png"), cv2.COLOR_BGR2RGB)
    rc = rear[0:1080, 760:1600]
    sc = side[30:950, 560:1400]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0), dpi=220)
    for ax, img, key, title, sub in (
        (axes[0], rc, "rear", "後方 iPad", "右手首を検出できない"),
        (axes[1], sc, "side", "側面 iPhone", "右手首まで安定して検出"),
    ):
        ax.imshow(img)
        ax.set_axis_off()
        pts = POINTS[key]
        ox, oy = (760, 0) if key == "rear" else (560, 30)
        p = {k: (v[0] - ox, v[1] - oy, v[2]) for k, v in pts.items()}
        col = ORANGE if key == "side" else "#C0392B"
        for a, b in (("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist")):
            if p[a][2] >= 0.5 and p[b][2] >= 0.5:
                ax.plot([p[a][0], p[b][0]], [p[a][1], p[b][1]], color=col, lw=3, zorder=4)
        for name, (x, y, c) in p.items():
            if name == "right_ankle":
                continue
            if c >= 0.5:
                ax.scatter([x], [y], s=90, facecolor="white", edgecolor=col, linewidth=2.5, zorder=5)
            else:
                ax.scatter([x], [y], s=90, facecolor="none", edgecolor="#C0392B",
                           linewidth=2, linestyle="--", zorder=5)
        ax.text(0, 1.10, title, transform=ax.transAxes, fontsize=13, fontweight="bold",
                color=NAVY, va="bottom")
        ax.text(0, 1.03, sub, transform=ax.transAxes, fontsize=10.5, color=GRAY, va="bottom")
    axes[0].text(0.02, -0.045, "○ 右手首: 未検出（conf 0.26）", transform=axes[0].transAxes,
                 fontsize=11, fontweight="bold", color="#C0392B", va="top")
    axes[1].text(0.02, -0.045, "○ 右手首: 検出（conf 0.98）", transform=axes[1].transAxes,
                 fontsize=11, fontweight="bold", color=ORANGE, va="top")
    fig.tight_layout()
    fig.savefig(OUT / "occlusion_pair.png", bbox_inches="tight")
    plt.close(fig)


def calibration_zoom():
    ipad = cv2.cvtColor(cv2.imread("/tmp/render/cal_ipad.png"), cv2.COLOR_BGR2RGB)
    iphone = cv2.cvtColor(cv2.imread("/tmp/render/cal_iphone_best.png"), cv2.COLOR_BGR2RGB)
    ipad_crop = ipad[250:410, 1210:1410]
    iphone_crop = iphone[300:420, 410:530]
    ipad_crop = cv2.resize(ipad_crop, (600, 480), interpolation=cv2.INTER_CUBIC)
    iphone_crop = cv2.resize(iphone_crop, (600, 480), interpolation=cv2.INTER_CUBIC)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.8), dpi=220)
    for ax, img, title, count, scale, ox, oy in (
        (axes[0], ipad_crop, "iPad", 20, 3.0, 1210, 250),
        (axes[1], iphone_crop, "iPhone", 5, 5.0, 410, 300),
    ):
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(f"{title}：{count} 点", fontsize=14, fontweight="bold",
                     loc="left", color=NAVY if count > 10 else "#C0392B")
    # 描画済みの角点を重ねる
    for ax, jp, t, crop_box, scale, key in (
        (axes[0], "/tmp/board_1749.json", 22.93, (1210, 250, 200, 160), 3.0, "ipad"),
        (axes[1], "/tmp/board_2090.json", 34.8, (410, 300, 120, 120), 5.0, "iphone"),
    ):
        d = json.load(open(jp))["frames"]
        r = min(d, key=lambda r: abs(r["time"] - t))
        x0, y0, w, h = crop_box
        for x, y in r["corners"].values():
            ax.scatter([(x - x0) * scale], [(y - y0) * scale], s=58,
                       facecolor="none", edgecolor="#E8702A", linewidth=2.0, zorder=5)
    fig.text(0.012, 0.015, "同一の 5×7 ChArUco ボード（30 mm 格子）。拡大率は表示用に調整。",
             fontsize=9, color=GRAY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "calibration_zoom.png", bbox_inches="tight")
    plt.close(fig)


def topview():
    fig, ax = plt.subplots(figsize=(9.2, 5.6), dpi=220)
    ax.set_xlim(-4.0, 3.4)
    ax.set_ylim(-1.3, 2.7)
    ax.set_aspect("equal")
    ax.set_axis_off()

    # table: 2.74 m x 1.525 m
    ax.add_patch(Rectangle((0, -0.7625), 2.74, 1.525, facecolor="#DCE9F2",
                           edgecolor=NAVY, linewidth=1.8, zorder=2))
    ax.plot([1.37, 1.37], [-0.7625, 0.7625], color=NAVY, linewidth=1.0, zorder=3)
    ax.plot([0, 2.74], [0, 0], color="white", linewidth=3, zorder=3, alpha=0.8)
    ax.text(2.05, -0.3, "卓球台", ha="center", va="center", fontsize=11, color=NAVY, zorder=4)

    # player
    ax.scatter([-0.85], [0], s=300, color=NAVY, zorder=6)
    ax.text(-0.85, -0.38, "被験者", ha="center", fontsize=11.5, color=NAVY,
            fontweight="bold", zorder=7)

    def cam(x, y, label, sub, lx, ly, ha="left"):
        ax.add_patch(Rectangle((x - 0.14, y - 0.09), 0.28, 0.18, facecolor=ORANGE,
                               edgecolor="white", linewidth=1.0, zorder=8))
        ax.plot([x, x + 0.10], [y, y], color="white", linewidth=1.6, zorder=9)
        ax.text(lx, ly, label, fontsize=12, color=ORANGE, fontweight="bold",
                ha=ha, va="center", zorder=9)
        ax.text(lx, ly - 0.24, sub, fontsize=9, color=GRAY, ha=ha, va="center", zorder=9)
        ax.add_patch(Polygon([[x, y], [-0.35, 0.55], [-0.35, -0.55]], closed=True,
                             facecolor=ORANGE, alpha=0.08, edgecolor="none", zorder=1))
        ax.plot([x, -0.85], [y, 0], color=ORANGE, linestyle=(0, (4, 4)),
                linewidth=1.3, zorder=4)

    cam(-3.2, 0.0, "iPad", "後方・1080p 60fps", -3.2, 0.55, ha="center")
    cam(-1.0, 2.0, "iPhone", "側面・1080p 60fps", -1.0, 2.42, ha="center")

    # baseline
    ax.annotate("", xy=(-3.2, 0), xytext=(-1.0, 2.0),
                arrowprops=dict(arrowstyle="<->", color=GRAY, lw=1.3, shrinkA=8, shrinkB=8))
    ax.text(-2.38, 1.42, "基線長\n約 3 m", ha="center", va="center", fontsize=10,
            color=GRAY, rotation=-48, linespacing=1.3,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.6, alpha=0.9))

    fig.tight_layout()
    fig.savefig(OUT / "setup_topview.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def trim(path, pad=12):
    from PIL import Image, ImageChops
    im = Image.open(path).convert("RGB")
    bg = Image.new("RGB", im.size, (255, 255, 255))
    diff = ImageChops.difference(im, bg)
    box = diff.getbbox()
    if box:
        box = (max(0, box[0] - pad), max(0, box[1] - pad),
               min(im.width, box[2] + pad), min(im.height, box[3] + pad))
        im.crop(box).save(path)


if __name__ == "__main__":
    detection_rates()
    wrist_timeseries()
    occlusion_pair()
    calibration_zoom()
    topview()
    trim(OUT / "setup_topview.png")
    print("figures written to", OUT)

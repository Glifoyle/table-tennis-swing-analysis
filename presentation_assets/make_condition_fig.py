"""条件の違いで検出率がどう変わるかを、右手首の時系列で並べる。

上段：pingpong_V_S01（4.0 s・241 フレーム、右手首 96.3 %）
下段：IMG_2092 の 8–12 s（本実験、右手首 39.1 %）
薄赤の帯は「その点が検出できなかった区間」。

出力：presentation_assets/condition_compare.png
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "presentation_assets" / "condition_compare.png"

TEAL = "#0B5B56"
RUST = "#B4472E"
GRAY = "#6D7B7A"
INK = "#1B1B1B"
RAW = "#B9C9C6"
GAP = "#F7DFD8"

plt.rcParams.update({
    "font.family": "BIZ UDPGothic",
    "axes.unicode_minus": False,
    "text.color": INK,
    "axes.labelcolor": GRAY,
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "figure.facecolor": "white",
})


def load(path, cols, start=None, end=None):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    rows.sort(key=lambda r: int(r["frame_idx"]))
    if start is not None:
        rows = rows[start:end]
    out = {}
    for key in cols:
        out[key] = np.array([
            float(r[key]) if r.get("right_wrist_valid") == "1" and r.get(key) not in ("", "nan") else np.nan
            for r in rows
        ])
    return out


def smooth(v, win=13, poly=2, max_gap=5):
    idx = np.arange(len(v))
    ok = np.isfinite(v)
    if not ok.any():
        return v.copy(), []
    filled = np.interp(idx, idx[ok], v[ok])
    gaps = []
    i = 0
    while i < len(v):
        if np.isfinite(v[i]):
            i += 1
            continue
        s = i
        while i < len(v) and not np.isfinite(v[i]):
            i += 1
        if i - s > max_gap:
            filled[s:i] = np.nan
            gaps.append((s, i))
    out = filled.copy()
    i = 0
    while i < len(out):
        if not np.isfinite(out[i]):
            i += 1
            continue
        s = i
        while i < len(out) and np.isfinite(out[i]):
            i += 1
        if i - s >= win:
            out[s:i] = savgol_filter(out[s:i], win, poly)
    return out, gaps


def draw(ax, vals, t0, title=None, ylabel=None):
    t = t0 + np.arange(len(vals)) / 60.0
    sm, gaps = smooth(vals)
    for s, e in gaps:
        ax.axvspan(t0 + s / 60.0, t0 + e / 60.0, color=GAP, lw=0, zorder=0)
    ax.scatter(t, vals, s=3.0, color=RAW, linewidths=0, zorder=2)
    ax.plot(t, sm, color=TEAL, lw=1.5, zorder=3)
    ax.set_xlim(t0, t0 + 4.0)
    if title:
        ax.set_title(title, fontsize=8.2, color=INK, loc="left", pad=3)
    ax.tick_params(labelsize=6.8, length=2, pad=1)
    ax.grid(color="#E8EEF2", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=7, labelpad=1)


def main():
    good = load(ROOT / "analysis_outputs/pingpong_s01/raw_keypoints.csv",
                ["right_wrist_x", "right_wrist_y"])
    hard = load(ROOT / "analysis_outputs/raw_keypoints.csv",
                ["right_wrist_x", "right_wrist_y"], 480, 720)
    t_hard = 8.0

    fig = plt.figure(figsize=(5.5, 3.0), dpi=220)
    gs = fig.add_gridspec(2, 2, left=0.075, right=0.972, top=0.845, bottom=0.135,
                          hspace=0.78, wspace=0.19)
    ax = [[fig.add_subplot(gs[r, c]) for c in range(2)] for r in range(2)]

    draw(ax[0][0], good["right_wrist_x"], 0.0, "右手首 X")
    draw(ax[0][1], good["right_wrist_y"], 0.0, "右手首 Y")
    draw(ax[1][0], hard["right_wrist_x"], t_hard)
    draw(ax[1][1], hard["right_wrist_y"], t_hard)
    for c in range(2):
        ax[0][c].tick_params(labelbottom=False)
        ax[1][c].set_xlabel("時間 [s]", fontsize=7, labelpad=1)

    fig.text(0.075, 0.905, "条件の良い素材（pingpong_V_S01・4 秒・右手首 96.3 %）",
             fontsize=7.8, color=TEAL, va="bottom")
    fig.text(0.075, 0.472, "本実験（IMG_2092・8–12 秒を抜粋）",
             fontsize=7.8, color=RUST, va="bottom")

    fig.savefig(OUT, facecolor="white")
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()

"""swing_phases.py / annotate_elbow.py 共用的作图。

配色和字体与 presentation_assets/make_figures.py（进度汇报幻灯片）一致。
图上的文字默认日文（汇报、招募说明、答辩用），--lang zh 时换成中文。

两种尺寸：
    slide  放进 16:9 幻灯片（LAYOUT_WIDE 13.33 × 7.5 in），字大、线粗
    paper  A4 摘要 / 论文，全宽 17 cm、半宽 8.5 cm，8 pt 字

每张图同时存 PNG 和 SVG（SVG 可以直接拖进 PowerPoint / Keynote，放大不糊）。
"""

from pathlib import Path

import numpy as np

NAVY = "#123B57"
BLUE = "#2E6F8E"
LIGHT = "#CFE0E8"
ORANGE = "#E8702A"
GRAY = "#7A8B99"
TEXT = "#1B2733"
GRID = "#E3EAEF"

#: 多名受试者时依次使用；前两个和幻灯片里"iPad / iPhone"的配色相同
CLIP_COLORS = [BLUE, ORANGE, "#3B8B5A", "#7B5EA7", "#C0392B", "#B8860B", "#4A6670", "#D35E9B"]
#: 三个阶段的底色：引拍、前挥、随挥。用无彩色的深浅区分，颜色只留给数据（受试者）；
#: 前挥是关键阶段，底色最深
PHASE_FILL = ["#EDF1F4", "#D9E1E8", "#F5F7F9"]

FONTS = {"ja": ["BIZ UDPGothic", "Hiragino Sans", "YuGothic", "Noto Sans JP"],
         "zh": ["Hiragino Sans GB", "PingFang SC", "Heiti SC", "Noto Sans SC"]}

PRESETS = {
    #            字号  刻度  线宽  dpi   全宽(in)  半宽(in)
    "slide": dict(font=15, tick=13, small=11.5, lw=2.2, dpi=220, full=12.0, half=6.2, h=4.6),
    "paper": dict(font=8, tick=7, small=6.5, lw=1.1, dpi=300, full=6.7, half=3.35, h=2.4),
}

TEXTS = {
    "ja": {
        "time": "時間 [s]",
        "fwd_speed": "スイング方向の手首の速さ [体幹長/s]",
        "fwd_short": "手首の速さ [体幹長/s]",
        "speed": "手首の速さ [体幹長/s]",
        "elbow": "肘の角度（画像上） [°]",
        "norm_time": "スイング時間（T1〜T4 で正規化） [%]",
        "rel_time": "T3 からの時間 [s]",
        "phases": ["バックスイング", "フォワードスイング", "フォロースルー"],
        "events": {"T1": "T1 引き最速", "T2": "T2 切り返し", "T3": "T3 インパクト付近", "T4": "T4 フォロー終了"},
        "excluded": "除外した球",
        "n": "{n} 球",
        "duration": "時間 [s]",
        "cv": "ばらつき（変動係数 CV） [%]",
        "cv_ref": "CV 20%",
        "cv_low": "ばらつき小（CV < 20%）",
        "cv_skip": "※ 平均がほぼ 0 のため CV を出さない項目：{names}",
        "sd_band": "線：平均　帯：±1 標準偏差",
        "manual": "手作業で付けた点から [°]",
        "model": "姿勢推定から [°]",
        "ba_mean": "両者の平均 [°]",
        "ba_diff": "差（姿勢推定 − 手作業） [°]",
        "ba_bias": "平均差 {v:+.1f}°",
        "ba_loa": "95% 一致限界",
        "ba_scatter": "肘の角度（画像上）",
        "metrics": {
            "t_back_s": "バックスイング時間",
            "t_forward_s": "フォワードスイング時間",
            "t_follow_s": "フォロースルー時間",
            "t_total_s": "スイング全体の時間",
            "peak_speed": "手首の最大速度",
            "mean_forward_speed": "手首の平均速度（フォワード）",
            "path_T2_T4": "手首の移動距離（T2〜T4）",
            "elbow_T2": "肘の角度（T2 切り返し）",
            "elbow_T3": "肘の角度（T3 インパクト付近）",
            "com_shift_T1_T4": "重心の移動量",
        },
    },
    "zh": {
        "time": "时间 [s]",
        "fwd_speed": "沿挥拍方向的手腕速度 [躯干长/s]",
        "fwd_short": "手腕速度 [躯干长/s]",
        "speed": "手腕速度 [躯干长/s]",
        "elbow": "肘角（画面内二维） [°]",
        "norm_time": "挥拍时间（按 T1–T4 归一化） [%]",
        "rel_time": "相对 T3 的时间 [s]",
        "phases": ["引拍", "前挥", "随挥"],
        "events": {"T1": "T1 引拍最快", "T2": "T2 转向", "T3": "T3 击球附近", "T4": "T4 随挥结束"},
        "excluded": "剔除的拍",
        "n": "{n} 拍",
        "duration": "时长 [s]",
        "cv": "波动（变异系数 CV） [%]",
        "cv_ref": "CV 20%",
        "cv_low": "波动小（CV < 20%）",
        "cv_skip": "※ 均值接近 0、不计算 CV 的指标：{names}",
        "sd_band": "线：均值　阴影：±1 标准差",
        "manual": "人工标注 [°]",
        "model": "姿势估计 [°]",
        "ba_mean": "两者平均 [°]",
        "ba_diff": "差（姿势估计 - 人工） [°]",
        "ba_bias": "平均差 {v:+.1f}°",
        "ba_loa": "95% 一致界",
        "ba_scatter": "二维肘角",
        "metrics": {
            "t_back_s": "引拍时长",
            "t_forward_s": "前挥时长",
            "t_follow_s": "随挥时长",
            "t_total_s": "整拍时长",
            "peak_speed": "手腕最大速度",
            "mean_forward_speed": "前挥平均手腕速度",
            "path_T2_T4": "手腕路径长（T2–T4）",
            "elbow_T2": "肘角（T2 转向）",
            "elbow_T3": "肘角（T3 击球附近）",
            "com_shift_T1_T4": "重心位移",
        },
    },
}

EVENTS = ["T1", "T2", "T3", "T4"]


class Style:
    """一次作图的设置：preset（尺寸）+ lang（文字）+ formats（存哪些格式）。"""

    def __init__(self, preset="slide", lang="ja", formats=("png", "svg")):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager

        self.plt = plt
        self.name = preset
        self.p = PRESETS[preset]
        self.t = TEXTS[lang]
        self.lang = lang
        self.formats = formats
        have = {f.name for f in font_manager.fontManager.ttflist}
        family = next((f for f in FONTS[lang] if f in have), "sans-serif")
        p = self.p
        plt.rcParams.update({
            "font.family": family,
            "font.size": p["font"],
            "axes.titlesize": p["font"],
            "axes.labelsize": p["font"],
            "xtick.labelsize": p["tick"],
            "ytick.labelsize": p["tick"],
            "legend.fontsize": p["small"],
            "axes.unicode_minus": False,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": "#B9C7D1",
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "lines.linewidth": p["lw"],
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "svg.fonttype": "path",
        })

    def fig(self, width="full", height=1.0, **kw):
        w = self.p[width] if isinstance(width, str) else width
        return self.plt.subplots(figsize=(w, self.p["h"] * height), **kw)

    def save(self, fig, stem):
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        out = []
        for ext in self.formats:
            path = stem.with_suffix(f".{ext}")
            fig.savefig(path, dpi=self.p["dpi"], bbox_inches="tight", pad_inches=0.05)
            out.append(path)
        self.plt.close(fig)
        return out

    def metric(self, key):
        return self.t["metrics"].get(key, key)


def _spread_labels(ys, min_gap):
    """直接标注时，让右端的文字在 y 方向上不重叠。"""
    order = np.argsort(ys)
    out = np.array(ys, float)
    for k in range(1, len(order)):
        i, j = order[k], order[k - 1]
        if out[i] - out[j] < min_gap:
            out[i] = out[j] + min_gap
    return out


def _ok(info):
    return [s for s in info["strokes"] if s["quality"] == "ok"]


# ---------------------------------------------------------------- 1. 时间线


def timeline(st, info, out, start_s=None, seconds=12.0):
    """手腕沿挥拍方向的速度，合格拍用三色底标出三个阶段。"""
    fps, fwd = info["fps"], info["fwd"]
    ok = _ok(info)
    if start_s is None:
        start_s = max(ok[0]["T1"] / fps - 0.8, 0) if ok else 0.0
    lo = int(start_s * fps)
    hi = min(len(fwd), lo + int(seconds * fps))
    t = np.arange(lo, hi) / fps

    fig, ax = st.fig("full", 1.0)
    for s in info["strokes"]:
        if s["T3"] < lo or s["T3"] >= hi:
            continue
        if s["quality"] != "ok":
            ax.plot(s["T3"] / fps, fwd[s["T3"]], "x", color=GRAY, ms=st.p["font"] * 0.6, mew=1.5, zorder=4)
            continue
        for k in range(3):
            a, b = s[EVENTS[k]] / fps, s[EVENTS[k + 1]] / fps
            ax.axvspan(a, b, color=PHASE_FILL[k], lw=0, zorder=0)
        ax.plot(s["T3"] / fps, fwd[s["T3"]], "o", color=NAVY, ms=st.p["font"] * 0.35, zorder=4)
    ax.plot(t, fwd[lo:hi], color=TEXT, lw=st.p["lw"] * 0.6, zorder=3)
    ax.axhline(0, color="#B9C7D1", lw=0.8, zorder=2)
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel(st.t["time"])
    ax.set_ylabel(st.t["fwd_speed"])
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)

    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [Patch(color=PHASE_FILL[k], label=st.t["phases"][k]) for k in range(3)]
    if any(s["quality"] != "ok" and lo <= s["T3"] < hi for s in info["strokes"]):
        handles.append(Line2D([], [], marker="x", ls="", color=GRAY, mew=1.5, label=st.t["excluded"]))
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(handles),
              handlelength=1.4, columnspacing=1.4)
    ax.text(1.0, 1.02, info["clip"], transform=ax.transAxes, ha="right", va="bottom",
            fontsize=st.p["small"], color=GRAY)
    return st.save(fig, out)


# ---------------------------------------------------------------- 2. 相位对齐平均曲线


def _normalize(curve, ev, anchors, n_per=40):
    xs, ys = [], []
    for j in range(3):
        src = np.linspace(ev[j], ev[j + 1], n_per, endpoint=(j == 2))
        xs.append(np.linspace(anchors[j], anchors[j + 1], n_per, endpoint=(j == 2)))
        ys.append(np.interp(src, np.arange(len(curve)), curve))
    return np.concatenate(xs), np.concatenate(ys)


def phase_template(infos):
    ok = [s for i in infos for s in _ok(i)]
    if not ok:
        return None
    rel = np.array([[s["T2"] - s["T1"], s["T3"] - s["T1"], s["T4"] - s["T1"]] for s in ok], float)
    rel = rel / rel[:, 2:3]
    return [0.0, 100 * rel[:, 0].mean(), 100 * rel[:, 1].mean(), 100.0]


def normalized(st, infos, out, anchors=None):
    """时间归一化后的平均曲线：左 手腕速度，右 二维肘角。"""
    anchors = anchors or phase_template(infos)
    if anchors is None:
        return []
    fig, axes = st.fig("full", 1.05, ncols=2)
    for ax, key, ylab in ((axes[0], "speed", st.t["speed"]), (axes[1], "elbow", st.t["elbow"])):
        for k in range(3):
            ax.axvspan(anchors[k], anchors[k + 1], color=PHASE_FILL[k], lw=0, zorder=0)
        ends, names, cols = [], [], []
        for c, info in enumerate(infos):
            mine = _ok(info)
            if not mine:
                continue
            curves = []
            for s in mine:
                x, y = _normalize(info[key], [s[e] for e in EVENTS], anchors)
                curves.append(y)
            m, sd = np.nanmean(curves, 0), np.nanstd(curves, 0)
            col = CLIP_COLORS[c % len(CLIP_COLORS)]
            ax.fill_between(x, m - sd, m + sd, color=col, alpha=0.14, lw=0, zorder=1)
            ax.plot(x, m, color=col, zorder=3)
            ends.append(m[-1]); names.append(f"{info['clip']}（{st.t['n'].format(n=len(mine))}）"); cols.append(col)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel(st.t["norm_time"])
        ax.set_ylabel(ylab)
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        top = ax.secondary_xaxis("top")
        top.set_xticks(anchors, EVENTS)
        top.tick_params(length=0, colors=NAVY, labelsize=st.p["small"])
        top.spines["top"].set_visible(False)
        for a in anchors[1:3]:
            ax.axvline(a, color=NAVY, lw=0.6, ls=":", zorder=2)
        lo, hi = ax.get_ylim()
        ys = _spread_labels(ends, (hi - lo) * 0.08)
        for y, name, col in zip(ys, names, cols):
            ax.text(101.5, y, name, color=col, va="center", ha="left", fontsize=st.p["small"], clip_on=False)
    if st.name == "paper":  # 论文里要按 (a)(b) 引用；幻灯片上不需要
        for ax, letter in zip(axes, "ab"):
            ax.text(-0.2, 1.08, f"({letter})", transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=st.p["font"], color=TEXT)
    fig.tight_layout(w_pad=2.0)
    from matplotlib.patches import Patch
    handles = [Patch(color=PHASE_FILL[k], label=st.t["phases"][k]) for k in range(3)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
               handlelength=1.4, columnspacing=1.6)
    fig.text(1.0, 1.005, st.t["sd_band"], ha="right", va="bottom", fontsize=st.p["small"], color=GRAY)
    return st.save(fig, out)


# ---------------------------------------------------------------- 3. 阶段时长


def durations(st, infos, out, seed=0):
    """三个阶段的时长：每个点是一拍，黑线是均值 ± SD，上方写 CV。"""
    keys = ["t_back_s", "t_forward_s", "t_follow_s"]
    n = len(infos)
    width = 0.72
    step = width / max(n, 1)
    rng = np.random.default_rng(seed)
    fig, ax = st.fig("half" if n <= 2 else "full", 1.15)
    ymax = 0
    for k, key in enumerate(keys):
        ax.axvspan(k - 0.45, k + 0.45, color=PHASE_FILL[k], lw=0, zorder=0)
        for c, info in enumerate(infos):
            v = np.array([s[key] for s in _ok(info)], float)
            if len(v) == 0:
                continue
            x0 = k - width / 2 + step * (c + 0.5)
            col = CLIP_COLORS[c % len(CLIP_COLORS)]
            ax.scatter(x0 + rng.uniform(-step * 0.28, step * 0.28, len(v)), v, s=st.p["font"] * 1.3,
                       color=col, alpha=0.55, lw=0, zorder=2)
            m, sd = v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0
            ax.errorbar(x0, m, yerr=sd, fmt="_", color=TEXT, ms=st.p["font"] * 1.2, mew=st.p["lw"],
                        elinewidth=st.p["lw"] * 0.7, capsize=0, zorder=3)
            ymax = max(ymax, v.max())
            ax.text(x0, -0.02, f"CV\n{100 * sd / m:.0f}%", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=st.p["small"] * 0.9, color=col)
    ax.set_xticks(range(3), st.t["phases"])
    ax.tick_params(axis="x", length=0, pad=st.p["font"] * 2.6, labelcolor=TEXT)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, ymax * 1.08)
    ax.set_ylabel(st.t["duration"])
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=CLIP_COLORS[c % len(CLIP_COLORS)],
                      label=f"{i['clip']}（{st.t['n'].format(n=len(_ok(i)))}）") for c, i in enumerate(infos)]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=min(n, 4), handletextpad=0.3)
    return st.save(fig, out)


# ---------------------------------------------------------------- 4. 指标的波动


def variability(st, summary, metric_keys, out, ref=20.0):
    """每个指标的 CV（每段视频一个点），竖线是 20%。均值接近 0 的指标不画，写在脚注里。"""
    clips = list(dict.fromkeys(r["clip"] for r in summary))
    rows = {(r["clip"], r["metric"]): r for r in summary}
    keep, skipped = [], []
    for key in metric_keys:
        rs = [rows.get((c, key)) for c in clips]
        rs = [r for r in rs if r and r["n"] >= 2 and np.isfinite(r["sd"])]
        if not rs:
            continue
        if any(abs(r["mean"]) < r["sd"] for r in rs):
            skipped.append(key)
        else:
            keep.append(key)
    keep.sort(key=lambda k: np.nanmean([rows[(c, k)]["cv_pct"] for c in clips if (c, k) in rows]))
    cap = 100.0
    fig, ax = st.fig("full" if st.name == "slide" else "half", 0.35 + 0.075 * len(keep))
    ax.axvspan(0, ref, color="#E4F0E8", lw=0, zorder=0)
    ax.axvline(ref, color="#3B8B5A", lw=1.0, ls="--", zorder=1)
    off = np.linspace(-0.18, 0.18, len(clips)) if len(clips) > 1 else [0.0]
    for c, clip in enumerate(clips):
        col = CLIP_COLORS[c % len(CLIP_COLORS)]
        for y, key in enumerate(keep):
            r = rows.get((clip, key))
            if not r:
                continue
            v = r["cv_pct"]
            ax.plot(min(v, cap), y + off[c], "o", color=col, ms=st.p["font"] * 0.5, zorder=3)
            if v > cap:
                ax.text(cap, y + off[c], f" {v:.0f}%→", va="center", fontsize=st.p["small"], color=col)
    for y in range(len(keep)):
        ax.axhline(y, color=GRID, lw=0.8, zorder=0)
    ax.set_yticks(range(len(keep)), [st.metric(k) for k in keep])
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    ax.set_xlim(0, cap)
    ax.set_ylim(-0.6, len(keep) - 0.4)
    ax.invert_yaxis()
    ax.text(ref, 1.0, st.t["cv_low"] + " ", transform=ax.get_xaxis_transform(), ha="right", va="bottom",
            fontsize=st.p["small"], color="#3B8B5A")
    ax.set_xlabel(st.t["cv"])
    ax.spines["left"].set_visible(False)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=CLIP_COLORS[c % len(CLIP_COLORS)], label=clip)
               for c, clip in enumerate(clips)]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=len(clips))
    if skipped:
        ax.annotate(st.t["cv_skip"].format(names="、".join(st.metric(k) for k in skipped)),
                    xy=(0, 0), xycoords="axes fraction", xytext=(0, -st.p["font"] * 3.4),
                    textcoords="offset points", ha="left", va="top", fontsize=st.p["small"] * 0.9, color=GRAY)
    return st.save(fig, out)


# ---------------------------------------------------------------- 5. 代表的一拍（讲解用）


def typical_stroke(info):
    """阶段时长最接近该段中位数的合格拍。"""
    ok = _ok(info)
    if not ok:
        return None
    keys = ["t_back_s", "t_forward_s", "t_follow_s", "peak_speed"]
    a = np.array([[s[k] for k in keys] for s in ok], float)
    z = (a - np.median(a, 0)) / (a.std(0) + 1e-9)
    return ok[int(np.argmin(np.abs(z).sum(1)))]


def read_frames(video, frames):
    """读出指定帧（BGR → RGB）。

    从头顺序读：iPhone 视频的帧率不是严格恒定，用 CAP_PROP_POS_FRAMES 跳帧会错位
    （IMG_2159 第 3815 帧实测跳错），和 raw_keypoints.csv 的帧号对不上。
    """
    import cv2
    cap = cv2.VideoCapture(str(video))
    got = {}
    for i in range(max(frames) + 1):
        if not cap.grab():
            break
        if i in frames:
            got[i] = cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2RGB)
    cap.release()
    return got


_BABY = {}


def baby_sticker(size):
    """画一个卡通奶娃脸（RGBA，背景透明）。全部用代码画，不用外部图片，印刷没有版权问题。"""
    if size in _BABY:
        return _BABY[size]
    from PIL import Image, ImageDraw
    k = 4  # 先放大 4 倍画，再缩小，边缘更平滑
    n = 400 * k
    im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)

    def e(cx, cy, rx, ry, **kw):
        d.ellipse([(cx - rx) * k, (cy - ry) * k, (cx + rx) * k, (cy + ry) * k], **kw)

    skin, line = (255, 224, 194, 255), (214, 140, 100, 255)
    for x in (42, 358):                                   # 耳朵
        e(x, 222, 38, 42, fill=skin, outline=line, width=7 * k)
    e(200, 215, 168, 170, fill=skin, outline=line, width=8 * k)   # 脸
    d.arc([150 * k, 22 * k, 230 * k, 102 * k], 180, 430, fill=(120, 78, 42, 255), width=11 * k)  # 一撮卷毛
    for x in (138, 262):                                  # 眼睛 + 高光
        e(x, 196, 17, 21, fill=(43, 43, 43, 255))
        e(x - 6, 188, 6, 6, fill=(255, 255, 255, 255))
    for x in (96, 304):                                   # 腮红
        e(x, 262, 30, 18, fill=(255, 160, 160, 170))
    e(200, 292, 62, 26, fill=(140, 205, 235, 255), outline=(70, 150, 190, 255), width=6 * k)  # 奶嘴挡片
    e(200, 290, 20, 20, fill=(255, 255, 255, 255), outline=(70, 150, 190, 255), width=6 * k)  # 奶嘴中心
    e(200, 338, 26, 22, outline=(70, 150, 190, 255), width=8 * k)  # 奶嘴拉环
    im = im.resize((size, size), Image.LANCZOS)
    _BABY[size] = np.array(im)
    return _BABY[size]


_STICKERS = {}


def png_sticker(path, width):
    """读入带透明通道的 PNG 贴纸，按宽度缩放。"""
    key = (str(path), width)
    if key not in _STICKERS:
        from PIL import Image
        im = Image.open(path).convert("RGBA")
        h = max(int(round(width * im.height / im.width)), 1)
        _STICKERS[key] = np.array(im.resize((width, h), Image.LANCZOS))
    return _STICKERS[key]


_POSE = []


#: 两耳在画面上的距离（÷ 躯干长）：≥ FRONT 算正脸，< SIDE 算全侧脸，中间算半侧脸。
#: 11/26 素材实测：正脸约 0.20，半侧约 0.09–0.10，全侧约 0.07。
EAR_FRONT, EAR_SIDE = 0.16, 0.085


def head_pose(img, torso):
    """用 MediaPipe 找鼻子、眼睛、耳朵，返回 (头的中心, 角度档, 朝向)；找不到返回 None。

    角度档："front" / "34"（半侧）/ "side"，按两耳距离分（见 EAR_FRONT、EAR_SIDE）。
    朝向："left" / "right"，看鼻子在两耳中点的哪一边。
    raw_keypoints.csv 里没有头部的点，所以这里对这几帧单独再跑一次。
    """
    try:
        import mediapipe as mp
    except ImportError:
        return None
    if not _POSE:
        _POSE.append(mp.solutions.pose.Pose(static_image_mode=True, model_complexity=2))
    res = _POSE[0].process(img)
    if not res.pose_landmarks:
        return None
    h, w = img.shape[:2]
    lm = res.pose_landmarks.landmark
    p = {i: np.array([lm[i].x * w, lm[i].y * h]) for i in (0, 2, 5, 7, 8)}  # 鼻、左右眼、左右耳
    if min(lm[i].visibility for i in (0, 7, 8)) < 0.5:
        return None
    ear_mid = (p[7] + p[8]) / 2
    center = np.mean([p[i] for i in p], axis=0)
    ear = abs(p[7][0] - p[8][0]) / torso
    view = "front" if ear >= EAR_FRONT else ("side" if ear < EAR_SIDE else "34")
    facing = "right" if p[0][0] > ear_mid[0] else "left"
    return center, view, facing


#: 白底方图里角色脸的位置（占宽、高的比例；朝左的图）。奶蛙那几张的脸都在这附近。
SQUARE_FACE = (0.45, 0.42)


def hide_face(img, pts, f, torso, cover="mosaic", side_cover=None, cover_34=None):
    """遮住头部。关键点里没有头，用两肩中点往上约 0.4 个躯干长估计头的位置。

    cover="mosaic" 打马赛克（默认，答辩和论文用）；cover="baby" 贴卡通奶娃；
    其他值当作 PNG 贴纸的路径（透明背景），例如 presentation_assets/stickers/naiwa_head.png。
    side_cover / cover_34：朝左的全侧脸 / 半侧脸贴纸。给了的话，对应角度的帧换用它（脸朝右时自动左右翻转）；
    半侧脸没给就用侧脸的，侧脸也没给就用正脸的。
    没有透明通道的方图（白底）整张贴上去，宽 0.8 个躯干长，并让图里角色的脸（SQUARE_FACE）对准人脸。
    头的位置和朝向优先用 head_pose()；它找不到或离肩膀太远时，才用两肩中点往上估计。
    同意书和招募单都写了"发表时遮住脸"，所以讲解图默认遮脸。
    """
    sh = np.array([pts["right_shoulder"][f], pts["left_shoulder"][f]])
    sh = sh[np.isfinite(sh).all(1)]
    if len(sh) == 0:
        return img
    cx, cy = sh.mean(0) - [0, 0.42 * torso]
    view, facing = "front", "left"
    hp = head_pose(img, torso)
    if hp is not None and np.linalg.norm(hp[0] - [cx, cy]) < 0.8 * torso:
        (cx, cy), view, facing = hp
    rx, ry = 0.45 * torso, 0.5 * torso  # 留余量：身体前倾、转头时头会偏离估计的位置
    h, w = img.shape[:2]
    x0, x1 = int(max(cx - rx, 0)), int(min(cx + rx, w))
    y0, y1 = int(max(cy - ry, 0)), int(min(cy + ry, h))
    if x1 <= x0 or y1 <= y0:
        return img
    import cv2
    out = img.copy()
    if cover != "mosaic":
        size = int(1.0 * torso)
        path = {"front": cover, "34": cover_34 or side_cover or cover, "side": side_cover or cover}[view]
        anchor = (0.5, 0.5)
        if path == "baby":
            sticker = baby_sticker(size)
        else:
            sticker = png_sticker(path, int(1.05 * torso))
            if (sticker[..., 3] == 255).all():          # 白底方图：整张贴，让角色的脸对准人脸
                sticker = png_sticker(path, int(0.8 * torso))
                anchor = SQUARE_FACE if view != "front" else (0.5, SQUARE_FACE[1])
            if view != "front" and facing == "right" and path != cover:
                sticker = sticker[:, ::-1]
                anchor = (1 - anchor[0], anchor[1])
        sh_, sw_ = sticker.shape[:2]
        sx0, sy0 = int(cx - anchor[0] * sw_), int(cy - anchor[1] * sh_)
        ix0, iy0 = max(sx0, 0), max(sy0, 0)
        ix1, iy1 = min(sx0 + sw_, w), min(sy0 + sh_, h)
        if ix1 <= ix0 or iy1 <= iy0:
            return out
        part = sticker[iy0 - sy0:iy1 - sy0, ix0 - sx0:ix1 - sx0].astype(float)
        alpha = part[..., 3:4] / 255
        region = out[iy0:iy1, ix0:ix1].astype(float)
        out[iy0:iy1, ix0:ix1] = (alpha * part[..., :3] + (1 - alpha) * region).astype(np.uint8)
        return out
    roi = out[y0:y1, x0:x1]
    block = max(int(torso / 10), 4)
    small = cv2.resize(roi, (max((x1 - x0) // block, 1), max((y1 - y0) // block, 1)), interpolation=cv2.INTER_LINEAR)
    mosaic = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    inside = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1
    roi[inside] = mosaic[inside]
    return out


def stroke_explainer(st, info, video, out, stroke=None, margin_s=0.25, show_face=False, face_cover="mosaic",
                     face_cover_side=None, face_cover_34=None):
    """上：T1–T4 四个瞬间的画面（同一裁剪框，画出持拍臂，默认给脸打码）；下：这一拍的手腕速度与三个阶段。"""
    s = stroke or typical_stroke(info)
    if s is None:
        return []
    fps, fwd, pts = info["fps"], info["fwd"], info["pts"]
    ev = [s[e] for e in EVENTS]
    imgs = read_frames(video, set(ev))
    if len(imgs) < 4:
        return []
    if not show_face:
        imgs = {f: hide_face(im, pts, f, info["torso_px"], face_cover, face_cover_side, face_cover_34) for f, im in imgs.items()}

    body = np.vstack([pts[k][f] for k in pts for f in ev])
    body = body[np.isfinite(body).all(1)]
    torso = info["torso_px"]
    x0, y0 = body.min(0) - [0.45 * torso, 0.75 * torso]
    x1, y1 = body.max(0) + [0.45 * torso, 0.35 * torso]
    h_img, w_img = next(iter(imgs.values())).shape[:2]
    # 四张图用同一个框，宽高比固定 3:4，方便横向排列
    cx, cy, half_h = (x0 + x1) / 2, (y0 + y1) / 2, max(y1 - y0, (x1 - x0) * 4 / 3) / 2
    half_w = half_h * 3 / 4
    x0, x1 = int(max(cx - half_w, 0)), int(min(cx + half_w, w_img))
    y0, y1 = int(max(cy - half_h, 0)), int(min(cy + half_h, h_img))

    plt = st.plt
    fig = plt.figure(figsize=(st.p["full"], st.p["h"] * 1.75))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.45, 1], hspace=0.2, wspace=0.04)
    arm = [k for k in ("shoulder", "elbow", "wrist")]
    for j, (e, f) in enumerate(zip(EVENTS, ev)):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(imgs[f][y0:y1, x0:x1])
        line = np.array([pts[k][f] for k in arm]) - [x0, y0]
        if np.isfinite(line).all():
            ax.plot(line[:, 0], line[:, 1], "-", color=ORANGE, lw=st.p["lw"] * 1.1, solid_capstyle="round")
            ax.plot(line[:, 0], line[:, 1], "o", color="white", mec=ORANGE, mew=st.p["lw"] * 0.7, ms=st.p["font"] * 0.42)
        ax.set_axis_off()
        ax.set_title(st.t["events"][e], fontsize=st.p["small"], color=NAVY, pad=st.p["font"] * 0.3)
        ax.text(0.03, 0.03, f"{(f - s['T3']) / fps:+.2f} s", transform=ax.transAxes, color="white",
                fontsize=st.p["small"] * 0.9, va="bottom",
                bbox=dict(boxstyle="round,pad=0.25", fc=(0, 0, 0, 0.45), ec="none"))

    ax = fig.add_subplot(gs[1, :])
    lo = max(ev[0] - int(margin_s * fps), 0)
    hi = min(ev[3] + int(margin_s * fps), len(fwd) - 1)
    t = (np.arange(lo, hi + 1) - s["T3"]) / fps
    seg = fwd[lo:hi + 1]
    ymin, ymax = np.nanmin(seg), np.nanmax(seg)
    ax.set_ylim(ymin - 0.08 * (ymax - ymin), ymax + 0.35 * (ymax - ymin))
    for k in range(3):
        a, b = (ev[k] - s["T3"]) / fps, (ev[k + 1] - s["T3"]) / fps
        ax.axvspan(a, b, color=PHASE_FILL[k], lw=0, zorder=0)
        ax.text((a + b) / 2, 0.96, st.t["phases"][k], transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=st.p["small"], color=NAVY)
    ax.plot(t, seg, color=TEXT, lw=st.p["lw"] * 0.8, zorder=3)
    for e, f in zip(EVENTS, ev):
        x = (f - s["T3"]) / fps
        ax.axvline(x, color=NAVY, lw=0.7, ls=":", zorder=1)
        ax.plot(x, fwd[f], "o", color=NAVY, ms=st.p["font"] * 0.4, zorder=4)
        ax.text(x, 1.01, e, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=st.p["small"], color=NAVY)
    ax.axhline(0, color="#B9C7D1", lw=0.8, zorder=2)
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel(st.t["rel_time"])
    ax.set_ylabel(st.t["fwd_short"])
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    fig.text(0.99, 0.005, f"{info['clip']}  #{s['stroke']}", ha="right", va="bottom",
             fontsize=st.p["small"] * 0.85, color=GRAY)
    return st.save(fig, out)


# ---------------------------------------------------------------- 6. 人工标注 vs 模型


def bland_altman(st, manual, model, out, labels=None):
    """左：散点（对角线 = 完全一致）；右：Bland–Altman（差 vs 平均，红线 = 平均差与 95% 一致界）。"""
    manual, model = np.asarray(manual, float), np.asarray(model, float)
    d, m = model - manual, (model + manual) / 2
    h = st.p["h"] * 1.1
    fig, axes = st.plt.subplots(1, 2, figsize=(h * 2.3, h))  # 两张方图并排，不留大空白
    for ax in axes:
        ax.set_box_aspect(1)
    ax = axes[0]
    lim = [0, 180]
    ax.plot(lim, lim, color="#B9C7D1", lw=0.9, zorder=1)
    groups = sorted(set(labels)) if labels is not None else [None]
    for c, g in enumerate(groups):
        sel = np.ones(len(d), bool) if g is None else np.array([lab == g for lab in labels])
        col = CLIP_COLORS[c % len(CLIP_COLORS)]
        axes[0].scatter(manual[sel], model[sel], s=st.p["font"] * 2.2, color=col, alpha=0.8, lw=0, zorder=3, label=g)
        axes[1].scatter(m[sel], d[sel], s=st.p["font"] * 2.2, color=col, alpha=0.8, lw=0, zorder=3)
    ax.set(xlim=lim, ylim=lim, xlabel=st.t["manual"], ylabel=st.t["model"])
    ax.set_xticks([0, 45, 90, 135, 180]); ax.set_yticks([0, 45, 90, 135, 180])
    ax.set_title(st.t["ba_scatter"], fontsize=st.p["small"], color=GRAY)
    if labels is not None:
        ax.legend(loc="upper left", handletextpad=0.2)
    ax = axes[1]
    ax.axhline(0, color="#B9C7D1", lw=0.8, zorder=1)
    if len(d) > 1:
        bias, sd = d.mean(), d.std(ddof=1)
        for y, ls in ((bias, "-"), (bias + 1.96 * sd, "--"), (bias - 1.96 * sd, "--")):
            ax.axhline(y, color="#C0392B", lw=1.0, ls=ls, zorder=2)
        ax.text(1.0, bias, " " + st.t["ba_bias"].format(v=bias), transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=st.p["small"], color="#C0392B")
        ax.text(1.0, bias + 1.96 * sd, f" {st.t['ba_loa']}\n {bias + 1.96 * sd:+.1f}°",
                transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=st.p["small"], color="#C0392B")
        ax.text(1.0, bias - 1.96 * sd, f" {bias - 1.96 * sd:+.1f}°", transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=st.p["small"], color="#C0392B")
        span = max(abs(bias) + 2.6 * sd, 10)
        ax.set_ylim(-span, span)
    ax.set(xlabel=st.t["ba_mean"], ylabel=st.t["ba_diff"])
    ax.set_title("Bland–Altman", fontsize=st.p["small"], color=GRAY)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    fig.tight_layout(w_pad=3.0)
    return st.save(fig, out)

"""用 DTW 与 SOM 比较不同挥拍动作。

用法：
    python tools/compare_motion.py analysis_outputs/raw_keypoints.csv
    python tools/compare_motion.py a.csv b.csv c.csv --outdir analysis_outputs/compare

每个输入 CSV 视为一名受试者（或一次拍摄）。脚本会：
  1. 从关键点算出关节角度序列，补齐短缺口并做 Savitzky-Golay 平滑；
  2. 用手腕速度峰值切出每一次挥拍；
  3. 对所有挥拍两两做带宽 DTW，输出距离矩阵（同一人内 / 不同人之间分开统计）；
  4. 用全部帧训练 PCA + SOM，输出成分平面与每次挥拍的 BMU 轨迹。

依赖：numpy scipy matplotlib scikit-learn minisom
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks, savgol_filter

# ---------------------------------------------------------------- 读数据

POINTS = [
    "right_shoulder", "right_elbow", "right_wrist",
    "left_shoulder", "left_elbow", "left_wrist",
    "right_hip", "right_knee", "right_ankle",
    "left_hip", "left_knee", "left_ankle",
]


def load_points(path):
    """读取 raw_keypoints.csv，返回 {点名: (N,2) 数组}，无效帧为 NaN。"""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["frame_idx"]))
    pts = {}
    for name in POINTS:
        xy = np.full((len(rows), 2), np.nan)
        for i, r in enumerate(rows):
            if r.get(f"{name}_valid") != "1":
                continue
            try:
                xy[i] = float(r[f"{name}_x"]), float(r[f"{name}_y"])
            except (KeyError, ValueError):
                pass
        pts[name] = xy
    return pts


def angle(a, b, c):
    """顶点 b 处的夹角（度）。任一缺失则该帧为 NaN。"""
    v1, v2 = a - b, c - b
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    cos = np.einsum("ij,ij->i", v1, v2) / np.clip(n1 * n2, 1e-9, None)
    out = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    out[(n1 < 1e-6) | (n2 < 1e-6)] = np.nan
    return out


def trunk_lean(p):
    """体干相对竖直方向的倾角（度）。"""
    d = p["right_shoulder"] - p["right_hip"]
    return np.degrees(np.arctan2(d[:, 0], -d[:, 1]))


#: 特征名 -> 计算函数。想加特征就在这里加一行。
FEATURES = {
    "右肘": lambda p: angle(p["right_elbow"], p["right_shoulder"], p["right_wrist"]),
    "左肘": lambda p: angle(p["left_elbow"], p["left_shoulder"], p["left_wrist"]),
    "右膝": lambda p: angle(p["right_knee"], p["right_hip"], p["right_ankle"]),
    "左膝": lambda p: angle(p["left_knee"], p["left_hip"], p["left_ankle"]),
    "体干": trunk_lean,
}


def fill_short_gaps(v, max_gap=6):
    """只补 max_gap 帧以内的缺口，长缺口保留 NaN（当作真的缺失）。"""
    v = np.asarray(v, float).copy()
    i, n = 0, len(v)
    while i < n:
        if np.isfinite(v[i]):
            i += 1
            continue
        start = i
        while i < n and not np.isfinite(v[i]):
            i += 1
        if i - start <= max_gap and start > 0 and i < n:
            v[start:i] = np.linspace(v[start - 1], v[i], i - start + 2)[1:-1]
    return v


def smooth(v, win=13, poly=2):
    """补缺口后做 Savitzky-Golay。缺口太长的段仍是 NaN。"""
    v = fill_short_gaps(v)
    if np.isfinite(v).sum() < win + 1:
        return v
    out = v.copy()
    i, n = 0, len(v)
    while i < n:
        if not np.isfinite(out[i]):
            i += 1
            continue
        start = i
        while i < n and np.isfinite(out[i]):
            i += 1
        if i - start >= win:
            out[start:i] = savgol_filter(out[start:i], win, poly)
    return out


# ---------------------------------------------------------------- 挥拍切分


def segment_swings(points, fps=60, half=26, distance=30, prominence=400):
    """按手腕速度峰值切出挥拍，返回 [(名字, [帧号...])]。"""
    wrist = points["right_wrist"]
    vx = np.gradient(np.where(np.isfinite(wrist[:, 0]), wrist[:, 0], np.nan))
    vy = np.gradient(np.where(np.isfinite(wrist[:, 1]), wrist[:, 1], np.nan))
    speed = smooth(np.hypot(vx, vy) * fps)
    speed = np.where(np.isfinite(speed), speed, np.nan)
    if not np.isfinite(speed).any():
        return []
    idx = np.arange(len(speed))
    ok = np.isfinite(speed)
    speed = np.interp(idx, idx[ok], speed[ok])
    peaks, _ = find_peaks(speed, distance=distance, prominence=prominence)
    n = len(speed)
    out = []
    for k, p in enumerate(peaks):
        lo, hi = p - half, p + half
        if lo < 0 or hi >= n:
            continue
        out.append((f"{p}", list(range(lo, hi))))
    return out


# ---------------------------------------------------------------- DTW


def dtw_distance(x, y, band_frac=0.30):
    """带宽 DTW。返回 (归一化距离, 对应路径)。距离 = 累积代价 / 路径长度。"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n, m = len(x), len(y)
    cost = np.abs(x[:, None] - y[None, :])
    acc = np.full((n, m), np.inf)
    step = np.full((n, m), -1, int)
    acc[0, 0] = cost[0, 0]
    band = max(6, int(band_frac * max(n, m)))
    for i in range(n):
        for j in range(m):
            if i == 0 and j == 0 or abs(i - j) > band:
                continue
            cand = []
            if i > 0:
                cand.append((acc[i - 1, j], 0))
            if j > 0:
                cand.append((acc[i, j - 1], 1))
            if i > 0 and j > 0:
                cand.append((acc[i - 1, j - 1], 2))
            if not cand:
                continue
            best, which = min(cand, key=lambda t: t[0])
            acc[i, j] = cost[i, j] + best
            step[i, j] = which
    path = [(n - 1, m - 1)]
    i, j = n - 1, m - 1
    while (i, j) != (0, 0):
        s = step[i, j]
        if s == 0:
            i -= 1
        elif s == 1:
            j -= 1
        elif s == 2:
            i, j = i - 1, j - 1
        else:
            break
        path.append((i, j))
    path.reverse()
    return acc[-1, -1] / len(path), path


# ---------------------------------------------------------------- 主流程


def build(subject_files, feature_names, fps):
    """返回 subjects: [{name, features {fname: arr}, swings [(label, idx)}]。"""
    subjects = []
    for f in subject_files:
        pts = load_points(f)
        feats = {k: smooth(FEATURES[k](pts)) for k in feature_names}
        swings = segment_swings(pts, fps=fps)
        name = Path(f).stem
        subjects.append({"name": name, "features": feats, "swings": swings})
        print(f"{name}: {len(swings)} 挥拍, 帧数 {len(pts['right_wrist'])}")
    return subjects


def dtw_matrix(subjects):
    """所有挥拍两两 DTW，返回 (标签, 矩阵)。标签写成 '受试者#挥拍'。"""
    items = []
    for si, s in enumerate(subjects):
        for lab, idx in s["swings"]:
            items.append((si, s["name"], lab, idx, s["features"]))
    # 用哪个特征做距离：可用特征里缺失最少的那个
    n = len(items)
    mat = np.zeros((n, n))
    for a in range(n):
        for b in range(a + 1, n):
            fa = _pick_channel(items[a], items[b])
            xa = items[a][4][fa][items[a][3]]
            xb = items[b][4][fa][items[b][3]]
            if np.isfinite(xa).sum() < 10 or np.isfinite(xb).sum() < 10:
                mat[a, b] = mat[b, a] = np.nan
                continue
            xa = _fill_nan(xa)
            xb = _fill_nan(xb)
            d, _ = dtw_distance(xa, xb)
            mat[a, b] = mat[b, a] = d
    labels = [f"{it[1]}#{it[2]}" for it in items]
    return labels, mat, [it[0] for it in items]


def _pick_channel(item_a, item_b):
    """两段序列都完整的特征里，挑缺失最少的。"""
    best, best_missing = None, 10 ** 9
    for k in item_a[4]:
        miss = (~np.isfinite(item_a[4][k][item_a[3]])).sum() + (~np.isfinite(item_b[4][k][item_b[3]])).sum()
        if miss < best_missing:
            best, best_missing = k, miss
    return best


def _fill_nan(v):
    idx = np.arange(len(v))
    ok = np.isfinite(v)
    return np.interp(idx, idx[ok], v[ok])


def summarise(mat, owner):
    """把距离拆成同一受试者内 / 受试者之间两组，给出均值与范围。"""
    same, diff = [], []
    for i in range(len(mat)):
        for j in range(i + 1, len(mat)):
            if not np.isfinite(mat[i, j]):
                continue
            (same if owner[i] == owner[j] else diff).append(mat[i, j])
    def stat(a):
        if not a:
            return None
        return (len(a), float(np.mean(a)), float(np.min(a)), float(np.max(a)))
    return stat(same), stat(diff)


def plot_matrix(labels, mat, owner, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=200)
    im = ax.imshow(mat, cmap="YlGnBu_r")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels([l.split("#")[1] for l in labels], fontsize=5, rotation=90)
    ax.set_yticklabels(labels, fontsize=5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).set_label("DTW 距离 [deg]")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def plot_som(subjects, feature_names, out, side=8, iters=8000):
    try:
        from minisom import MiniSom
        from sklearn.decomposition import PCA
    except ImportError:
        print("跳过 SOM：需要 minisom 与 scikit-learn")
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, meta = [], []
    for si, s in enumerate(subjects):
        stack = np.stack([s["features"][k] for k in feature_names], 1)
        for i in range(len(stack)):
            if np.all(np.isfinite(stack[i])):
                rows.append(stack[i])
                meta.append((si, i))
    if len(rows) < side * side * 5:
        print(f"跳过 SOM：可用帧只有 {len(rows)}，至少需要 {side * side * 5}")
        return
    X = np.array(rows)
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-6] = 1
    Z = (X - mu) / sd
    pca = PCA(n_components=2, random_state=0).fit(Z)
    P = pca.transform(Z)
    som = MiniSom(side, side, 2, sigma=1.8, learning_rate=0.5)
    som.random_weights_init(P)
    som.train(P, iters, verbose=False)
    rec = pca.inverse_transform(som.get_weights().reshape(-1, 2)) * sd + mu

    fig, axes = plt.subplots(1, len(feature_names), figsize=(2.1 * len(feature_names), 2.3), dpi=200)
    axes = np.atleast_1d(axes)
    for ax, k, j in zip(axes, feature_names, range(len(feature_names))):
        ax.imshow(rec[:, j].reshape(side, side).T, origin="lower", cmap="YlGnBu")
        ax.set_title(k, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"主成分贡献率 {np.round(pca.explained_variance_ratio_, 3)}，可用帧 {len(rows)}")


def main():
    ap = argparse.ArgumentParser(description="DTW 与 SOM 的动作比较")
    ap.add_argument("csv", nargs="+", help="raw_keypoints.csv（每个文件一名受试者）")
    ap.add_argument("--outdir", default="analysis_outputs/compare")
    ap.add_argument("--fps", type=float, default=60)
    ap.add_argument("--features", default="左肘,左膝,体干", help="用逗号分隔的特征名")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    feats = [f.strip() for f in args.features.split(",") if f.strip()]
    unknown = [f for f in feats if f not in FEATURES]
    if unknown:
        raise SystemExit(f"未知特征：{unknown}，可用：{list(FEATURES)}")

    subjects = build(args.csv, feats, args.fps)
    labels, mat, owner = dtw_matrix(subjects)
    if labels:
        plot_matrix(labels, mat, owner, outdir / "dtw_matrix.png")
        same, diff = summarise(mat, owner)
        for tag, st in (("同一受试者内", same), ("受试者之间", diff)):
            if st is None:
                print(f"{tag}：无配对（只有一名受试者）")
            else:
                print(f"{tag}：n={st[0]}，平均 {st[1]:.2f} deg（{st[2]:.2f}–{st[3]:.2f}）")
        print("→ 只有“之间”的分布明显高于“之内”，才有理由说这是个体差异。")
    plot_som(subjects, feats, outdir / "som_components.png")
    print(f"输出目录：{outdir}")


if __name__ == "__main__":
    main()

"""逐帧时间戳上的二维挥拍比较；反馈草稿采用已核对的连续运动区间。"""
import csv
from pathlib import Path
import sys
import numpy as np
from scipy.signal import find_peaks
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from postprocess_keypoints import interpolate_short_gaps, smooth_finite_segments

DEFAULT_CONFIG = ROOT / 'analysis_outputs/feedback_20261211/session.json'


def load(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def xy(rows, name):
    a = np.full((len(rows), 2), np.nan)
    for i, r in enumerate(rows):
        if r.get(name + '_valid') == '1':
            a[i] = float(r[name + '_x']), float(r[name + '_y'])
    return a


def smooth_xy(a, max_gap=3, win=7):
    return np.column_stack([smooth_finite_segments(
        interpolate_short_gaps(a[:, j], np.isfinite(a[:, j]), max_gap), win, 2)
        for j in range(2)])


def angle(a, b, c):
    u, v = a-b, c-b
    den = np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1)
    return np.degrees(np.arccos(np.clip(np.sum(u*v, axis=-1) / np.where(den > 1e-9, den, np.nan), -1, 1)))


def analyse(path, *, window, hand, group='person'):
    path = Path(path)
    rows = load(path)
    times = np.array([float(r['time_s']) for r in rows])
    if len(times) < 7 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('时间戳需严格递增')
    points = {s+'_'+p: smooth_xy(xy(rows, s+'_'+p)) for s in ('right', 'left')
              for p in ('shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle')}
    hip = (points['right_hip'] + points['left_hip'])/2
    shoulder = (points['right_shoulder'] + points['left_shoulder'])/2
    torso = float(np.nanmedian(np.linalg.norm(shoulder-hip, axis=1)))
    if not np.isfinite(torso) or torso <= 0:
        raise ValueError(f'{path.parent.name} 躯干尺度无效，请检查裁剪区域')
    if hand not in ('left', 'right'):
        raise ValueError('hand 应为 left 或 right')
    if hand == 'left':
        # 统一字段顺序，保留画面的水平坐标方向。
        points = {side+'_'+part: points[other+'_'+part]
                  for side, other in [('right','left'), ('left','right')]
                  for part in ('shoulder','elbow','wrist','hip','knee','ankle')}
    observed = np.isfinite(xy(rows, hand+'_wrist')).all(1)
    w = points['right_wrist']
    speed = np.linalg.norm(np.gradient(w, times, axis=0), axis=1)/torso
    elbow = angle(points['right_shoulder'], points['right_elbow'], w)
    knee = angle(points['right_hip'], points['right_knee'], points['right_ankle'])
    lean = np.degrees(np.arctan2(shoulder[:, 0]-hip[:, 0], hip[:, 1]-shoulder[:, 1]))
    lo, hi = window
    if not 0 <= lo < hi <= times[-1] + .05:
        raise ValueError(f'{path.parent.name} 时间范围异常，原片长约 {times[-1]:.2f} 秒')
    step = float(np.median(np.diff(times)))
    peaks, _ = find_peaks(np.nan_to_num(speed, nan=-np.inf),
                          distance=round(1.3/step), prominence=1.4, height=2.5)
    peaks = [int(p) for p in peaks if lo <= times[p] <= hi]
    strokes = []
    for p in peaks:
        start = max(0, p-round(.55/step))
        end = min(len(times)-1, p+round(.45/step))
        # 速度峰值前后最近一次下降至峰值20%的时刻，仅定义分析区间。
        left = np.flatnonzero(np.isfinite(speed[start:p]) & (speed[start:p] < .2*speed[p]))
        right = np.flatnonzero(np.isfinite(speed[p+1:end+1]) & (speed[p+1:end+1] < .2*speed[p]))
        a = start+int(left[-1]) if len(left) else start
        b = p+1+int(right[0]) if len(right) else end
        valid = observed[a:b+1].mean()
        if valid < .9 or not np.isfinite(w[a:b+1]).all() or b-a < 6:
            continue
        mean_speed = float(np.trapz(speed[a:p+1], times[a:p+1])/(times[p]-times[a]))
        strokes.append(dict(T1=a, T2=a, T3=p, T4=b, valid_ratio=float(valid),
            t_total=float(times[b]-times[a]), t_forward=float(times[p]-times[a]),
            mean_speed=mean_speed, peak_speed=float(speed[p]),
            elbow_T3=float(elbow[p]), knee_T3=float(knee[p]), lean_T3=float(lean[p]),
            pelvis_x_range=float(np.ptp(hip[a:b+1, 0])/torso*100),
            pelvis_y_range=float(np.ptp(hip[a:b+1, 1])/torso*100)))
    return dict(label=path.parent.name, rows=rows, times=times, points=points,
                w=w, e=points['right_elbow'], shoulder=shoulder, hip=hip, torso=torso,
                speed=speed, elbow=elbow, knee=knee, lean=lean, strokes=strokes,
                fps=1/step, group=group, window=(lo, hi))


def stats(infos):
    keys = ['t_total', 't_forward', 'mean_speed', 'peak_speed', 'elbow_T3',
            'knee_T3', 'lean_T3', 'pelvis_x_range', 'pelvis_y_range']
    result = {}
    for key in keys:
        values = np.array([s[key] for i in infos for s in i['strokes'] if np.isfinite(s[key])])
        result[key] = dict(n=len(values), mean=float(values.mean()) if len(values) else np.nan,
                           sd=float(values.std(ddof=1)) if len(values)>1 else np.nan)
    return result

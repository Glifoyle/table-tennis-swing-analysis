"""侧拍、单人练习：手腕附近的物体候选、短轨迹和球路转折点。坐标为原图像素。"""
from dataclasses import dataclass
from math import hypot
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Object:
    x: float
    y: float
    size: float      # 轮廓长轴或框长边
    score: float     # 仅用于候选排序

    @property
    def xy(self):
        return np.array([self.x, self.y])


def contours(mask):
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        (x, y), sides, _ = cv2.minAreaRect(c)
        short, long = sorted(sides)
        if short > 0 and cv2.contourArea(c) > 0.44 * short * long:
            yield x, y, short, long


def color_candidates(roi, diameter):
    """白球、黑/红面拍的形状先验。阈值随光照有局限，输出还需跨帧筛选。"""
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 190), (180, 95, 255))
    balls = []
    for x, y, w, h in contours(white):
        if 0.49 * diameter < w and h < 1.65 * diameter and w > 0.55 * h:
            score = w / h - 0.5 * abs(h / diameter - 1)
            balls.append(Object(x, y, h, score))

    red = cv2.inRange(hsv, (0, 135, 95), (6, 255, 255)) | cv2.inRange(hsv, (170, 120, 90), (179, 255, 255))
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    rackets = []
    for mask in (red, cv2.inRange(gray, 0, 78), cv2.inRange(gray, 0, 60)):
        for x, y, w, h in contours(mask):
            if 2.8 * diameter < h < 4.9 * diameter and w > 0.16 * h:
                rackets.append(Object(x, y, h, 1 - abs(h / diameter - 3.6) / 2))
    return balls, rackets


def model_detector(path):
    """可选的本地专用权重；通用 COCO 权重没有乒乓球拍类别。"""
    if not Path(path).is_file():
        raise ValueError(f"找不到本地权重：{path}")
    from ultralytics import YOLO
    model = YOLO(str(path))
    names = {k: name.lower().replace('_', ' ').replace('-', ' ') for k, name in model.names.items()}
    ball = {k for k, v in names.items() if v in ('ball', 'ping pong ball', 'table tennis ball', '乒乓球')}
    racket = {k for k, v in names.items() if v in ('racket', 'paddle', 'bat', 'table tennis racket', '球拍')}
    if not ball or not racket:
        raise ValueError(f"需要含 ball 和 racket/paddle 两类的专用检测权重，当前类别：{names}")

    def detect(roi, diameter):
        balls, rackets = [], []
        result = model.predict(source=roi, verbose=False, conf=0.25)[0]
        for x, y, w, h, score, cls in result.boxes.data.cpu().tolist():
            if cls in ball or cls in racket:
                group = balls if cls in ball else rackets
                group.append(Object((x + w) / 2, (y + h) / 2, max(w - x, h - y), score))
        return balls, rackets
    return detect


def locate(image, wrist, diameter, detector, previous):
    """只在持拍手附近搜索。缺测时不拿手腕代替拍面。"""
    if not np.isfinite(wrist).all():
        return [], None
    height, width = image.shape[:2]
    left, top = np.maximum(0, np.rint(wrist - 13 * diameter).astype(int))
    right, bottom = np.minimum((width, height), np.rint(wrist + 13 * diameter).astype(int))
    if right <= left or bottom <= top:
        return [], None
    balls, rackets = detector(image[top:bottom, left:right], diameter)

    def absolute(obj):
        return Object(obj.x + left, obj.y + top, obj.size, obj.score)

    def rank(obj):
        reach = np.linalg.norm(obj.xy - wrist) / diameter
        continuity = 0 if previous is None else min(np.linalg.norm(obj.xy - previous.xy) / diameter, 4)
        return obj.score - 0.22 * abs(reach - 3.4) - 0.24 * continuity

    nearby = [r for r in map(absolute, rackets) if 1.2 < np.linalg.norm(r.xy - wrist) / diameter < 6]
    best = max(nearby, key=rank, default=None)
    if best and previous and np.linalg.norm(best.xy - previous.xy) > 2 * diameter:
        return list(map(absolute, balls)), None
    return list(map(absolute, balls)), best


def link_balls(detections, diameter, fps):
    """最近预测位置一对一关联；允许短缺口和碰撞时的变向。剔除静止反光。"""
    tracks, active = [], []
    gap = max(1, round(0.013 * fps))
    for i, balls in enumerate(detections):
        active = [k for k in active if i - tracks[k][-1][0] <= gap]
        pairs = []
        for k in active:
            track = tracks[k]
            j, last = track[-1]
            dt = i - j
            vx = vy = 0
            if len(track) > 1:
                h, before = track[-2]
                vx, vy = (last.x - before.x) / (j - h), (last.y - before.y) / (j - h)
            for b, obj in enumerate(balls):
                dx, dy = obj.x - last.x, obj.y - last.y
                step = hypot(dx, dy) / diameter
                error = hypot(dx - vx * dt, dy - vy * dt) / diameter
                if step < 0.45 + 260 * dt / fps:
                    pairs.append((min(error, step + 0.22) + 0.18 * (dt - 1) - 0.12 * obj.score, k, b))
        used, assigned = set(), set()
        for _, k, b in sorted(pairs):
            if k not in used and b not in assigned:
                tracks[k].append((i, balls[b]))
                used.add(k)
                assigned.add(b)
        for b, obj in enumerate(balls):
            if b not in assigned:
                active.append(len(tracks))
                tracks.append([(i, obj)])
    return [t for t in tracks if len(t) >= 5 and
            max(np.ptp([[o.x, o.y] for _, o in t], axis=0)) >= 1.4 * diameter]


def find_hits(tracks, rackets, wrists, fps, diameter, min_interval):
    """两段直线拟合入射/出射轨迹，要求经过拍面附近。下标在内部从 0 开始。"""
    span = max(2, round(0.026 * fps))
    gap = max(1, round(0.020 * fps))
    candidates = []
    for track_id, track in enumerate(tracks, 1):
        frames = np.array([i for i, _ in track])
        xy = np.array([b.xy for _, b in track])
        for j in range(2, len(track) - 2):
            i = int(frames[j])
            if not np.isfinite(wrists[i]).all():
                continue
            # 拍面和背景偶尔连成一块；只用相邻短时间内真实检出的拍面。
            near = [k for k in range(max(int(frames[0]), i-gap), min(int(frames[-1]), i+gap)+1)
                    if rackets[k] is not None]
            if not near:
                continue
            k = min(near, key=lambda f: abs(f - i))
            dist = np.linalg.norm(xy[j] - rackets[k].xy) / diameter
            if dist > 2.25:
                continue
            lo, hi = np.searchsorted(frames, [i - span, i + span + 1])
            if j - lo < 2 or hi - j <= 2:
                continue
            dt = frames[lo:hi] - i
            pos = xy[lo:hi] / diameter
            # 两段在同一时刻同一位置相交，抑制追踪跳点造成的假转折。
            design = np.column_stack((np.ones(len(dt)), np.minimum(dt, 0), np.maximum(dt, 0)))
            fit = np.linalg.lstsq(design, pos, rcond=None)[0]
            residual = np.linalg.norm(design @ fit - pos, axis=1).max()
            incoming, outgoing = fit[1:] * fps
            vi, vo = np.linalg.norm([incoming, outgoing], axis=1)
            if residual > 0.52 or min(vi, vo) < 15:
                continue
            cosine = np.clip(incoming @ outgoing / (vi * vo), -1, 1)
            if cosine > 0.25:
                continue
            # 一次挥拍保留拟合最好且接近拍面的候选；排序分数不是概率。
            cost = residual + 0.16 * dist + 0.10 * cosine + 0.04 * abs(k - i)
            candidates.append(dict(index=i, track_id=track_id, racket_frame=k + 1,
                                   distance_px=round(dist * diameter, 2), turn_deg=round(np.degrees(np.arccos(cosine)), 1),
                                   fit_error_px=round(residual * diameter, 2), cost=cost))
    hits = []
    for hit in sorted(candidates, key=lambda h: h['cost']):
        if all(abs(hit['index'] - h['index']) >= min_interval * fps for h in hits):
            hits.append(hit)
    for hit in hits:
        track = tracks[hit['track_id'] - 1]
        hit['proximity_status'] = proximity_status(track, rackets, hit['index'], fps, diameter)
    return sorted(hits, key=lambda h: h['index'])


def proximity_status(track, rackets, index, fps, diameter):
    """在同帧实测的球心与拍面中心之间检查先近后远。缺测时保留原转折候选。"""
    span = max(2, round(.040 * fps))
    distances = [(i, np.linalg.norm(ball.xy - rackets[i].xy)) for i, ball in track
                 if abs(i - index) <= span and rackets[i] is not None]
    near = [(i, d) for i, d in distances if abs(i - index) <= max(1, round(.010 * fps))]
    if not near:
        return 'missing'
    closest, gap = min(near, key=lambda pair: (pair[1], abs(pair[0] - index)))
    # 最近点与球路转折可能相差几帧。两段都要有观测，不能拿转折前的点充当远离。
    before = [d for i, d in distances if i < min(index, closest)]
    after = [d for i, d in distances if i > max(index, closest)]
    if min(len(before), len(after)) < 2:
        return 'missing'
    if gap <= 2.25 * diameter and min(np.median(before), np.median(after)) >= gap + 0.15 * diameter:
        return 'approach_depart'
    return 'unclear'

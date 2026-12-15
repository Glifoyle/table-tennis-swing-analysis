"""单机位击球候选与对齐。用法见 README；输出帧号与 raw_keypoints.csv 一样从 1 开始。"""
import argparse
import base64
import csv
from html import escape
import io
import json
from pathlib import Path
import wave

import cv2
import numpy as np

if __package__:
    from .contact_tracking import color_candidates, find_hits, link_balls, locate, model_detector
    from .hit_audio import AUDIO_FIELDS, RATE, WINDOW_MS, check_audio
else:
    from contact_tracking import color_candidates, find_hits, link_balls, locate, model_detector
    from hit_audio import AUDIO_FIELDS, RATE, WINDOW_MS, check_audio


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def load_pose(path, video, hand):
    rows = read_csv(path)
    if not rows or any(int(r['frame_idx']) != i for i, r in enumerate(rows, 1)):
        raise ValueError('需要从第 1 帧开始、逐帧连续的 raw_keypoints.csv')
    if any(Path(r['video']).name != video.name for r in rows) or len({r['video'] for r in rows}) != 1:
        raise ValueError('关键点 CSV 与视频名不匹配')
    key = hand + '_wrist'
    wrists = np.full((len(rows), 2), np.nan)
    for i, row in enumerate(rows):
        if all(row[k] == '1' for k in ('target_locked', 'pose_valid', key + '_valid')):
            wrists[i] = float(row[key + '_x']), float(row[key + '_y'])
    return rows, wrists


def scan(video, rows, wrists, detector, diameter):
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError('视频打不开或帧率无效')
        balls, rackets, times = [], [], []
        previous = None
        for i, wrist in enumerate(wrists):
            ok, image = cap.read()
            if not ok:
                raise ValueError(f'第 {i+1} 帧解码失败，请确认 CSV 与视频一致')
            times.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
            if i == 0:
                diameter = diameter or image.shape[0] / 49
            if i and rows[i]['target_id'] != rows[i-1]['target_id']:
                previous = None
            found, previous = locate(image, wrist, diameter, detector, previous)
            balls.append(found)
            rackets.append(previous)
    finally:
        cap.release()
    times = np.asarray(times)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        print('解码时间戳不可用，按平均帧率估计时间')
        times = np.arange(len(rows)) / fps
    times -= times[0]
    # 不跨人物切换拼接轨迹。
    cuts = [0] + [i for i in range(1, len(rows)) if rows[i]['target_id'] != rows[i-1]['target_id']] + [len(rows)]
    tracks = []
    for start, end in zip(cuts, cuts[1:]):
        for track in link_balls(balls[start:end], diameter, fps):
            tracks.append([(i + start, obj) for i, obj in track])
    return times, fps, diameter, tracks, rackets


def export_tracks(out, times, tracks, rackets):
    def points():
        for i, obj in enumerate(rackets):
            yield point(i, 'racket', '', obj)
        for n, track in enumerate(tracks, 1):
            for i, obj in track:
                yield point(i, 'ball', n, obj)

    def point(i, kind, n, obj):
        row = dict(frame_idx=i+1, time_s=round(times[i], 6), kind=kind, track_id=n)
        if obj:
            row.update(x=round(obj.x, 2), y=round(obj.y, 2), size_px=round(obj.size, 2))
        return row
    write_csv(out / 'tracks.csv', ['frame_idx', 'time_s', 'kind', 'track_id', 'x', 'y', 'size_px'], points())


def make_events(hits, times, video, strokes):
    events = []
    for n, hit in enumerate(hits, 1):
        i = hit['index']
        event = dict(hit, video=video.name, event=n, frame_idx=i+1, time_s=round(times[i], 6), status='candidate')
        if strokes:
            nearest = min(strokes, key=lambda s: abs(times[int(s['T3'])] - times[i]))
            t3 = int(nearest['T3'])  # swing_phases 的 T3 是从 0 开始的数组下标
            if abs(times[t3] - times[i]) <= 0.25:
                event.update(stroke=nearest['stroke'], wrist_peak_frame=t3+1,
                             after_peak_ms=round(1000 * (times[i] - times[t3]), 2))
        events.append(event)
    return events


def confirmed_events(review, video, times):
    events, seen = [], set()
    for row in read_csv(review):
        if row['video'] != video.name or row['status'] not in ('candidate', 'confirmed', 'rejected'):
            raise ValueError('请检查复核表的 video、status')
        if row['status'] != 'confirmed':
            continue
        f = int(row['frame_idx'])
        if not 1 <= f <= len(times) or f in seen:
            raise ValueError(f'复核帧号越界或重复：{f}')
        seen.add(f)
        events.append(dict(frame_idx=f, status='confirmed', event=row['event'], time_s=round(times[f-1], 6)))
    if not events or len({e['event'] for e in events}) != len(events):
        raise ValueError('请填写至少一个 confirmed 事件，事件编号需唯一')
    return events


def aligned_rows(events, rows, times, before, after):
    for e in events:
        i = e['frame_idx'] - 1
        start = np.searchsorted(times, times[i] - before - 1e-9)
        end = np.searchsorted(times, times[i] + after + 1e-9, side='right')
        for j in range(start, end):
            yield dict(rows[j], event=e['event'], status=e['status'], contact_frame=i+1,
                       relative_frame=j-i, relative_ms=round(1000 * (times[j] - times[i]), 3))


def preview(video, out, events, wrists, tracks, rackets, diameter, fps, clips):
    """每次固定裁剪中心；顺序解码以和骨架逐帧一致。预览只供本地核验。"""
    need = {}
    step = max(1, round(0.0125 * fps))
    radius = max(2 * step, round(0.12 * fps)) if clips else 2 * step
    for e in events:
        i = e['frame_idx'] - 1
        for j in range(max(0, i-radius), min(len(wrists), i+radius+1)):
            if clips or (j - i) % step == 0:
                need.setdefault(j, []).append(e)
    if not need:
        return
    ball_points = [dict(t) for t in tracks]
    side = max(48, round(13 * diameter))
    tiles, writers = {}, {}
    cap = cv2.VideoCapture(str(video))
    try:
        for j in range(max(need)+1):
            if not cap.grab():
                raise ValueError(f'复核画面解码失败：第 {j+1} 帧')
            if j not in need:
                continue
            ok, image = cap.retrieve()
            if not ok:
                raise ValueError(f'复核画面读取失败：第 {j+1} 帧')
            for e in need[j]:
                i = e['frame_idx'] - 1
                track = ball_points[e['track_id']-1]
                center = track[i].xy
                crop = cv2.getRectSubPix(image, (side, side), tuple(center.astype(float)))
                tile = cv2.resize(crop, (288, 288))

                def pixel(xy):
                    return tuple(np.rint((xy - center) * 288 / side + 144).astype(int))

                if np.isfinite(wrists[j]).all():
                    cv2.drawMarker(tile, pixel(wrists[j]), (255, 180, 0), cv2.MARKER_CROSS, 12, 2)
                if rackets[j]:
                    cv2.drawMarker(tile, pixel(rackets[j].xy), (220, 80, 250), cv2.MARKER_TILTED_CROSS, 14, 2)
                if j in track:
                    cv2.circle(tile, pixel(track[j].xy), 16, (0, 235, 255), 2, cv2.LINE_AA)
                cv2.rectangle(tile, (0, 0), (287, 25), (32, 35, 44), -1)
                cv2.putText(tile, f"#{e['event']}   f{j+1}   {j-i:+d}", (10, 18), 0, .53, (255, 255, 255), 1, cv2.LINE_AA)
                if j == i:
                    cv2.rectangle(tile, (1, 1), (286, 286), (70, 235, 130), 3)
                if (j-i) in (-2*step, -step, 0, step, 2*step):
                    tiles[i, j-i] = tile
                if clips:
                    if i not in writers:
                        path = out / f"candidate_{e['event']:03d}.mp4"
                        writers[i] = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), min(30, fps), (288, 288))
                        if not writers[i].isOpened():
                            raise ValueError(f'无法写入 {path}')
                    writers[i].write(tile)
    finally:
        cap.release()
        for writer in writers.values():
            writer.release()
    empty = np.zeros((288, 288, 3), np.uint8)
    for n in range(0, len(events), 6):
        lines = [np.hstack([tiles.get((e['index'], d * step), empty) for d in range(-2, 3)]) for e in events[n:n+6]]
        if not cv2.imwrite(str(out / f'review_{n//6+1}.jpg'), np.vstack(lines)):
            raise ValueError('复核图写入失败')


def audio_player(samples):
    """原速试听只包含本次候选附近的音频，不改变时间轴。"""
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as wav:
        wav.setparams((1, 2, RATE, 0, 'NONE', ''))
        wav.writeframes((np.clip(samples, -1, 1) * 32767).astype('<i2').tobytes())
    data = base64.b64encode(buffer.getvalue()).decode('ascii')
    return f'<audio controls preload="none" src="data:audio/wav;base64,{data}"></audio>'


def review_page(out, video, events, summary, snippets, clips):
    """离线对照复核图、视觉帧号与声音证据，人工修改仍只写入 review.csv。"""
    source = summary['source']
    offset = summary['offset_ms']
    if offset is None:
        message = dict(no_candidates='没有视觉候选', disabled='已关闭声音核对',
                       insufficient='清晰声峰不足 4 个，未估计偏移', unstable='声音偏移分散，未采用统一偏移',
                       unavailable='音轨不可用，保留视觉候选').get(source, source)
    else:
        how = '本片估计' if source == 'auto' else '手动指定'
        message = f"{how}的声音偏移 {offset:+.3f} ms · 核对容差 ±{summary['tolerance_ms']:.2f} ms"
    audio_labels = dict(matched='声音吻合', mismatch='声音错开', ambiguous='多个可能声峰',
                        weak='声峰不明显', uncalibrated='声音偏移未定', missing='时间窗缺音频',
                        disabled='未查声音', unavailable='音轨不可用')
    distance_labels = dict(approach_depart='先近后远', missing='球与拍面同帧数据不足', unclear='距离变化不明显')
    consistent = sum(e['audio_status'] == 'matched' and e['proximity_status'] == 'approach_depart'
                     for e in events)
    page = ['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>击球候选复核</title><style>
*{box-sizing:border-box}body{margin:28px auto;max-width:1020px;padding:0 16px;background:#f5f7f3;
color:#163d38;font:15px/1.6 system-ui,sans-serif;overflow-wrap:anywhere}
h1{margin:4px 0;font-size:26px}h2{margin:0;font-size:18px}a{color:#14675e}
article{margin:16px 0;background:white;padding:16px;border:1px solid #d1ded9;border-radius:14px}
.line{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
.strip{display:block;margin:12px 0;aspect-ratio:5;background-size:100% auto;border-radius:6px}
strong{color:#90511a}article.agree strong{color:#136558}audio{max-width:100%;height:34px}
#filter:checked~article.agree{display:none}small{color:#4f6662}
</style>''',
            f'<small>{escape(video.name)}　/　单机侧拍</small><h1>击球候选复核</h1>',
            f'<b>{len(events)} 个球路转折　·　{consistent} 个同时符合距离变化与声音时序</b>',
            f'<p>{message}<br>绿框为视觉候选，黄圈为球，紫叉为拍面中心。残差为正表示校正后声音偏晚。</p>',
            '<p>声峰可能来自球台或其他球员。请在 <a href="review.csv">review.csv</a> 中核对帧号并标记 confirmed 或 rejected。'
            '此页保留检测时的结果。 <a href="candidates.csv">查看检测数据</a></p>',
            f'<input type="checkbox" id="filter"><label for="filter">只看证据不全或不一致的候选（{len(events)-consistent}）</label>']
    for n, e in enumerate(events):
        agree = e['audio_status'] == 'matched' and e['proximity_status'] == 'approach_depart'
        photo = f'review_{n//6+1}.jpg'
        rows_in_photo = min(6, len(events) - n // 6 * 6)
        y_pct = 100 * (n % 6) / max(1, rows_in_photo - 1)
        event = e['event']
        page.append(f"""<article class="{'agree' if agree else 'check'}"><div class="line">
<h2>#{event:02d}　帧 {e['frame_idx']}　·　{e['time_s']:.4f} s</h2>
<strong>转折 {e['turn_deg']}°　·　{distance_labels[e['proximity_status']]}　·　{audio_labels[e['audio_status']]}</strong></div>
<a class="strip" aria-label="打开复核图" href="{photo}" style="background-image:url({photo});background-position:0 {y_pct}%"></a>""")
        details = []
        if 'audio_delay_ms' in e:
            details.append(f"声峰相对转折 {e['audio_delay_ms']:+.2f} ms")
        if 'audio_residual_ms' in e:
            details.append(f"校正后 {e['audio_residual_ms']:+.2f} ms")
        if 'after_peak_ms' in e:
            details.append(f"转折相对 T3 {e['after_peak_ms']:+.2f} ms")
        if clips:
            details.append(f'<a href="candidate_{event:03d}.mp4">无声慢放</a>')
        page.append('<div class="line"><span>' + ' · '.join(details) + '</span>')
        if event in snippets:
            page.append('<span class="line">原速试听 ' + audio_player(snippets[event]) + '</span>')
        page.append('</div></article>')
    with (out / 'review.html').open('x', encoding='utf-8') as f:
        f.write('\n'.join(page) + '</html>')


def run(a):
    rows, wrists = load_pose(a.csv, a.video, a.hand)
    if a.max_frames:
        rows, wrists = rows[:a.max_frames], wrists[:a.max_frames]
    out = a.outdir
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('请选择新的输出目录，保留已有结果和人工复核记录')
    if a.review:
        # 用检测时保存的时间轴，改帧后无需重新解码视频。
        times = np.array([float(r['time_s']) for r in read_csv(a.review.parent / 'timeline.csv')])
        if not 0 < len(times) <= len(rows) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError('复核时间轴与关键点不匹配')
        rows = rows[:len(times)]
        events = confirmed_events(a.review, a.video, times)
        out.mkdir(parents=True, exist_ok=True)
        name = 'aligned_confirmed.csv'
    else:
        detector = model_detector(a.weights) if a.weights else color_candidates
        times, fps, diameter, tracks, rackets = scan(a.video, rows, wrists, detector, a.ball_px)
        hits = find_hits(tracks, rackets, wrists, fps, diameter, a.min_interval_s)
        strokes = []
        if a.strokes:
            strokes = [s for s in read_csv(a.strokes) if s['clip'] == (a.label or a.video.stem) and 0 <= int(s['T3']) < len(times)]
            if not strokes:
                print('没有匹配的 T3，请检查 --label 和分析范围')
        events = make_events(hits, times, a.video, strokes)
        summary, snippets = check_audio(a.video, events, fps, enabled=not getattr(a, 'no_audio', False),
                                        offset_ms=getattr(a, 'audio_offset_ms', None),
                                        tolerance_ms=getattr(a, 'audio_tolerance_ms', None), clips=a.clips)
        out.mkdir(parents=True, exist_ok=True)
        export_tracks(out, times, tracks, rackets)
        write_csv(out / 'timeline.csv', ['frame_idx', 'time_s'],
                  (dict(frame_idx=i+1, time_s=round(t, 8)) for i, t in enumerate(times)))
        write_csv(out / 'candidates.csv', ['video', 'event', 'status', 'frame_idx', 'time_s', 'track_id',
                  'racket_frame', 'distance_px', 'turn_deg', 'fit_error_px', 'stroke', 'wrist_peak_frame',
                  'after_peak_ms', 'proximity_status', *AUDIO_FIELDS], events)
        with (out / 'audio_summary.json').open('x', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False, allow_nan=False)
        write_csv(out / 'review.csv', ['video', 'event', 'status', 'frame_idx'], events)
        print(f'{len(rows)} 帧，{fps:.3f} fps，球径设置 {diameter:.1f} px，{len(tracks)} 条候选轨迹，{len(events)} 次疑似击球')
        if summary['offset_ms'] is None:
            print("未校正声音偏移，保留视觉候选。", summary.get('reason', summary['source']))
        else:
            print(f"声音偏移 {summary['offset_ms']:+.3f} ms，"
                  f"时间吻合 {summary['counts'].get('matched', 0)}/{len(events)}")
        preview(a.video, out, events, wrists, tracks, rackets, diameter, fps, a.clips)
        review_page(out, a.video, events, summary, snippets, a.clips)
        print('复核页 →', out / 'review.html')
        name = 'aligned_candidates.csv'
    fields = ['event', 'status', 'contact_frame', 'relative_frame', 'relative_ms', *rows[0]]
    write_csv(out / name, fields, aligned_rows(events, rows, times, a.before, a.after))
    print(f'对齐 {len(events)} 次 → {out / name}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv', type=Path, help='mediapipe_main 输出的 raw_keypoints.csv')
    p.add_argument('--video', required=True, type=Path)
    p.add_argument('--outdir', required=True, type=Path)
    p.add_argument('--hand', choices=['right', 'left'], default='right')
    p.add_argument('--ball-px', type=float, help='击球附近的球直径，默认画面高度 / 49')
    p.add_argument('--max-frames', type=int)
    p.add_argument('--weights', type=Path, help='可选：本地专用 YOLO 检测权重')
    p.add_argument('--strokes', type=Path, help='可选：swing_phases 输出的 strokes.csv')
    p.add_argument('--label', help='strokes.csv 中的 clip 名，默认视频文件名去掉扩展名')
    p.add_argument('--min-interval-s', type=float, default=0.35)
    p.add_argument('--before', type=float, default=0.4, help='对齐窗口前段秒数')
    p.add_argument('--after', type=float, default=0.3, help='对齐窗口后段秒数')
    p.add_argument('--clips', action='store_true', help='导出局部慢放，并在复核页加入原速试听')
    p.add_argument('--no-audio', action='store_true', help='跳过默认的原片击球声核对')
    p.add_argument('--audio-offset-ms', type=float, help='手动指定声峰时间减画面时间（ms），默认按本片估计')
    p.add_argument('--audio-tolerance-ms', type=float, help='偏移校正后的容差，默认一帧且最多 10 ms')
    p.add_argument('--review', type=Path, help='单独按复核表中的 confirmed 帧重新对齐')
    a = p.parse_args()
    if a.audio_offset_ms is not None and not np.isfinite(a.audio_offset_ms):
        p.error('声音偏移必须为有限数')
    if a.audio_tolerance_ms is not None and not 0 < a.audio_tolerance_ms < WINDOW_MS:
        p.error(f'声音容差必须大于 0 且小于 {WINDOW_MS} ms')
    if (a.no_audio or a.review) and (a.audio_offset_ms is not None or a.audio_tolerance_ms is not None):
        p.error('跳过声音或按人工复核表对齐时不能指定声音偏移和容差')
    for value in (a.before, a.after, a.min_interval_s, a.ball_px, a.max_frames):
        if value is not None and (not np.isfinite(value) or value <= 0):
            p.error('时长、球径、帧数需为有限正数')
    try:
        run(a)
    except (OSError, KeyError, ValueError, cv2.error) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()

"""单机原片中的短促声音。只核对已有视觉候选，不修改帧号或人工决定。"""
from collections import Counter
import json
import subprocess

import numpy as np
from scipy.signal import butter, sosfilt


RATE = 48000
SAMPLES_MS = RATE // 1000
WINDOW_MS = 100
PADDING_MS = 160  # 多读一段，供滤波器起振和原速试听
HIGH_PASS = butter(3, 1500, fs=RATE, btype='highpass', output='sos')
MIN_CONTRAST_DB = 10
MIN_GAP_DB = 3
MIN_PEAKS = 4
AUDIO_FIELDS = ['audio_status', 'audio_peak_s', 'audio_delay_ms', 'audio_offset_ms',
                'audio_residual_ms', 'audio_contrast_db']


def audio_windows(video, centers_ms):
    """以第一帧画面为零，顺序解码单声道音频，只保留各候选附近的样本。"""
    probe = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type,start_time',
                            '-of', 'json', str(video)], check=True, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE)
    streams = json.loads(probe.stdout)['streams']
    if not any(s['codec_type'] == 'audio' for s in streams):
        raise ValueError('原片没有音轨')
    start = next((s.get('start_time') for s in streams if s['codec_type'] == 'video'), None)
    if start in (None, 'N/A') or not np.isfinite(float(start)):
        raise ValueError('无法确定画面起始时间')
    # 保留音视频流的相对起点。音频晚于画面时补静音，早于画面时截去开头。
    bounds = [(max(0, round(t) - PADDING_MS), max(0, round(t) + PADDING_MS)) for t in centers_ms]
    end = max(b for _, b in bounds)
    if end == 0:
        raise ValueError('搜索区间在原片之前')
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-copyts', '-i', str(video),
           '-map', '0:a:0', '-ac', '1', '-af',
           f'asetpts=PTS-({float(start)})/TB,aresample={RATE}:async=1:first_pts=0',
           '-t', str(end / 1000), '-f', 'f32le', 'pipe:1']
    windows = [bytearray() for _ in bounds]
    stride = SAMPLES_MS * 4
    pos = 0
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        while chunk := proc.stdout.read(1000 * stride):
            for window, (a, b) in zip(windows, bounds):
                lo, hi = max(0, a * stride - pos), min(len(chunk), b * stride - pos)
                if lo < hi:
                    window.extend(chunk[lo:hi])
            pos += len(chunk)
        if proc.wait() or not pos:
            raise ValueError('FFmpeg 无法解码原片音轨')
    return [(a, np.frombuffer(data, dtype='<f4')) for (a, _), data in zip(bounds, windows)]


def measure_peak(start_ms, samples, center_ms, visual_ms):
    """每毫秒的高频 RMS。过弱、强度相近的多个冲击均不用于估计偏移。"""
    n = len(samples) // SAMPLES_MS
    if not n or not np.isfinite(samples).all():
        return dict(audio_status='missing')
    filtered = sosfilt(HIGH_PASS, samples[:n * SAMPLES_MS]).reshape(n, SAMPLES_MS)
    levels = np.sqrt(np.mean(filtered ** 2, axis=1))
    grid = start_ms + np.arange(n) + 0.5
    mask = np.abs(grid - center_ms) <= WINDOW_MS
    grid, levels = grid[mask], levels[mask]
    if not len(grid):
        return dict(audio_status='missing')
    i = int(np.argmax(levels))
    peak = levels[i]
    if peak < 1e-5:
        return dict(audio_status='weak')
    contrast = 20 * np.log10(peak / max(np.median(levels), 1e-6))
    rival = levels[np.abs(grid - grid[i]) >= 15].max(initial=0.)
    if contrast < MIN_CONTRAST_DB:
        return dict(audio_status='weak', audio_contrast_db=round(float(contrast), 2))
    status = 'ambiguous' if rival > peak * 10 ** (-MIN_GAP_DB / 20) else 'clear'
    return dict(audio_status=status, audio_peak_s=float(grid[i] / 1000),
                audio_delay_ms=round(float(grid[i] - visual_ms), 3),
                audio_contrast_db=round(float(contrast), 2))


def match_peaks(events, tolerance_ms, offset_ms=None):
    """正偏移表示声音较晚。只有本片多个独立峰一致时才采用自动偏移。"""
    peaks = Counter(e['audio_peak_s'] for e in events if e['audio_status'] == 'clear')
    for e in events:
        if e['audio_status'] == 'clear' and peaks[e['audio_peak_s']] > 1:
            e['audio_status'] = 'ambiguous'
    clear = [e for e in events if e['audio_status'] == 'clear']
    source = 'manual'
    if offset_ms is None:
        source = 'insufficient'
        if len(clear) >= MIN_PEAKS:
            delays = np.array([e['audio_delay_ms'] for e in clear])
            median = float(np.median(delays))
            if (np.abs(delays - median) <= tolerance_ms).sum() * 3 >= 2 * len(clear):
                source, offset_ms = 'auto', median
            else:
                source = 'unstable'
    for e in events:
        if offset_ms is not None:
            e['audio_offset_ms'] = offset_ms
        if e['audio_status'] != 'clear':
            continue
        if offset_ms is None:
            e['audio_status'] = 'uncalibrated'
        else:
            residual = e['audio_delay_ms'] - offset_ms
            e['audio_residual_ms'] = round(residual, 4)
            e['audio_status'] = 'matched' if abs(residual) <= tolerance_ms else 'mismatch'
    return dict(source=source, offset_ms=offset_ms, clear_peaks=len(clear))


def check_audio(video, events, fps, *, enabled=True, offset_ms=None, tolerance_ms=None, clips=False):
    """给候选添加音频证据，返回本片汇总及可选的原速试听样本。"""
    if tolerance_ms is None:
        tolerance_ms = min(10., 1000 / fps)
    summary = dict(tolerance_ms=tolerance_ms, search_radius_ms=WINDOW_MS, offset_ms=None)
    snippets = {}
    if not events or not enabled:
        summary['source'] = 'disabled' if not enabled else 'no_candidates'
        for e in events:
            e['audio_status'] = 'disabled'
    else:
        visual = [e['time_s'] * 1000 for e in events]
        centers = [t + (offset_ms or 0.) for t in visual]
        try:
            windows = audio_windows(video, centers)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            summary.update(source='unavailable', reason=str(exc))
            for e in events:
                e['audio_status'] = 'unavailable'
        else:
            for e, t, center, (start, samples) in zip(events, visual, centers, windows):
                e.update(measure_peak(start, samples, center, t))
                if clips and len(samples):
                    snippets[e['event']] = samples
            summary.update(match_peaks(events, tolerance_ms, offset_ms))
    summary['counts'] = dict(Counter(e['audio_status'] for e in events))
    return summary, snippets

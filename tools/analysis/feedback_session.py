"""读取场次配置，逐段复用完整姿态缓存。路径以项目根目录为准。"""
import json
import re
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
from feedback_analysis import ROOT, analyse


def read_config(path, pid):
    cfg = json.loads(path.read_text(encoding='utf-8-sig'))
    date.fromisoformat(cfg['date'])
    refs = cfg['references']
    if len(refs) != 2 or len(set([pid, *refs])) != 3:
        raise ValueError('需要两名不同于本人的参考对象')
    videos = set()
    for name in [pid, *refs]:
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,24}', name) or name not in cfg['players']:
            raise ValueError(f'未配置或无效编号：{name}')
        player = cfg['players'][name]
        if player['hand'] not in ('left', 'right') or len(player['blocks']) != 2:
            raise ValueError(f'{name} 需要注明持拍手和两段视频')
        for block in player['blocks']:
            video = (ROOT / cfg['video_dir'] / block['video']).resolve()
            if video in videos:
                raise ValueError(f'重复的原片：{video}')
            videos.add(video)
            start, end = block['window']
            if not 0 <= start < end or not np.isfinite(end):
                raise ValueError(f'{name} 时段应为起止秒数')
    player = cfg['players'][pid]
    if len(player['success']) != 2 or len(player['trials']) != 2 or any(
            type(s) is not int or type(n) is not int or not 0 <= s <= n or n == 0
            for s, n in zip(player['success'], player['trials'])):
        raise ValueError('请核对两组的成功球数和有效球数')
    return cfg


def prepare(cfg, config_path, pid, paths=None, refpaths=None):
    def process(name, number, override):
        player = cfg['players'][name]
        block = player['blocks'][number]
        label = f'{name}_B{number+1:02d}'
        video = (ROOT / cfg['video_dir'] / block['video']).resolve()
        dest = config_path.parent / 'pose_final' / label
        csv_path = override or dest / 'raw_keypoints.csv'
        meta = csv_path.with_name('sampling.json')
        if not override and not dest.exists():
            from extract_feedback_pose import extract
            print(f'提取 {label}：{video.name}', flush=True)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                staging = Path(tmp) / label
                extract(video, staging, roi=cfg['roi'])
                staging.rename(dest)
        else:
            print(f'读取缓存 {label}：{csv_path}')
        if not meta.is_file() or not csv_path.is_file():
            raise ValueError(f'{label} 缓存不完整，请检查或移走 {csv_path.parent}')
        data = json.loads(meta.read_text())
        if (ROOT / data['video']).resolve() != video or data['roi'] != cfg['roi'] or data['stride'] != 4:
            raise ValueError(f'{label} 缓存与视频、裁剪区或采样间隔不符，请使用新的场次目录')
        if video.exists() and video.stat().st_mtime_ns > meta.stat().st_mtime_ns:
            raise ValueError(f'{label} 视频比缓存新，请核对原片后重建缓存')
        info = analyse(csv_path, window=block['window'], hand=player['hand'],
                       group='person' if name == pid else 'reference')
        rows = info['rows']
        if (len(rows) != data['frames'] or len(rows) != (data['source_frames']+3)//4 or
                any(int(row['source_frame_idx']) != idx*4+1 or row['video'] != data['video']
                    for idx, row in enumerate(rows))):
            raise ValueError(f'{label} 缓存中的原片或帧号不连续，请重新提取')
        info['label'] = label
        count = len(info['strokes'])
        print(f'{label}：{count} 个腕速峰候选')
        if not count:
            raise ValueError(f'{label} 无可用候选，请检查时段、持拍手和裁剪区域')
        if name == pid and count != player['trials'][number]:
            print(f"注意：{label} 纸面 {player['trials'][number]} 球，请复核候选；两者分开统计。")
        return info

    person = [process(pid, k, paths[k] if paths else None) for k in range(2)]
    refs = [process(name, k, refpaths[2*j+k] if refpaths else None)
            for j, name in enumerate(cfg['references']) for k in range(2)]
    return person, refs

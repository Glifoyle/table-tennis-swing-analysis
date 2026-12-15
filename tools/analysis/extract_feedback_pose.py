"""固定机位反馈视频的抽样姿态提取，保留原片帧号与时间戳。"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from person_processor import KEYPOINT_CSV_FIELDS, TRACKED_LANDMARKS, make_empty_keypoint_row

ROI = (350, 30, 1150, 1050)
STRIDE = 4


def extract(video, out, limit=None, roi=ROI):
    out.mkdir(parents=True, exist_ok=True)
    dest = out / 'raw_keypoints.csv'
    if dest.exists():
        raise ValueError(f'输出已存在：{dest}')
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or not 230 < fps < 250:
        raise ValueError('需要约 240 fps 的原片')
    x, y, w, h = roi
    if min(x, y) < 0 or min(w, h) <= 0 or x+w > cap.get(3) or y+h > cap.get(4):
        cap.release()
        raise ValueError('裁剪区域超出原片，请调整 roi')
    scale = 690 / max(w, h)
    pose = mp.solutions.pose.Pose(model_complexity=1, smooth_landmarks=False,
                                 min_detection_confidence=.7, min_tracking_confidence=.7)
    enum = mp.solutions.pose.PoseLandmark
    count = 0
    try:
        with dest.open('x', newline='', encoding='utf-8-sig') as stream:
            fields = [*KEYPOINT_CSV_FIELDS, 'source_frame_idx', 'time_s']
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            # 顺序解码，只处理每四帧的第一帧，直接使用解码器时间戳。
            for source_index in range(total):
                if not cap.grab():
                    raise RuntimeError(f'原片第 {source_index+1} 帧解码失败')
                if source_index % STRIDE:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    raise RuntimeError(f'原片第 {source_index+1} 帧读取失败')
                crop = frame[y:y+h, x:x+w]
                image = cv2.resize(crop, (round(w*scale), round(h*scale)))
                result = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                row = make_empty_keypoint_row(str(video), count+1, target_id=1, target_locked=True)
                row.update(source_frame_idx=source_index+1, time_s=cap.get(cv2.CAP_PROP_POS_MSEC)/1000)
                if result.pose_landmarks:
                    row['pose_valid'] = 1
                    for name, landmark in TRACKED_LANDMARKS.items():
                        lm = result.pose_landmarks.landmark[getattr(enum, landmark).value]
                        valid = lm.visibility >= .5 and 0 <= lm.x < 1 and 0 <= lm.y < 1
                        row[name+'_x'] = x+lm.x*w if valid else 'nan'
                        row[name+'_y'] = y+lm.y*h if valid else 'nan'
                        row[name+'_visibility'] = lm.visibility
                        row[name+'_valid'] = int(valid)
                writer.writerow(row)
                count += 1
                if count % 600 == 0:
                    print(f'{video.name}: {count}/{int(np.ceil(total/4))}', flush=True)
                if limit and count >= limit:
                    break
    finally:
        pose.close()
        cap.release()
    (out/'sampling.json').write_text(json.dumps(dict(video=str(video), source_fps=fps,
        stride=STRIDE, frames=count, source_frames=total, roi=roi,
        model='MediaPipe Pose full, complexity=1, internal smoothing off',
        timing='逐帧解码时间戳；source_frame_idx 从 1 开始'), ensure_ascii=False, indent=2))
    print(f'完成 {video.name}: {count}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('video', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--max-frames', type=int)
    a = p.parse_args()
    extract(a.video, a.out, a.max_frames)


if __name__ == '__main__':
    main()

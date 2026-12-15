"""不依赖被试数据的击球识别回归测试。"""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from tools.analysis import hit_audio, hit_events as cli
from tools.analysis.contact_tracking import Object, find_hits, link_balls


class ContactTests(unittest.TestCase):
    def setUp(self):
        self.wrists = np.tile([42., 72.], (21, 1))
        self.rackets = [Object(90, 72, 60, 1)] * 21
        self.track = [(i, Object(100 + abs(i - 10) * 5, 72, 16, 1)) for i in range(21)]

    def hits(self, track):
        return find_hits([track], self.rackets, self.wrists, 240, 16, .35)

    def test_turn_and_frame_conventions(self):
        hits = self.hits(self.track)
        self.assertEqual([h['index'] for h in hits], [10])
        self.assertEqual(hits[0]['proximity_status'], 'approach_depart')
        e = cli.make_events(hits, np.arange(21) / 240, Path('x.mov'), [{'T3': '7', 'stroke': '3'}])[0]
        self.assertEqual((e['frame_idx'], e['racket_frame'], e['wrist_peak_frame'], e['after_peak_ms']), (11, 11, 8, 12.5))

    def test_proximity_requires_both_sides_and_same_frame(self):
        self.rackets = [Object(ball.x - 10, 72, 60, 1) for _, ball in self.track]
        self.assertEqual(self.hits(self.track)[0]['proximity_status'], 'unclear')
        self.rackets[11:] = [None] * 10
        self.assertEqual(self.hits(self.track)[0]['proximity_status'], 'missing')

    def test_straight_pass_distant_turn_and_missing_racket(self):
        straight = [(i, Object(50 + i * 5, 72, 16, 1)) for i in range(21)]
        self.assertFalse(self.hits(straight))
        self.rackets = [Object(10, 72, 60, 1)] * 21
        self.assertFalse(self.hits(self.track))
        self.rackets = [None] * 21
        self.assertFalse(self.hits(self.track))

    def test_short_gap_static_and_long_gap(self):
        fixed = Object(25, 35, 16, 1)
        detections = [[fixed, b] if i != 6 else [fixed] for i, b in self.track]
        tracks = link_balls(detections, 16, 240)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(self.hits(tracks[0])[0]['index'], 10)
        detections[7:14] = [[] for _ in range(7)]
        self.assertEqual(len(link_balls(detections, 16, 240)), 2)

    def test_alignment_uses_timestamps_and_clips_to_data(self):
        times = np.array([0., .01, .022, .038, .05])
        events = [dict(frame_idx=2, event=1, status='confirmed')]
        rows = [dict(frame_idx=i+1) for i in range(5)]
        out = list(cli.aligned_rows(events, rows, times, .1, .025))
        self.assertEqual([r['relative_ms'] for r in out], [-10., 0., 12.])
        self.assertEqual([r['frame_idx'] for r in out], [1, 2, 3])

    def test_video_detection_and_review(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            video = root / 'x.avi'
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 120, (240, 160))
            self.assertTrue(writer.isOpened())
            for _, b in self.track:
                image = np.full((160, 240, 3), 130, np.uint8)
                cv2.ellipse(image, (85, 72), (9, 30), 0, 0, 360, (15, 15, 15), -1)
                cv2.circle(image, (b.x, b.y), 8, (250, 250, 250), -1)
                writer.write(image)
            writer.release()
            rows = [dict(frame_idx=i+1, video=video.name, target_id=1, pose_valid=1, target_locked=1,
                         left_wrist_valid=1, left_wrist_x=34, left_wrist_y=72) for i in range(21)]
            csv_path = root / 'raw_keypoints.csv'
            cli.write_csv(csv_path, list(rows[0]), rows)
            out = root / 'run'
            args = cli.argparse.Namespace(csv=csv_path, video=video, hand='left', outdir=out, review=None,
                                          weights=None, max_frames=None, ball_px=16, min_interval_s=.35,
                                          strokes=None, before=.1, after=.1, clips=False)
            cli.run(args)
            self.assertTrue((out / 'review_1.jpg').is_file())
            self.assertTrue((out / 'review.html').is_file())
            self.assertEqual(cli.read_csv(out / 'candidates.csv')[0]['audio_status'], 'unavailable')
            review = cli.read_csv(out / 'review.csv')
            self.assertEqual([(r['frame_idx'], r['status']) for r in review], [('11', 'candidate')])
            with self.assertRaises(ValueError):
                cli.run(args)  # 禁止覆盖复核表
            args.review = out / 'manual.csv'
            review += [dict(review[0], event=2, frame_idx=12, status='confirmed'),
                       dict(review[0], event=3, frame_idx=13, status='rejected')]
            cli.write_csv(args.review, list(review[0]), review)
            args.outdir = root / 'accepted'
            with patch.object(cli, 'check_audio', side_effect=AssertionError('不应重跑音频')):
                cli.run(args)
            aligned = cli.read_csv(args.outdir / 'aligned_confirmed.csv')
            self.assertEqual({r['event'] for r in aligned}, {'2'})
            self.assertEqual([r['frame_idx'] for r in aligned if float(r['relative_ms']) == 0], ['12'])


class AudioTests(unittest.TestCase):
    def burst(self, *peaks):
        samples = np.zeros(320 * 48, dtype=np.float32)
        for ms in peaks:
            samples[ms*48:(ms+1)*48] = .6 * np.sin(2 * np.pi * np.arange(48) / 8)
        return samples

    def test_visual_time_is_preserved_with_one_outlier(self):
        events = [dict(time_s=i+.16, status='candidate', frame_idx=i*240+39, event=i+1) for i in range(5)]
        windows = [(i*1000, self.burst(160+delta)) for i, delta in enumerate([32, 31, 30, 31, -43])]
        with patch.object(hit_audio, 'audio_windows', return_value=windows):
            report, snippets = hit_audio.check_audio('test.mov', events, 240, clips=True)
        self.assertEqual(report['offset_ms'], 31.5)
        self.assertEqual(report['counts'], {'matched': 4, 'mismatch': 1})
        self.assertEqual(events[-1]['audio_residual_ms'], -74.)
        self.assertEqual(events[-1]['frame_idx'], 999)
        self.assertEqual(events[-1]['time_s'], 4.16)
        self.assertTrue(all(e['status'] == 'candidate' for e in events))
        self.assertEqual(len(snippets), 5)

    def test_quiet_noise_and_competing_sounds(self):
        noise = np.random.default_rng(42).normal(0, .01, 320 * 48)
        for samples in (self.burst(), noise):
            self.assertEqual(hit_audio.measure_peak(0, samples, 160, 160)['audio_status'], 'weak')
        r = hit_audio.measure_peak(0, self.burst(136, 185), 160, 160)
        self.assertEqual(r['audio_status'], 'ambiguous')
        self.assertEqual(hit_audio.measure_peak(0, noise, 500, 500)['audio_status'], 'missing')

    def test_uncalibrated_and_duplicate_peaks(self):
        for delays, source in [([7, 7, 7], 'insufficient'), ([-51, 27, 50, 62, 28], 'unstable')]:
            events = [dict(audio_status='clear', audio_delay_ms=d, audio_peak_s=i+.1)
                      for i, d in enumerate(delays)]
            report = hit_audio.match_peaks(events, 5)
            self.assertEqual(report['source'], source)
            self.assertIsNone(report['offset_ms'])
            self.assertTrue(all(e['audio_status'] == 'uncalibrated' for e in events))
        events = [dict(audio_status='clear', audio_delay_ms=d, audio_peak_s=1.) for d in (1., -1.)]
        hit_audio.match_peaks(events, 5, 0.)
        self.assertTrue(all(e['audio_status'] == 'ambiguous' for e in events))

    def test_manual_negative_offset_moves_search_and_keeps_sign(self):
        events = [dict(time_s=.5, event=1)]
        with patch.object(hit_audio, 'audio_windows', return_value=[(140, self.burst(160))]) as read:
            summary, _ = hit_audio.check_audio('x', events, 240, offset_ms=-200)
        read.assert_called_once_with('x', [300.])
        self.assertEqual(summary['source'], 'manual')
        self.assertEqual(events[0]['audio_delay_ms'], -199.5)
        self.assertEqual(events[0]['audio_residual_ms'], .5)
        self.assertEqual(events[0]['audio_status'], 'matched')

    def test_optional_audio_and_no_candidates(self):
        with patch.object(hit_audio, 'audio_windows', side_effect=FileNotFoundError('ffmpeg')) as read:
            events = [dict(time_s=2.)]
            hit_audio.check_audio('x', events, 240, enabled=False)
            self.assertEqual(events[0]['audio_status'], 'disabled')
            self.assertEqual(hit_audio.check_audio('x', [], 240)[0]['source'], 'no_candidates')
            read.assert_not_called()
            report, _ = hit_audio.check_audio('x', events, 240)
            self.assertEqual(report['source'], 'unavailable')
            self.assertEqual(events[0]['audio_status'], 'unavailable')

    @unittest.skipUnless(shutil.which('ffprobe') and shutil.which('ffmpeg'), '需要 FFmpeg 和 ffprobe')
    def test_audio_stream_starts_after_picture(self):
        # 声音从画面第 250 ms 才开始，脉冲位于音轨本身的第 50 ms。
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / 'delayed.mkv'
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-n', '-f', 'lavfi',
                            '-i', 'color=c=gray:s=32x32:r=240:d=1', '-itsoffset', '0.25',
                            '-f', 'f32le', '-ar', '48000', '-ac', '1', '-i', 'pipe:0',
                            '-c:v', 'ffv1', '-c:a', 'pcm_s16le', str(video)],
                           input=self.burst(50).astype('<f4').tobytes(), check=True)
            events = [dict(time_s=.27, event=1)]
            hit_audio.check_audio(video, events, 240, offset_ms=30.)
            self.assertEqual(events[0]['audio_peak_s'], .3005)
            self.assertEqual(events[0]['audio_status'], 'matched')


if __name__ == '__main__':
    unittest.main()

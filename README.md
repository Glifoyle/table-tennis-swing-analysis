# Table Tennis Swing Analysis

**English** · [简体中文](README_zh.md) · [日本語](README_ja.md)

Compare table tennis strokes from video, track how a player's joints move, and review possible ball–racket contacts frame by frame. This research project explores how timing and movement patterns vary across strokes and how to present those differences to players.

A useful starting question is **when does the wrist reach peak speed relative to contact?** The software estimates the wrist speed peak (T3) from pose data and looks for changes in ball trajectory near the racket. Reviewers can check the two events separately and align strokes to a confirmed contact frame.

## Choose a workflow

| Goal | Input | Output |
| --- | --- | --- |
| Compare two swings visually | Two time ranges from one or two videos | Side-by-side MP4 with equal playback duration |
| Measure movement | A video with a visible player | Frame-by-frame 2D keypoints and detection coverage |
| Review contact timing (experimental) | Side-view video, matching keypoints and optional audio | Local review page, candidate frames and contact-aligned CSV after review |
| Reconstruct motion in 3D (experimental) | Calibrated, synchronized views and matching 2D points | Triangulated joint positions |
| Explore recurring patterns | Session configuration and timestamped pose caches | Self-organizing maps (SOMs), feature tables and stability metrics |
| Prepare individual feedback | Configured session and two reference players | Two-page Japanese PDF and supporting charts |

```mermaid
flowchart LR
    A["Side-view video"] --> B["2D keypoints"] --> C["Wrist speed peak"]
    A --> D["Ball trajectory and optional audio"]
    B --> E["Contact candidates"]
    D --> E --> F["Manual review"]
    C --> G["Compare event timing"]
    F --> G
```

## Quick start

Run commands from the repository root. The comparison tool needs Python 3 and FFmpeg with `ffprobe` and `libx264`. On macOS with Homebrew, run `brew install ffmpeg`. This example works without the pose packages.

Put two of your own videos, each at least two seconds long, in `video_samples/`. Adjust the filenames and start/end times in seconds to select one swing per clip.

```bash
mkdir -p video_samples analysis_outputs
python3 compare_video_cycles.py \
  --video-a video_samples/a.mp4 --start-a 0.5 --end-a 1.5 \
  --video-b video_samples/b.mp4 --start-b 0.5 --end-b 1.8 \
  --duration 4 --output analysis_outputs/comparison.mp4
```

Open `analysis_outputs/comparison.mp4`. Each selected interval plays over four seconds, side by side and without audio. Use the original timestamps for speed or timing measurements. Choose a fresh output filename for each run.

## Install the analysis tools

For pose extraction, the local setup uses Python 3.12, MediaPipe's `solutions` API and Ultralytics. The following commands use a macOS or Linux shell.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt mediapipe==0.10.21 ultralytics==8.3.158
```

The first run may download `yolov8n.pt` and the MediaPipe pose model. PDF feedback also requires ReportLab and the BIZ UDPGothic font.

### Extract pose and review contacts

Use a side-view video with the racket hand visible. Keep the original orientation and use the same clip for both steps. For a left-handed player, add `--hand left` to the contact command.

```bash
mkdir -p analysis_outputs
V=video_samples/side.mp4
K=analysis_outputs/my_clip/raw_keypoints.csv
O=analysis_outputs/contacts
python mediapipe_main.py "$V" --no-display --output-dir analysis_outputs/my_clip
python tools/analysis/hit_events.py "$K" --video "$V" --outdir "$O" --clips
```

1. Check `analysis_outputs/my_clip/keypoint_detection_summary.csv` for missing wrist observations.
2. Open `analysis_outputs/contacts/review.html` locally. Compare the ball's change of direction with racket position and any audio peak. A table bounce can also produce a peak.
3. Edit `review.csv` in that directory. Set `status` to `confirmed`, `rejected` or `candidate`. Correct `frame_idx` if needed (first frame = 1). Keep `timeline.csv` beside it.
4. Export reviewed events to a fresh directory.

```bash
python tools/analysis/hit_events.py "$K" --video "$V" --review "$O/review.csv" --outdir "${O}_confirmed"
```

In `aligned_confirmed.csv`, `relative_ms=0` marks the reviewed contact frame. Check the entire source video to find missed events.

## Research methods and limits

- **Stereo reconstruction.** Check camera stability, calibrate the camera pair, synchronize the videos and triangulate corresponding points. Static board error alone cannot establish accuracy for a fast-moving wrist.
- **Stroke analysis.** The SOM workflow uses the points where wrist speed falls below 20% of the peak on either side of T3. It filters incomplete strokes and standardizes ten features covering speed, duration, joint angles, trunk lean, pelvic motion and wrist path. Player identity and success rates are excluded from training.
- **Interpretation.** Occlusion and perspective can distort 2D measurements. A close approach in the image cannot establish physical contact. Map neighborhoods describe feature similarity. They do not establish skill level, and repeated swings from one player are correlated observations.

## Project guide

| Location | Purpose |
| --- | --- |
| [mediapipe_main.py](mediapipe_main.py) | Player detection and 2D pose export |
| [tools/qa](tools/qa/) | Recording checks |
| [tools/calibration](tools/calibration/) | Board detection, stereo calibration, synchronization and triangulation |
| [tools/analysis](tools/analysis/) | Stroke segmentation, contact review, SOM and feedback reports |
| [Analysis workflows](docs/workflows_zh.md) · [CLI manual](docs/MANUAL_zh.md) | Detailed Chinese guides, including session setup and review fields |

**Data privacy.** Recordings, session files and generated previews are local inputs and outputs. Use `video_samples/` and `analysis_outputs/`, both ignored by Git. The repository does not include participant recordings or a ready-to-run research session.

## Roadmap

Proposed validation work includes comparing contact candidates with independently annotated videos, measuring 3D error during fast motion and checking whether patterns persist across sessions.

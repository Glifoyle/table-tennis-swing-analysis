"""Estimate the offset between two videos and export a side-by-side preview."""

import argparse
from pathlib import Path
import shutil
import subprocess

import numpy as np
from scipy import signal


SAMPLE_RATE = 8000
MIN_OVERLAP_SECONDS = 3
MIN_CORRELATION = 0.04


def read_audio(path):
    result = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
            "-map", "0:a:0", "-ac", "1", "-af", "aresample=8000:async=1:first_pts=0",
            "-f", "s16le", "pipe:1",
        ],
        check=True, stdout=subprocess.PIPE,
    )
    samples = np.frombuffer(result.stdout, dtype="<i2").astype(float)
    if samples.size < MIN_OVERLAP_SECONDS * SAMPLE_RATE:
        raise ValueError(f"Audio needs at least {MIN_OVERLAP_SECONDS} seconds: {path}")
    bandpass = signal.butter(4, (250, 3000), "bandpass", fs=SAMPLE_RATE, output="sos")
    return signal.sosfilt(bandpass, samples)


def estimate_offset(left, right, max_offset):
    """Return the timestamp on the left minus the timestamp on the right."""
    lags = signal.correlation_lags(left.size, right.size)
    left_start = np.maximum(lags, 0)
    right_start = np.maximum(-lags, 0)
    overlap = np.minimum(left.size - left_start, right.size - right_start)
    usable = (overlap >= MIN_OVERLAP_SECONDS * SAMPLE_RATE) & (
        np.abs(lags) <= max_offset * SAMPLE_RATE
    )
    if not np.any(usable):
        raise ValueError("No overlapping audio in the search range.")

    def energy(samples, start, length):
        cumulative = np.concatenate(([0.0], np.cumsum(samples ** 2)))
        return cumulative[start + length] - cumulative[start]

    left_energy = energy(left, left_start[usable], overlap[usable])
    right_energy = energy(right, right_start[usable], overlap[usable])
    numerator = signal.correlate(left, right, method="fft")[usable]
    scores = numerator / np.sqrt(np.maximum(left_energy * right_energy, 1))
    # Prefer matches supported by a longer stretch of shared audio.
    overlap_weight = overlap[usable] / min(left.size, right.size)
    best = int(np.argmax(scores * overlap_weight))
    if scores[best] < MIN_CORRELATION:
        raise ValueError("No clear audio match. Try recordings with an audible shared event.")
    return float(lags[usable][best] / SAMPLE_RATE), float(scores[best])


def export_preview(left, right, left_start, right_start, output):
    video_filter = "setpts=PTS-STARTPTS,scale=-2:540,setsar=1,fps=30"
    filters = (
        f"[0:v:0]{video_filter}[left];[1:v:0]{video_filter}[right];"
        "[left][right]hstack=shortest=1[video];[0:a:0]apad[audio]"
    )
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-n",
            "-ss", f"{left_start:.6f}", "-i", str(left),
            "-ss", f"{right_start:.6f}", "-i", str(right),
            "-filter_complex", filters, "-map", "[video]", "-map", "[audio]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
            "-movflags", "+faststart", str(output),
        ],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path, help="Video to show on the left")
    parser.add_argument("right", type=Path, help="Video to show on the right")
    parser.add_argument("output", type=Path, help="Path for the new MP4")
    parser.add_argument("--max-offset", type=float, default=30, help="Search up to this many seconds in either direction")
    # 波形法在两台相机离声源远近不同时可能偏几帧；已知偏移（例如 check_shot.py 的起音法结果）时直接用它。
    # The waveform method can be a few frames off when the cameras are far apart;
    # pass a known offset (e.g. the onset result of check_shot.py) to skip the estimate.
    parser.add_argument("--offset", type=float, default=None,
                        help="Known left-minus-right offset in seconds; skips the audio estimate")
    args = parser.parse_args()

    if not shutil.which("ffmpeg"):
        parser.error("FFmpeg must be installed and available on PATH.")
    if not args.left.is_file() or not args.right.is_file():
        parser.error("Both input video files must exist.")
    if args.output.suffix.lower() != ".mp4" or args.output.exists():
        parser.error("Choose a new output filename ending in .mp4.")
    if not np.isfinite(args.max_offset) or args.max_offset <= 0:
        parser.error("--max-offset must be a positive, finite number.")

    try:
        if args.offset is None:
            offset, score = estimate_offset(read_audio(args.left), read_audio(args.right), args.max_offset)
        else:
            offset, score = args.offset, float("nan")
        left_start = max(offset, 0)
        right_start = max(-offset, 0)
        print(f"Left time - right time: {offset:+.3f} s (audio correlation {score:.3f})", flush=True)
        print(f"Preview starts at left {left_start:.3f} s / right {right_start:.3f} s", flush=True)
        export_preview(args.left, args.right, left_start, right_start, args.output)
    except (subprocess.CalledProcessError, ValueError) as error:
        parser.exit(1, f"Could not synchronize videos: {error}\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()

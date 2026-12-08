"""截取两段视频并按相同播放时长并排比较；需要 ffmpeg 和 ffprobe。"""

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parent


def video_duration(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=duration:format=duration", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    info = json.loads(result.stdout)
    if not info.get("streams"):
        raise ValueError(f"没有视频轨道：{path}")
    value = info["streams"][0].get("duration")
    if value in (None, "N/A"):
        value = info.get("format", {}).get("duration")
    try:
        duration = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"无法读取视频时长：{path}") from exc
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"无效视频时长：{path}")
    return duration


def build_command(clips, duration, output):
    filters = []
    inputs = []
    for i, (path, start, end) in enumerate(clips):
        inputs.extend(["-i", str(path)])
        factor = duration / (end - start)
        filters.append(
            f"[{i}:v:0]setpts=PTS-STARTPTS,trim=start={start}:end={end},"
            f"setpts=(PTS-STARTPTS)*{factor},"
            "scale=960:540:force_original_aspect_ratio=decrease:force_divisible_by=2,"
            "pad=960:540:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30,"
            f"tpad=stop_mode=clone:stop_duration={duration},"
            f"trim=duration={duration}[v{i}]"
        )
    filters.append("[v0][v1]hstack=inputs=2:shortest=1[out]")
    return [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
        *inputs, "-filter_complex", ";".join(filters), "-map", "[out]", "-an",
        "-map_metadata", "-1", "-c:v", "libx264", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-a", type=Path, default=ROOT / "video_samples/IMG_1700.MOV")
    parser.add_argument("--video-b", type=Path, default=ROOT / "video_samples/IMG_1704.MOV")
    parser.add_argument("--start-a", type=float, default=5.80, help="A 起始秒数")
    parser.add_argument("--end-a", type=float, default=6.80, help="A 结束秒数")
    parser.add_argument("--start-b", type=float, default=5.05, help="B 起始秒数")
    parser.add_argument("--end-b", type=float, default=6.30, help="B 结束秒数")
    parser.add_argument("--duration", type=float, default=4.0, help="统一播放秒数（30 fps）")
    parser.add_argument("--output", type=Path, default=ROOT / "analysis_outputs/comparison_demo.mp4")
    args = parser.parse_args()
    clips = [(args.video_a, args.start_a, args.end_a),
             (args.video_b, args.start_b, args.end_b)]
    try:
        if not math.isfinite(args.duration) or args.duration < 1 / 30:
            raise ValueError("播放时长必须是有限数且不少于 1/30 秒")
        if args.output.suffix.lower() != ".mp4":
            raise ValueError("输出文件必须使用 .mp4 扩展名")
        if args.output.exists():
            raise ValueError(f"输出已存在，请换一个文件名：{args.output}")
        for tool in ("ffmpeg", "ffprobe"):
            if shutil.which(tool) is None:
                raise ValueError(f"找不到 {tool}，请先安装 FFmpeg 并加入 PATH")
        for path, start, end in clips:
            if not path.is_file():
                raise ValueError(f"视频不存在：{path}")
            if not all(math.isfinite(v) for v in (start, end)) or not 0 <= start < end:
                raise ValueError(f"时间必须满足 0 ≤ start < end：{path}")
            if end > video_duration(path):
                raise ValueError(f"结束时间超出视频时长：{path}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(build_command(clips, args.duration, args.output), check=True)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"错误：{exc}\n")
    print(f"已生成：{args.output.resolve()}")
    for label, (_, start, end) in zip(("左侧 A", "右侧 B"), clips):
        print(f"{label}：原片 {start:g}–{end:g} 秒，原始时长 {end - start:g} 秒")
    print(f"统一播放时长：约 {args.duration:g} 秒；已移除音频。")
    print("这是时间对齐对比，不代表真实速度；不包含自动分段或姿态测量。")


if __name__ == "__main__":
    main()

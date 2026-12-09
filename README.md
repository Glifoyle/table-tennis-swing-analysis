# table-tennis-swing-analysis

## 视频切片与时间对齐对比

`compare_video_cycles.py` 是独立工具，需要系统可执行的 `ffmpeg` 和
`ffprobe`（macOS 使用 Homebrew 时可运行 `brew install ffmpeg`）。不依赖姿态识别模型。

在项目根目录运行默认示范：

```bash
python3 compare_video_cycles.py
```

默认截取 `IMG_1700.MOV` 的 5.80–6.80 秒和 `IMG_1704.MOV` 的
5.05–6.30 秒，分别放在左、右侧，统一播放约 4 秒。输出为
`analysis_outputs/comparison_demo.mp4`，1920×540、30 fps、无音频。
保留画面比例，必要时补黑边；不会覆盖已有输出。

自定义视频、区间和输出名称：

```bash
python3 compare_video_cycles.py \
  --video-a video_samples/IMG_1700.MOV --start-a 5.80 --end-a 6.80 \
  --video-b video_samples/IMG_1704.MOV --start-b 5.05 --end-b 6.30 \
  --duration 4 --output analysis_outputs/comparison_custom.mp4
```

可选取一个周期或连续多拍。整段按比例调整时间，不会自动对齐段内每次击球。
默认路径以脚本位置为基准；显式传入的相对路径以运行目录为基准。
播放时长按 30 fps 量化，尾端可能复制末帧补齐。
该工具不自动检测周期、不做人体尺寸归一化或动作质量评价。
分析真实节奏、还原时间或速度时，仍须使用原始视频的时间。
生成视频由 Git 忽略；脚本和本说明可纳入版本管理。

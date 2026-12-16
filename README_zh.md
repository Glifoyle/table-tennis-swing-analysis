# 乒乓球挥拍分析

[English](README.md) · **简体中文** · [日本語](README_ja.md)

用视频并排比较两次挥拍，追踪球员的关节运动，并逐帧复核球拍触球的时刻。本项目研究不同挥拍之间的节奏和动作差异，探索如何把这些差异转化为球员看得懂的个人反馈。

例如，**手腕速度达到峰值时，球拍已经触球了吗？** 程序从姿态数据估计腕速峰值时刻（T3），另从拍面附近的球路转折寻找触球候选。逐帧复核后，可以按确认的触球帧对齐多次挥拍，再比较腕速峰出现的早晚。

## 选择分析任务

| 目的 | 需要准备 | 产出 |
| --- | --- | --- |
| 直观比较两次挥拍 | 同一视频或不同视频中的两个时间段 | 播放时长一致的左右对比视频 |
| 测量关节运动 | 能看清球员的视频 | 逐帧二维关键点和检出率统计 |
| 复核触球时刻（实验性） | 侧拍视频、对应关键点和可选音轨 | 本地复核页、候选帧和复核后对齐的 CSV |
| 重建三维运动（实验性） | 已标定、同步的双机位视频及对应二维点 | 三角测量得到的关节位置 |
| 探索挥拍模式 | 场次配置和带时间戳的姿态缓存 | 自组织映射（SOM）、特征表和稳定性指标 |
| 生成个人反馈 | 已配置的场次和两名参考球员 | 两页日文 PDF 和配套图表 |

```mermaid
flowchart LR
    A["侧拍视频"] --> B["二维关键点"] --> C["腕速峰值时刻"]
    A --> D["球路与可选音频"]
    B --> E["触球候选"]
    D --> E --> F["人工复核"]
    C --> G["比较两个事件的时间差"]
    F --> G
```

## 快速上手

从仓库根目录运行命令。视频对比只需要 Python 3 和带有 `ffprobe`、`libx264` 的 FFmpeg，无需安装姿态分析依赖。macOS 用户可用 Homebrew 执行 `brew install ffmpeg`。

将两段至少两秒长的自有视频放进 `video_samples/`，按实际文件名和挥拍区间修改下方参数。起止时间以秒为单位。

```bash
mkdir -p video_samples analysis_outputs
python3 compare_video_cycles.py \
  --video-a video_samples/a.mp4 --start-a 0.5 --end-a 1.5 \
  --video-b video_samples/b.mp4 --start-b 0.5 --end-b 1.8 \
  --duration 4 --output analysis_outputs/comparison.mp4
```

打开 `analysis_outputs/comparison.mp4`，左右两段都会在四秒内无声播放完毕。测量速度和节奏时请使用原片时间戳。重新运行时请换一个输出文件名。

## 安装分析工具

本地姿态提取环境使用 Python 3.12、MediaPipe 的 `solutions` 接口和 Ultralytics。以下命令适用于 macOS 或 Linux 终端。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt mediapipe==0.10.21 ultralytics==8.3.158
```

首次使用时可能需要下载 `yolov8n.pt` 和 MediaPipe 姿态模型。生成反馈 PDF 还需安装 ReportLab 和 BIZ UDPGothic 字体。

### 提取姿态并复核触球

选择能看清持拍手的侧拍视频。两步使用同一段原片，保持画面方向一致。左手持拍时，在触球检测命令末尾加 `--hand left`。

```bash
mkdir -p analysis_outputs
V=video_samples/side.mp4
K=analysis_outputs/my_clip/raw_keypoints.csv
O=analysis_outputs/contacts
python mediapipe_main.py "$V" --no-display --output-dir analysis_outputs/my_clip
python tools/analysis/hit_events.py "$K" --video "$V" --outdir "$O" --clips
```

1. 查看 `analysis_outputs/my_clip/keypoint_detection_summary.csv`，检查手腕关键点是否频繁缺失。
2. 在本机打开 `analysis_outputs/contacts/review.html`，对照球路转折、拍面位置和声峰。球撞台也可能产生声峰。
3. 编辑同目录的 `review.csv`，将 `status` 标为确认（`confirmed`）、误检（`rejected`）或待定（`candidate`）。必要时修正从 1 开始的帧号 `frame_idx`，保留同目录的 `timeline.csv`。
4. 将确认过的事件导出到新目录。

```bash
python tools/analysis/hit_events.py "$K" --video "$V" --review "$O/review.csv" --outdir "${O}_confirmed"
```

在 `aligned_confirmed.csv` 中，`relative_ms=0` 对应人工复核的触球帧。查找漏检还需要独立查看整段原片。

## 研究方法与局限

- **双目重建**需要先检查机位稳定性，完成双目标定和视频同步，再对对应点做三角测量。静态标定板误差无法单独说明快速挥拍时的手腕定位精度。
- **挥拍分析**以 T3 前后腕速降至峰值 20% 以下的位置划定区间。SOM 流程剔除不完整的挥拍，对腕速、时长、关节角度、躯干倾角、骨盆位移和手腕路径等十项特征进行标准化。训练不使用球员身份和成功率。
- **结果解读**需要考虑遮挡和透视造成的二维测量偏差。画面中球拍与球靠近不能证明发生了接触。SOM 上的邻近关系反映特征相似度，不能直接判定技术水平。同一球员的多次挥拍也不能当作独立受试者。

## 项目结构与文档

| 位置 | 用途 |
| --- | --- |
| [mediapipe_main.py](mediapipe_main.py) | 球员检测与二维姿态导出 |
| [tools/qa](tools/qa/) | 拍摄质量检查 |
| [tools/calibration](tools/calibration/) | 标定板检测、双目标定、同步与三角测量 |
| [tools/analysis](tools/analysis/) | 挥拍分段、触球复核、SOM 与反馈报告 |
| [挥拍分析与人工复核](docs/workflows_zh.md) | 详细操作说明、场次配置和字段释义 |
| [命令行手册](docs/MANUAL_zh.md) | 从拍摄到分析的完整流程，示例参数需按实际设备和素材调整 |

**数据隐私**　原片、场次配置和复核预览请保存在本机。Git 已忽略 `video_samples/` 和 `analysis_outputs/`。仓库不附带被试原片或可直接运行的研究场次。

## 后续研究方向

计划探索的验证工作包括用独立人工标注评估触球检测，测量快速运动中的三维定位误差，以及检查不同场次能否重现相似的挥拍模式。

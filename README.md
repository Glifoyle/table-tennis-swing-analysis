# table-tennis-swing-analysis

## 挥拍级 SOM（探索性分析）

从场次 JSON 和同目录下 `pose_final` 的完整缓存运行，无需重跑视频。项目根目录：

```bash
.venv/bin/python tools/analysis/stroke_som.py --omit-check S03 --outdir analysis_outputs/som_repeat01
```

默认场次 `analysis_outputs/feedback_20261211/session.json`。新场次用 `--config` 指定，所有参与者须有持拍手、相同方向的侧拍、每组分析时间窗和带原片时间戳的缓存。每次使用新目录。`review.csv` 为复核表：按原片名和从 1 开始的 `peak_frame` 查看视频，`decision` 填 `keep`（保留）、`drop`（剔除）、`pending`（未核验）。候选序号不等于纸面球号。示例：

```bash
.venv/bin/python tools/analysis/stroke_som.py --review analysis_outputs/som_repeat01/review.csv \
  --confirmed-only --outdir analysis_outputs/som_reviewed01
```

默认纳入通过质控的 keep 和 pending；`--confirmed-only` 要求 keep，质控失败始终排除。`strokes.csv` 记录每个候选的特征、质控、最佳匹配单元和误差。分析区间为峰值前后腕速低于峰值 20% 的两处边界，沿用反馈程序的检测并剔除边界不全、关节覆盖不足、峰帧缺测、长缺口和非有限特征。`T3` 仅为腕速峰。骨盆位移为双髋中点的画面内极差；躯干倾角向画面右为正；路径长为平滑后区间折线长度。速度、位移与路径长按各片躯干长度中位数归一化。10 项特征逐列全局 Z 标准化；身份、成功率、经验标签不参与训练。

MiniSom 六边形地图，PCA 初始化，初始学习率 0.5、邻域宽度 2，默认每次 10000 次更新、种子 42–71。`map_sizes.csv` 汇总训练集平均量化误差、拓扑误差、空单元比例和稳定性（不同训练中所有样本对的地图距离之间的 Spearman 相关）。默认 `--primary 8` 在该尺寸内选择平均秩相关最高的一次展示，未按标签选图。`distances.csv` 是标准化输入空间的两两平均欧氏距离，对角线排除自身；`distances_8d.csv` 去掉峰前均速及峰前时长。`distances_by_block.csv` 对每组分别计算十维距离，沿用全体候选的标准化参数。`run.json` 另存配置及敏感性检查。`model.npz` 保存模型及坐标；可用 `.venv/bin/python tools/analysis/stroke_som_plots.py 结果目录` 重绘。多拍属于同一人，不能视作独立受试者。结果及拍摄配置仅本地保存。

## 生成个人双面反馈报告（约 240 fps 侧拍原片）

在项目根目录使用本机虚拟环境。12 月 11 日场次已配置，可把 `S03` 换成 `S01`、`S02`：

```bash
.venv/bin/python tools/analysis/make_reference_feedback_report.py --id S03
```

配置为 `analysis_outputs/feedback_20261211/session.json`（本地保存，不进 Git）。同一场次新增参与者时，在 `players` 中复制一条本人记录，修改编号、持拍手 `hand`、两组成功及有效球数 `success` / `trials`、两段 `video` 和 `window`（原片起止秒数），移除或改写原有 `note`。保留两名不同的 `references`。新日期用新目录保存配置，修改 `date`、`video_dir`、`output_dir`、`roi`（左、上、宽、高）及视频信息，运行时加 `--config 场次目录/session.json`。请确认参考对象的拍摄方向及任务可比。

程序读取配置同目录的 `pose_final/编号_B01`、`编号_B02` 缓存，仅对没有缓存的片段提取姿态。遇到不完整或与配置不符的缓存会停止，保留已有文件供核查。默认覆盖该编号的报告和图表，另存请加 `--outdir 新目录`。仅把日文 PDF 给本人，逐拍记录和指标文件留作内部复核。腕速峰仅用于动作对齐，实际接触时间需另查。纸面成功率独立计算，候选数不一致时会提示。报告使用 ReportLab 和本地 BIZ UDPGothic 字体。

## 侧拍击球候选与动作对齐（实验功能）

在项目根目录激活已有环境。用 `mediapipe_main.py` 对同一原片导出的 `raw_keypoints.csv`，无需重跑姿态模型。例：

```bash
source .venv/bin/activate
V=video_samples/2026_12_8_13/2026-12-8-13_iphone/IMG_2257.MOV
K=analysis_outputs/calib_20261208_shoot/play_1799_2257/IMG_2257/raw_keypoints.csv
O=analysis_outputs/contacts_2257
python tools/analysis/hit_events.py "$K" --video "$V" --outdir "$O" --clips \
    --strokes analysis_outputs/motion_tool_test_20261208/phases/strokes.csv
open "$O/review.html"
```

新素材先运行 `python mediapipe_main.py "$V" --no-display --output-dir analysis_outputs/my_clip`，再设 `K=analysis_outputs/my_clip/raw_keypoints.csv`，换一个空输出目录，去掉可选的 `--strokes`。试跑可加 `--max-frames 2400`，只处理 CSV 覆盖范围内的前 2400 帧。左手用 `--hand left`。原片与 CSV 必须是同一剪辑、相同旋转方向，CSV 从第 1 帧开始逐帧连续。只在本地查看含被试的预览。

**第一步，打开本机复核页。** 在 `review.html` 里对照球路转折、球与拍面中心距离、声音时序。勾选「只看证据不全或不一致的候选」可优先检查可疑片段。加 `--clips` 后还能看局部慢放、听约 0.32 秒的原速音频。试听嵌在网页里，图和慢放从同目录读取，请将整套资料留在本机。网页是检测快照，确认结果记在 `review.csv`。

默认用 OpenCV 在持拍手附近按颜色、轮廓筛白球和黑/红拍面，按位置预测关联球轨迹，在拍面附近找入射、出射两段轨迹的转折。默认球径为画面高度的 1/49（1080p 约 22 px），建议从击球附近截帧量球的直径，用 `--ball-px 22` 调整。可用 `--weights 本地路径.pt` 换成含 `ball` 和 `racket`/`paddle` 两类的可信本地 Ultralytics 检测权重。默认检测不需要额外权重。

**核对击球声。** 默认通过本机 FFmpeg 和 ffprobe 读取原片第一条音轨，在视觉候选前后各 100 ms 内找高频声峰。每段原片独立估计声音偏移，正值表示声音较晚。有独立测出的偏移可用 `--audio-offset-ms` 指定带符号的毫秒数，搜索窗也会随之平移。默认校正后容差为一帧，最多 10 ms，可用 `--audio-tolerance-ms` 修改。无音轨、缺少工具或无法校正时仍保留视觉候选。只做视觉检测可加 `--no-audio`。

在 `candidates.csv` 查看每拍的证据，在 `audio_summary.json` 查看本片的偏移来源、容差和各类数量。[命令行手册](docs/MANUAL_zh.md#击球声与视觉转折) 说明了判定规则。声峰也可能来自撞台或其他球员，程序不会按声音改帧、自动确认或删除候选。

| 字段 | 怎么读 |
|---|---|
| `proximity_status` | `approach_depart` 表示同帧球心与拍面中心距离先缩小再增大，`missing` 为数据不足，`unclear` 为变化不明显 |
| `audio_peak_s`、`audio_contrast_db` | 声峰在原片画面时间轴上的秒数，以及相对窗口中位响度的分贝差 |
| `audio_delay_ms`、`audio_offset_ms`、`audio_residual_ms` | 声峰相对转折的时间差、本片采用的偏移、两者之差。缺失值留空 |
| `audio_status` | `matched` 在容差内，`mismatch` 超出容差，`uncalibrated` 缺可靠偏移，`ambiguous` 多峰或共用峰，`weak` 过弱，`missing` 窗口缺音频，`unavailable` 无音轨或解码失败，`disabled` 已关闭 |

- `review_*.jpg`：每行一次，绿框为候选帧，黄圈为球、紫叉为拍面中心、蓝十字为手腕；缺测不补画。`--clips` 另存候选前后各约 0.12 秒的局部无声 MP4，最多 30 fps 慢放，仅供复核。
- `candidates.csv`：球轨迹编号、候选帧、采用的拍面帧 `racket_frame`（允许相邻帧）、两者中心距离、球路转角和拟合最大误差。若提供 `--strokes`，还列出相距不超过 250 ms 的最近 T3 和时间差 `after_peak_ms`，正值表示候选晚于峰值；自定义段名用 `--label`。T3 只作比较，未匹配也保留候选。输出帧号均从 1 开始，已转换 `swing_phases.py` 中从 0 开始的 T3。
- `tracks.csv`：原图像素，先列逐帧拍面（空为缺测），再按 `track_id` 列可能的移动球轨迹。`timeline.csv` 保存从首帧起的解码时间戳；不可用时按平均帧率估算。`aligned_candidates.csv` 保留原关键点与有效标记，在候选前 0.4 秒到后 0.3 秒内增加相对帧号和相对毫秒，边缘截断，可用 `--before`/`--after` 调整。

**第二步：复核后重新对齐。** 编辑 `review.csv`：确认改 `status` 为 `confirmed`，误检改 `rejected`，不确定保留 `candidate`。可以修改 `frame_idx` 或补行加入漏检（沿用视频名、另给唯一 `event` 号）。保留同目录的 `timeline.csv`。以下只导出确认事件，`relative_ms=0` 是修正后的击球帧：

```bash
python tools/analysis/hit_events.py "$K" --video "$V" --review "$O/review.csv" --outdir "${O}_confirmed"
```

结果为 `aligned_confirmed.csv`。每次使用空目录，避免覆盖人工记录。若无候选也会输出表头，仍可人工补录。强反光、遮挡、低帧率、不同球色、拍面与衣服粘连、手腕丢失或来回球方向变化小都会引起漏检或误检。单机二维接近不能证明接触，候选数不能当作真实击球数；评估漏检还要独立复核整段。测试：`python -m unittest tools.analysis.test_hit_events -v`。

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
